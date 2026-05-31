"""
Feature extraction for the SAM40 stress EEG dataset.

Reuses all feature computation functions from sam40_feature_extraction.py
with updated channel/region definitions for SAM40's 32-channel layout.

Inputs:
  - sam40/runs/preprocessing/outputs/FinalData/sub*_final_epo.fif
    - sam40/scales.xls (optional metadata ratings)

Outputs:
  - sam40/runs/feature_extraction/outputs/sam40_features_enhanced.parquet
  - sam40/runs/feature_extraction/outputs/sam40_subject_exclusion_log.csv

Usage:
  python sam40_feature_extraction.py
"""

from __future__ import annotations

import argparse
import glob
import os
import re

import scipy
from scipy.signal import welch, butter, sosfiltfilt
try:
    from numba import jit
    HAS_NUMBA = True
except ImportError:
    HAS_NUMBA = False
    def jit(*args, **kwargs):
        def decorator(func):
            return func
        return decorator


import mne
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

_CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_ROOT = os.path.abspath(os.path.join(_CURRENT_DIR, "..", ".."))
REPO_ROOT = os.path.abspath(os.path.join(DATASET_ROOT, ".."))

BANDS = {
    "delta": (0.5, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 13.0),
    "beta": (13.0, 30.0),
    "gamma": (30.0, 45.0),
}

SFREQ_DEFAULT = 128

_CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_ROOT = os.path.abspath(os.path.join(_CURRENT_DIR, '..', '..'))

DEFAULT_PREPROCESSED_DIR = os.path.join(DATASET_ROOT, 'runs', 'preprocessing', 'outputs')
DEFAULT_FINAL_DATA_FOLDER = os.path.join(DEFAULT_PREPROCESSED_DIR, 'FinalData')
DEFAULT_FEATURES_DIR = os.path.join(DATASET_ROOT, 'runs', 'feature_extraction', 'outputs')
DEFAULT_OUT_FILE = os.path.join(DEFAULT_FEATURES_DIR, 'sam40_features_enhanced.parquet')
DEFAULT_RATINGS_FILE = os.path.join(DATASET_ROOT, 'raw', 'SAM40 Dataset', 'ratings.txt')
ENABLE_RIEMANN_FEATURES = False

BANDS = {
    "delta": (0.5, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 13.0),
    "beta": (13.0, 30.0),
    "gamma": (30.0, 45.0),
}

FNAME_PATTERN = re.compile(
    r"^sub(?P<subj>\d+)_(?P<cond>hi|lo)_(?P<task>\w+)_trial(?P<trial>\d+)_final_epo\.fif$",
    flags=re.IGNORECASE,
)



def resolve_cli_path(path: str) -> str:
    if os.path.isabs(path):
        return path
    return os.path.abspath(path)

def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def safe_div(a, b):
    return a / b if b > 0 else 0.0


def _higuchi_fd(x, kmax):
    n_times = x.size
    lk = np.zeros(kmax)
    x_reg = np.zeros(kmax)
    y_reg = np.zeros(kmax)

    for k in range(1, kmax + 1):
        lm = np.zeros((k,))
        for m in range(k):
            ll = 0.0
            n_max = int(np.floor((n_times - m - 1) / k))
            for j in range(1, n_max + 1):
                ll += abs(x[m + j * k] - x[m + (j - 1) * k])
            norm = (n_times - 1) / (n_max * k)
            lm[m] = (ll * norm) / k
        lk[k - 1] = np.mean(lm)
        x_reg[k - 1] = np.log(1.0 / k)
        y_reg[k - 1] = np.log(lk[k - 1])

    x_mean = np.mean(x_reg)
    y_mean = np.mean(y_reg)
    numerator = np.sum((x_reg - x_mean) * (y_reg - y_mean))
    denominator = np.sum((x_reg - x_mean) ** 2)
    if denominator == 0:
        return np.nan
    return numerator / denominator


@jit(nopython=True)
def _petrosian_fd(x):
    n = len(x)
    diff = np.diff(x)
    n_delta = 0
    for i in range(len(diff) - 1):
        if diff[i] * diff[i + 1] < 0:
            n_delta += 1
    if n_delta == 0:
        return 1.0
    return np.log10(n) / (np.log10(n) + np.log10(n / (n + 0.4 * n_delta)))


@jit(nopython=True)
def _katz_fd(x):
    n = len(x)
    if n <= 0:
        return np.nan
    dists = np.abs(np.diff(x))
    length = np.sum(dists)
    d = np.max(np.abs(x[1:] - x[0]))
    if length == 0 or d == 0:
        return np.nan
    return np.log10(n) / (np.log10(d / length) + np.log10(n))


@jit(nopython=True)
def _lz_complexity_simple(bin_seq):
    n = len(bin_seq)
    c = 1
    i = 0
    k = 1
    while True:
        if c + k > n:
            break
        pattern_found = False
        for j in range(i):
            match = True
            for m in range(k):
                if bin_seq[j + m] != bin_seq[i + m]:
                    match = False
                    break
            if match:
                pattern_found = True
                break
        if pattern_found:
            k += 1
        else:
            c += 1
            i += k
            k = 1
        if i + k > n:
            break
    if n > 1:
        return (c * np.log2(n)) / n
    return np.nan


@jit(nopython=True)
def _permutation_entropy_order3(x, order=3, delay=1):
    if order != 3:
        return np.nan
    n = len(x)
    n_out = n - (order - 1) * delay
    if n_out <= 0:
        return 0.0
    counts = np.zeros(6)
    for i in range(n_out):
        v0 = x[i]
        v1 = x[i + delay]
        v2 = x[i + 2 * delay]
        if v0 < v1:
            if v1 < v2:
                idx = 0
            elif v0 < v2:
                idx = 1
            else:
                idx = 4
        else:
            if v1 > v2:
                idx = 5
            elif v0 < v2:
                idx = 2
            else:
                idx = 3
        counts[idx] += 1
    probs = counts / n_out
    pe = 0.0
    for p in probs:
        if p > 0:
            pe -= p * np.log2(p)
    return pe / np.log2(6.0)


@jit(nopython=True)
def _count_template_matches(x, k, r):
    n = len(x)
    c_i = 0
    for i in range(n - k):
        for j in range(n - k):
            if i == j:
                continue
            dist = 0.0
            for l in range(k):
                d = abs(x[i + l] - x[j + l])
                if d > dist:
                    dist = d
            if dist < r:
                c_i += 1
    return c_i


@jit(nopython=True)
def _sample_entropy(x, m, r):
    a = _count_template_matches(x, m + 1, r)
    b = _count_template_matches(x, m, r)
    if b == 0:
        return 0.0
    if a == 0:
        return 0.0
    return -np.log(a / b)


@jit(nopython=True)
def _renyi_entropy(p_norm, alpha=2):
    s = 0.0
    for val in p_norm:
        if val > 0:
            s += val ** alpha
    if s == 0 or alpha == 1:
        return 0.0
    return (1.0 / (1.0 - alpha)) * np.log2(s)


@jit(nopython=True)
def _tsallis_entropy(p_norm, q=2):
    s = 0.0
    for val in p_norm:
        if val > 0:
            s += val ** q
    if q == 1:
        return 0.0
    return (1.0 / (q - 1.0)) * (1.0 - s)


def compute_spectral_entropy(psd):
    total = np.sum(psd)
    if total <= 0:
        return 0.0
    psd_norm = psd / total
    se = 0.0
    for p in psd_norm:
        if p > 0:
            se -= p * np.log2(p)
    return se / np.log2(len(psd)) if len(psd) > 1 else 0.0


def compute_spectral_slope(freqs, psd):
    valid_idx = (freqs >= 1.0) & (freqs <= 45.0) & (psd > 0)
    if np.sum(valid_idx) < 5:
        return 0.0
    log_f = np.log10(freqs[valid_idx])
    log_p = np.log10(psd[valid_idx])
    slope, _, _, _, _ = scipy.stats.linregress(log_f, log_p)
    return slope


def compute_features_for_epoch(epoch_data, sfreq):
    x = epoch_data.astype(np.float64)
    feats = {
        "rms": np.sqrt(np.mean(x**2)),
        "skew": scipy.stats.skew(x),
        "kurt": scipy.stats.kurtosis(x),
        "line_length": np.sum(np.abs(np.diff(x))),
    }

    x_centered = x - np.mean(x)
    feats["zcr"] = np.mean(np.diff(np.signbit(x_centered)))

    var_x = np.var(x)
    dx = np.diff(x)
    var_dx = np.var(dx)
    ddx = np.diff(dx)
    var_ddx = np.var(ddx)

    feats["hjorth_activity"] = var_x
    feats["hjorth_mobility"] = np.sqrt(var_dx / var_x) if var_x > 0 else 0
    if var_dx > 0 and feats["hjorth_mobility"] > 0:
        feats["hjorth_complexity"] = np.sqrt(var_ddx / var_dx) / feats["hjorth_mobility"]
    else:
        feats["hjorth_complexity"] = 0

    band_powers = {}
    if len(x) < 32:
        feats["spec_entropy"] = np.nan
        feats["spec_renyi"] = np.nan
        feats["spec_tsallis"] = np.nan
        feats["spec_slope"] = np.nan
        for band in BANDS:
            band_powers[band] = np.nan
            feats[f"{band}_power_abs"] = np.nan
            feats[f"{band}_power_rel"] = np.nan
        freqs = np.array([], dtype=np.float64)
        psd = np.array([], dtype=np.float64)
        total_power = np.nan
    else:
        n_per_seg = max(64, min(512, len(x)))
        freqs, psd = welch(x, fs=sfreq, nperseg=n_per_seg)
        total_power = np.trapezoid(psd, freqs)
        psd_norm = psd / np.sum(psd) if total_power > 0 and np.sum(psd) > 0 else np.zeros_like(psd)

        feats["spec_entropy"] = compute_spectral_entropy(psd)
        if HAS_NUMBA:
            feats["spec_renyi"] = _renyi_entropy(psd_norm, alpha=2)
            feats["spec_tsallis"] = _tsallis_entropy(psd_norm, q=2)
        else:
            feats["spec_renyi"] = 0.0
            feats["spec_tsallis"] = 0.0
        feats["spec_slope"] = compute_spectral_slope(freqs, psd)

        for band, (fmin, fmax) in BANDS.items():
            idx = (freqs >= fmin) & (freqs <= fmax)
            bp = np.trapezoid(psd[idx], freqs[idx]) if idx.any() else 0.0
            band_powers[band] = bp
            feats[f"{band}_power_abs"] = bp
            feats[f"{band}_power_rel"] = bp / total_power if total_power > 0 else 0.0

    feats["ratio_theta_beta"] = safe_div(band_powers["theta"], band_powers["beta"])
    feats["ratio_theta_alpha"] = safe_div(band_powers["theta"], band_powers["alpha"])
    feats["ratio_gamma_alpha"] = safe_div(band_powers["gamma"], band_powers["alpha"])
    feats["engagement_idx"] = safe_div(band_powers["beta"], (band_powers["theta"] + band_powers["alpha"]))
    feats["relaxation_idx"] = safe_div(band_powers["theta"], band_powers["delta"])
    feats["fatigue_idx"] = safe_div((band_powers["theta"] + band_powers["alpha"]), band_powers["beta"])
    feats["sleepiness_idx"] = safe_div(band_powers["delta"], band_powers["theta"])

    if len(freqs) == 0 or len(psd) == 0:
        feats["spec_centroid"] = np.nan
        feats["sef95"] = np.nan
        feats["median_freq"] = np.nan
        feats["peak_alpha_freq"] = np.nan
    else:
        feats["spec_centroid"] = safe_div(np.sum(freqs * psd), np.sum(psd))
        cumsum = np.cumsum(psd)
        norm_cumsum = cumsum / cumsum[-1] if len(cumsum) > 0 and cumsum[-1] > 0 else np.zeros_like(cumsum)

        idx95 = np.searchsorted(norm_cumsum, 0.95) if len(norm_cumsum) > 0 else 0
        feats["sef95"] = freqs[min(idx95, len(freqs) - 1)]
        idx50 = np.searchsorted(norm_cumsum, 0.50) if len(norm_cumsum) > 0 else 0
        feats["median_freq"] = freqs[min(idx50, len(freqs) - 1)]

        idx_alpha = (freqs >= 8.0) & (freqs <= 13.0)
        if np.any(idx_alpha):
            alpha_freqs = freqs[idx_alpha]
            alpha_psd = psd[idx_alpha]
            feats["peak_alpha_freq"] = alpha_freqs[np.argmax(alpha_psd)]
        else:
            feats["peak_alpha_freq"] = np.nan

    if HAS_NUMBA:
        feats["hfd"] = _higuchi_fd(x, kmax=10)
        feats["katz"] = _katz_fd(x)
        feats["petrosian"] = _petrosian_fd(x)
        feats["pe_en"] = _permutation_entropy_order3(x, order=3, delay=1)
        r = 0.2 * np.std(x)
        feats["samp_entropy"] = _sample_entropy(x, m=2, r=r)
        thresh = np.mean(x)
        x_bin = (x > thresh).astype(np.int8)
        feats["lzc"] = _lz_complexity_simple(x_bin)
    else:
        feats["hfd"] = 0.0
        feats["katz"] = 0.0
        feats["petrosian"] = 0.0
        feats["pe_en"] = 0.0
        feats["samp_entropy"] = 0.0
        feats["lzc"] = 0.0

    tkeo = x[1:-1] ** 2 - x[:-2] * x[2:]
    feats["tkeo_mean"] = np.mean(tkeo) if len(tkeo) > 0 else 0.0

    sos_t = butter(4, [4, 8], btype="bandpass", fs=sfreq, output="sos")
    x_t = sosfiltfilt(sos_t, x)
    tkeo_t = x_t[1:-1] ** 2 - x_t[:-2] * x_t[2:]
    feats["tkeo_theta_mean"] = np.mean(tkeo_t) if len(tkeo_t) > 0 else 0.0

    sos_a = butter(4, [8, 13], btype="bandpass", fs=sfreq, output="sos")
    x_a = sosfiltfilt(sos_a, x)
    tkeo_a = x_a[1:-1] ** 2 - x_a[:-2] * x_a[2:]
    feats["tkeo_alpha_mean"] = np.mean(tkeo_a) if len(tkeo_a) > 0 else 0.0

    sos_b = butter(4, [13, 30], btype="bandpass", fs=sfreq, output="sos")
    x_b = sosfiltfilt(sos_b, x)
    tkeo_b = x_b[1:-1] ** 2 - x_b[:-2] * x_b[2:]
    feats["tkeo_beta_mean"] = np.mean(tkeo_b) if len(tkeo_b) > 0 else 0.0

    return feats



DEFAULT_SCALES_FILE = os.path.join(REPO_ROOT, "sam40", "scales.xls")

SAM40_CHANNELS = [
    'Cz', 'Fz', 'Fp1', 'F7', 'F3', 'FC1', 'C3', 'FC5', 'FT9', 'T7',
    'CP5', 'CP1', 'P3', 'P7', 'PO9', 'O1', 'Pz', 'Oz', 'O2', 'PO10',
    'P8', 'P4', 'CP2', 'CP6', 'T8', 'FT10', 'FC6', 'C4', 'FC2', 'F4',
    'F8', 'Fp2',
]

FRONTAL_CHANNELS = ["Fp1", "Fp2", "F7", "F8", "F3", "F4", "Fz", "FC1", "FC2", "FC5", "FC6"]
PARIETAL_CHANNELS = ["P3", "P4", "P7", "P8", "Pz", "CP1", "CP2", "CP5", "CP6"]
TEMPORAL_CHANNELS = ["T7", "T8", "FT9", "FT10"]
OCCIPITAL_CHANNELS = ["O1", "O2", "Oz", "PO9", "PO10"]
CENTRAL_CHANNELS = ["Cz", "C3", "C4"]

LEFT_CHANNELS = ["Fp1", "F7", "F3", "FC1", "FC5", "FT9", "C3", "T7",
                  "CP5", "CP1", "P3", "P7", "PO9", "O1"]
RIGHT_CHANNELS = ["Fp2", "F8", "F4", "FC2", "FC6", "FT10", "C4", "T8",
                   "CP6", "CP2", "P4", "P8", "PO10", "O2"]

SAM40_SCALE_TASKS = {
    "arithmetic": "Maths",
    "mirror": "Symmetry",
    "stroop": "Stroop",
}

def load_sam40_ratings(scales_path: str):
    ratings = {}
    if not os.path.exists(scales_path):
        return ratings
    try:
        scales_df = pd.read_excel(scales_path, header=[0, 1])
    except Exception as exc:
        print(f"Warning: could not read scales file {scales_path}: {exc}")
        return ratings
    subject_col = None
    for col in scales_df.columns:
        top = str(col[0]).strip().lower()
        if "subject" in top:
            subject_col = col
            break
    if subject_col is None:
        print(f"Warning: subject column not found in scales file {scales_path}")
        return ratings
    for _, row in scales_df.iterrows():
        subj_raw = row.get(subject_col, np.nan)
        if pd.isna(subj_raw):
            continue
        try:
            subject = int(subj_raw)
        except Exception:
            continue
        for task_name, sheet_label in SAM40_SCALE_TASKS.items():
            for trial in [1, 2, 3]:
                col_key = (f"Trial_{trial}", sheet_label)
                if col_key not in scales_df.columns:
                    continue
                val = row.get(col_key, np.nan)
                if pd.isna(val):
                    continue
                try:
                    ratings[(subject, task_name, trial)] = float(val)
                except Exception:
                    continue
    return ratings

def process_file_sam40(fpath, ratings_lookup):
    fname = os.path.basename(fpath)
    meta = parse_sam40_filename(fname)
    if meta is None:
        print(f"Skipping unrecognized file name: {fname}")
        return pd.DataFrame()
    try:
        epochs = mne.read_epochs(fpath, preload=True, verbose=False)
    except Exception as exc:
        print(f"Error reading {fname}: {exc}")
        return pd.DataFrame()
    data = epochs.get_data(copy=False)
    sfreq = epochs.info.get("sfreq", SFREQ_DEFAULT)
    ch_names = epochs.ch_names
    rating_value = ratings_lookup.get((meta["subject"], meta["task"], meta["trial"]), np.nan)
    n_epochs, n_ch, _ = data.shape
    epoch_spatial = {}
    for ei in range(n_epochs):
        epoch_spatial[ei] = compute_spatial_features(data[ei, :, :], ch_names, sfreq)
    rows = []
    for ei in range(n_epochs):
        epoch_data = data[ei, :, :]
        spatial_feats = epoch_spatial[ei]
        for ci in range(n_ch):
            sig = epoch_data[ci, :]
            feats = compute_features_for_epoch(sig, sfreq)
            feats.update(spatial_feats)
            feats.update({
                "file": fname,
                "task": meta["task"],
                "subject": meta["subject"],
                "condition": meta["condition"],
                "target": meta["target"],
                "trial": meta["trial"],
                "rating": rating_value,
                "rating_rest": np.nan,
                "rating_test": rating_value,
                "epoch_idx": ei,
                "channel": ch_names[ci],
            })
            rows.append(feats)
    return pd.DataFrame(rows)


def compute_spatial_features(epoch_data, ch_names, sfreq):
    ch_idx = {ch: i for i, ch in enumerate(ch_names)}
    spatial_feats = {}

    def get_band_power(ch, band):
        if ch not in ch_idx:
            return None
        sig = epoch_data[ch_idx[ch], :]
        if len(sig) < 32:
            return np.nan
        n_per_seg = max(64, min(512, len(sig)))
        freqs, psd = welch(sig, fs=sfreq, nperseg=n_per_seg)
        fmin, fmax = BANDS[band]
        idx = (freqs >= fmin) & (freqs <= fmax)
        return np.trapezoid(psd[idx], freqs[idx]) if idx.any() else 0.0

    def group_band_mean(channels, band):
        vals = [get_band_power(ch, band) for ch in channels if ch in ch_idx]
        vals = [v for v in vals if v is not None and np.isfinite(v)]
        return np.mean(vals) if vals else 0.0

    spatial_feats["frontal_theta"] = group_band_mean(FRONTAL_CHANNELS, "theta")
    spatial_feats["frontal_beta"] = group_band_mean(FRONTAL_CHANNELS, "beta")
    spatial_feats["parietal_alpha"] = group_band_mean(PARIETAL_CHANNELS, "alpha")
    spatial_feats["occipital_alpha"] = group_band_mean(OCCIPITAL_CHANNELS, "alpha")
    spatial_feats["temporal_beta"] = group_band_mean(TEMPORAL_CHANNELS, "beta")

    for band in ["theta", "alpha", "beta"]:
        left_power = group_band_mean(LEFT_CHANNELS, band)
        right_power = group_band_mean(RIGHT_CHANNELS, band)
        if left_power > 0 and right_power > 0:
            spatial_feats[f"asymmetry_{band}"] = np.log(right_power) - np.log(left_power)
        else:
            # Return 0.0 (symmetric) rather than NaN when power is non-positive.
            # This can occur after normalization or in low-SNR epochs. Using 0.0
            # avoids silent NaN propagation through downstream feature selection
            # and classification steps.
            spatial_feats[f"asymmetry_{band}"] = 0.0

    fp_alpha_left = group_band_mean(["F3", "F7"], "alpha")
    fp_alpha_right = group_band_mean(["F4", "F8"], "alpha")
    parietal_alpha = group_band_mean(PARIETAL_CHANNELS, "alpha")
    frontal_alpha = (fp_alpha_left + fp_alpha_right) / 2 if (fp_alpha_left + fp_alpha_right) > 0 else 0.0
    spatial_feats["frontal_parietal_alpha_ratio"] = safe_div(frontal_alpha, parietal_alpha)
    return spatial_feats


def parse_sam40_filename(fname: str):
    """Parse SAM40 preprocessed filename into metadata."""
    match = FNAME_PATTERN.match(fname)
    if not match:
        return None
    subject = int(match.group("subj"))
    condition = match.group("cond").lower()
    task = match.group("task").lower()
    trial = int(match.group("trial"))
    label = 1 if condition == "hi" else 0
    return {
        "task": task,
        "subject": subject,
        "condition": condition,
        "target": label,
        "trial": trial,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Extract SAM40 EEG features from preprocessed epoch FIF files."
    )
    parser.add_argument("--final-data-folder", default=DEFAULT_FINAL_DATA_FOLDER)
    parser.add_argument("--out-file", default=DEFAULT_OUT_FILE)
    parser.add_argument("--scales-file", default=DEFAULT_SCALES_FILE)
    parser.add_argument("--n-jobs", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    args = parser.parse_args()

    final_data_folder = resolve_cli_path(args.final_data_folder)
    out_file = resolve_cli_path(args.out_file)
    scales_file = resolve_cli_path(args.scales_file)

    out_folder = os.path.dirname(out_file) or "."
    ensure_dir(out_folder)
    mne.set_log_level("WARNING")

    files = sorted(glob.glob(os.path.join(final_data_folder, "*_final_epo.fif")))
    print(f"Found {len(files)} epoch files in {final_data_folder}")
    if not files:
        print("No files found. Run sam40_preprocessing.py first.")
        return

    ratings_lookup = load_sam40_ratings(scales_file)
    print(f"Loaded {len(ratings_lookup)} SAM40 ratings from {scales_file}")

    print(f"Extracting features with {args.n_jobs} workers...")

    results = Parallel(n_jobs=args.n_jobs)(
        delayed(process_file_sam40)(fpath, ratings_lookup) for fpath in files
    )

    channel_dfs = [df for df in results if not df.empty]

    if not channel_dfs:
        print("Error: no features extracted.")
        return

    print("Concatenating per-channel features...")
    full_df = pd.concat(channel_dfs, ignore_index=True)
    full_df["unique_id"] = full_df["file"] + "_" + full_df["epoch_idx"].astype(str)

    META_COLS = [
        "unique_id", "file", "task", "subject", "condition", "target",
        "trial", "rating", "rating_rest", "rating_test", "epoch_idx",
    ]
    meta_df = full_df[META_COLS].drop_duplicates(subset=["unique_id"])
    feature_cols = [c for c in full_df.columns if c not in META_COLS + ["channel"]]

    print("Pivoting to wide format...")
    pv = full_df.set_index(["unique_id", "channel"])[feature_cols].unstack(level="channel")
    pv.columns = [f"{ch}_{feat}" for feat, ch in pv.columns]
    final_df = meta_df.set_index("unique_id").join(pv)
    final_df = final_df.reset_index(drop=True)

    # Subject exclusion log
    expected_subjects = set()
    for fpath in files:
        meta = parse_sam40_filename(os.path.basename(fpath))
        if meta is not None:
            expected_subjects.add(meta["subject"])

    final_subjects = set(final_df["subject"].unique()) if "subject" in final_df.columns else set()
    exclusion_log = []
    dropped_subjects = expected_subjects - final_subjects
    for subject in dropped_subjects:
        exclusion_log.append({
            "subject": subject,
            "reason": "0 Epochs Yielded",
            "stage": "sam40_feature_extraction",
        })
    for subject in final_subjects:
        count = len(final_df[final_df["subject"] == subject])
        if count < 5:
            exclusion_log.append({
                "subject": subject,
                "reason": f"Low Epoch Count (n={count})",
                "stage": "warning",
            })
    if exclusion_log:
        excl_path = os.path.join(out_folder, "sam40_subject_exclusion_log.csv")
        pd.DataFrame(exclusion_log).to_csv(excl_path, index=False)
        print(f"Saved exclusion log: {excl_path}")

    print(f"Saving {len(final_df)} epochs with {len(final_df.columns)} columns...")
    final_df.to_parquet(out_file, index=False)
    print(f"Saved Parquet: {out_file}")

    # Summary stats
    print(f"\n=== SAM40 Feature Extraction Summary ===")
    print(f"  Subjects:   {final_df['subject'].nunique()}")
    print(f"  Tasks:      {sorted(final_df['task'].unique())}")
    print(f"  Conditions: {sorted(final_df['condition'].unique())}")
    print(f"  Epochs:     {len(final_df)}")
    print(f"  Features:   {len(pv.columns)}")
    for task in sorted(final_df['task'].unique()):
        n = len(final_df[final_df['task'] == task])
        print(f"    {task.rjust(12)}: {n} epochs")


if __name__ == "__main__":
    main()

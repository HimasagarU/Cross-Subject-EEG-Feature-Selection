"""
Feature extraction for the SAM40 stress EEG dataset.

Reuses all feature computation functions from stew_feature_extraction.py
with updated channel/region definitions for SAM40's 32-channel layout.

Inputs:
  - Preprocessed_SAM40/FinalData/sub*_final_epo.fif
    - sam40/scales.xls (optional metadata ratings)

Outputs:
  - Features_SAM40/sam40_features_enhanced.parquet
  - Features_SAM40/sam40_subject_exclusion_log.csv

Usage:
  python sam40_feature_extraction.py
  python sam40_feature_extraction.py --final-data-folder Preprocessed_SAM40/FinalData --out-file Features_SAM40/sam40_features_enhanced.parquet
"""

from __future__ import annotations

import argparse
import glob
import os
import re
import sys
import warnings

import mne
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)


def resolve_cli_path(path: str) -> str:
    if os.path.isabs(path):
        return path
    return os.path.normpath(os.path.join(ROOT_DIR, path))

# Import feature computation functions from STEW pipeline
from stew_feature_extraction import (
    BANDS,
    SFREQ_DEFAULT,
    compute_features_for_epoch,
    compute_spectral_entropy,
    compute_spectral_slope,
    ensure_dir,
    safe_div,
)

# =============================================================================
# SAM40-SPECIFIC CONFIGURATION
# =============================================================================

DEFAULT_PREPROCESSED_DIR = os.path.join(ROOT_DIR, "Preprocessed_SAM40")
DEFAULT_FINAL_DATA_FOLDER = os.path.join(DEFAULT_PREPROCESSED_DIR, "FinalData")
DEFAULT_FEATURES_DIR = os.path.join(ROOT_DIR, "Features_SAM40")
DEFAULT_OUT_FILE = os.path.join(DEFAULT_FEATURES_DIR, "sam40_features_enhanced.parquet")
DEFAULT_SCALES_FILE = os.path.join(ROOT_DIR, "sam40", "scales.xls")

# SAM40 32-channel layout (uppercase, matching preprocessing output)
SAM40_CHANNELS = [
    'Cz', 'Fz', 'Fp1', 'F7', 'F3', 'FC1', 'C3', 'FC5', 'FT9', 'T7',
    'CP5', 'CP1', 'P3', 'P7', 'PO9', 'O1', 'Pz', 'Oz', 'O2', 'PO10',
    'P8', 'P4', 'CP2', 'CP6', 'T8', 'FT10', 'FC6', 'C4', 'FC2', 'F4',
    'F8', 'Fp2',
]

# Region groups for SAM40's 32-channel layout
# Used for spatial feature computation
FRONTAL_CHANNELS = ["Fp1", "Fp2", "F7", "F8", "F3", "F4", "Fz", "FC1", "FC2", "FC5", "FC6"]
PARIETAL_CHANNELS = ["P3", "P4", "P7", "P8", "Pz", "CP1", "CP2", "CP5", "CP6"]
TEMPORAL_CHANNELS = ["T7", "T8", "FT9", "FT10"]
OCCIPITAL_CHANNELS = ["O1", "O2", "Oz", "PO9", "PO10"]
CENTRAL_CHANNELS = ["Cz", "C3", "C4"]

LEFT_CHANNELS = ["Fp1", "F7", "F3", "FC1", "FC5", "FT9", "C3", "T7",
                  "CP5", "CP1", "P3", "P7", "PO9", "O1"]
RIGHT_CHANNELS = ["Fp2", "F8", "F4", "FC2", "FC6", "FT10", "C4", "T8",
                   "CP6", "CP2", "P4", "P8", "PO10", "O2"]

# Filename pattern for SAM40 preprocessed files
# e.g., sub1_lo_relax_trial1_final_epo.fif or sub10_hi_stroop_trial2_final_epo.fif
FNAME_PATTERN = re.compile(
    r"^sub(?P<subj>\d+)_(?P<cond>hi|lo)_(?P<task>\w+)_trial(?P<trial>\d+)_final_epo\.fif$",
    flags=re.IGNORECASE,
)

SAM40_SCALE_TASKS = {
    "arithmetic": "Maths",
    "mirror": "Symmetry",
    "stroop": "Stroop",
}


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


def load_sam40_ratings(scales_path: str):
    """Load SAM40 per-trial task ratings from scales.xls into a lookup dict."""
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


def compute_spatial_features(epoch_data, ch_names, sfreq):
    """Compute spatial features using SAM40's 32-channel layout."""
    from scipy.signal import welch as welch_fn

    ch_idx = {ch: i for i, ch in enumerate(ch_names)}
    spatial_feats = {}

    def get_band_power(ch, band):
        if ch not in ch_idx:
            return None
        sig = epoch_data[ch_idx[ch], :]
        if len(sig) < 32:
            return np.nan
        n_per_seg = max(64, min(512, len(sig)))
        freqs, psd = welch_fn(sig, fs=sfreq, nperseg=n_per_seg)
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
            spatial_feats[f"asymmetry_{band}"] = 0.0

    fp_alpha_left = group_band_mean(["F3", "F7"], "alpha")
    fp_alpha_right = group_band_mean(["F4", "F8"], "alpha")
    parietal_alpha = group_band_mean(PARIETAL_CHANNELS, "alpha")
    frontal_alpha = (fp_alpha_left + fp_alpha_right) / 2 if (fp_alpha_left + fp_alpha_right) > 0 else 0.0
    spatial_feats["frontal_parietal_alpha_ratio"] = safe_div(frontal_alpha, parietal_alpha)
    return spatial_feats


def process_file_sam40(fpath, ratings_lookup):
    """
    Extract per-channel and spatial features for one SAM40 file.
    Returns a single DataFrame with per-channel rows including spatial features.
    """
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

    # Pre-compute spatial features per epoch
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
            # Merge spatial features directly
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
    print(f"  Features:   {len(final_df.columns) - len(META_COLS)}")
    for task in sorted(final_df['task'].unique()):
        n = len(final_df[final_df['task'] == task])
        print(f"    {task:>12s}: {n} epochs")


if __name__ == "__main__":
    main()

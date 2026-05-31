"""
SAM40 EEG preprocessing pipeline.

This script mirrors the full staged preprocessing flow used in
sam40_preprocessing.py, adapted for SAM40 .mat trial inputs.

Stage 0: .mat -> Raw FIF
Stage 1: pre-ICA cleaning (DC removal, notch/band-pass, CAR)
Stage 2: ICA fitting (+ optional ICLabel annotation)
Stage 3: apply ICA, interpolate bads, 5-second epoching, AutoReject

Inputs:
- sam40/raw/Raw_SAM40/*.mat

Outputs:
- sam40/runs/preprocessing/outputs/EEGData/*_raw.fif
- sam40/runs/preprocessing/outputs/PreICA/*_clean_raw.fif
- sam40/runs/preprocessing/outputs/ICA/*_ica.fif
- sam40/runs/preprocessing/outputs/AutoReject/*_AutoReject-epo.fif
- sam40/runs/preprocessing/outputs/FinalData/*_final_epo.fif
"""

from __future__ import annotations

import argparse
import csv
import os
import re
import sys
import time
import traceback
import warnings
from glob import glob
from pathlib import Path

import mne
import numpy as np
import pandas as pd
import scipy.io
from joblib import Parallel, delayed

_CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_ROOT = os.path.abspath(os.path.join(_CURRENT_DIR, "..", ".."))
REPO_ROOT = os.path.abspath(os.path.join(DATASET_ROOT, ".."))


from mne.preprocessing import ICA
from scipy.signal import welch
from sklearn.decomposition import PCA

try:
    from mne_icalabel import label_components
    IC_LABEL_AVAILABLE = True
except Exception:
    IC_LABEL_AVAILABLE = False

try:
    from autoreject import AutoReject
    AUTOREJECT_AVAILABLE = True
except Exception:
    AUTOREJECT_AVAILABLE = False

RANDOM_SEED = 42
SFREQ = 128
EPOCH_DURATION_S = 5.0
EPOCH_OVERLAP = 0.0

# SAM40 32-channel layout from Coordinates.locs (electrode order 1-32)
SAM40_CHANNELS = [
    "Cz", "Fz", "Fp1", "F7", "F3", "FC1", "C3", "FC5", "FT9", "T7", "CP5", "CP1",
    "P3", "P7", "PO9", "O1", "Pz", "Oz", "O2", "PO10", "P8", "P4", "CP2", "CP6",
    "T8", "FT10", "FC6", "C4", "FC2", "F4", "F8", "Fp2",
]

CONDITION_MAP = {
    "relax": "lo",
    "stroop": "hi",
    "arithmetic": "hi",
    "mirror": "hi",
}

TASK_MAP = {
    "relax": "relax",
    "stroop": "stroop",
    "arithmetic": "arithmetic",
    "mirror": "mirror",
    "mirror_image": "mirror",
}

DEFAULT_INPUT_FOLDER = os.path.join(DATASET_ROOT, "raw", "Raw_SAM40")
DEFAULT_OUTPUT_ROOT = os.path.join(DATASET_ROOT, "runs", "preprocessing", "outputs")
DEFAULT_LOGS_FOLDER = os.path.join(DATASET_ROOT, "runs", "preprocessing", "logs")
DEFAULT_QC_FOLDER = os.path.join(DATASET_ROOT, "runs", "preprocessing", "qc")

FOLDER_EEGDATA = "EEGData"
FOLDER_PREICA = "PreICA"
FOLDER_ICA = "ICA"
FOLDER_AUTOREJECT = "AutoReject"
FOLDER_FINAL = "FinalData"

# =============================================================================
# HELPERS
# =============================================================================

def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def resolve_cli_path(path: str) -> str:
    if os.path.isabs(path):
        return path
    return os.path.normpath(os.path.join(REPO_ROOT, path))


def append_to_csv(filepath: str, row_dict: dict) -> None:
    ensure_dir(os.path.dirname(filepath) or ".")
    file_exists = os.path.isfile(filepath)
    with open(filepath, "a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=row_dict.keys())
        if not file_exists:
            writer.writeheader()
        writer.writerow(row_dict)


def parse_mat_filename(fname: str):
    stem = Path(fname).stem
    match = re.match(r"^(.+?)_sub_(\d+)_trial(\d+)$", stem, flags=re.IGNORECASE)
    if not match:
        return None, None, None, None, None

    task_raw = match.group(1).lower()
    subject = int(match.group(2))
    trial = int(match.group(3))

    task = TASK_MAP.get(task_raw, task_raw)
    condition = CONDITION_MAP.get(task, "hi")
    return subject, task, trial, condition, task_raw


def extract_clean_data(mat_dict: dict, file_name: str) -> np.ndarray:
    if "Clean_data" in mat_dict:
        return np.asarray(mat_dict["Clean_data"], dtype=float)
    for key, value in mat_dict.items():
        if key.startswith("__"):
            continue
        arr = np.asarray(value)
        if arr.ndim == 2 and np.issubdtype(arr.dtype, np.number):
            return np.asarray(arr, dtype=float)
    raise ValueError(f"No usable 2D numeric EEG matrix found in {file_name}")

# =============================================================================
# STAGE 0: MAT -> RAW FIF
# =============================================================================


BP_LOW_FREQ = 1.0
BP_HIGH_FREQ = 45.0
HP_FOR_ICA = 1.0
BP_HIGH_FOR_ICA = 45.0
NOTCH_FREQS = (50,)

FLATLINE_STD_THRESHOLD = 5e-9
HIGH_AMPLITUDE_THRESHOLD = None
MAX_BAD_CHANNELS = None
ENABLE_BAD_CHANNEL_DETECTION = False
COARSE_REJECT_THRESHOLD_V = None

ICA_METHOD = 'infomax'
ICA_MAX_ITER = 3000
ICA_N_COMPONENTS = 0.95
ICLABEL_PROB_THR = 0.8

MIN_EPOCHS_FOR_AR = 4
AR_N_INTERPOLATE = np.array([3, 4, 5, 6, 7])
AR_CONSENSUS_GRID = [0.4, 0.5, 0.6, 0.7]
MIN_EPOCHS_QC = 5
THRESH_AMP_V = 200e-6
THRESH_FLAT_STD = 5e-9

CPU_COUNT = os.cpu_count() or 2
DEFAULT_N_JOBS = max(1, min(15, CPU_COUNT - 1))


def safe_nanmax(x):
    arr = np.asarray(x)
    if np.isfinite(arr).any():
        return float(np.nanmax(np.abs(arr)))
    return np.nan


def parse_recording_name(filename: str):
    base = os.path.basename(filename)
    match = re.match(r'^sub(\d+)_(hi|lo)\.txt$', base.lower())
    if not match:
        return None, None, None
    subject = int(match.group(1))
    condition = match.group(2)
    label = 1 if condition == 'hi' else 0
    return subject, condition, label


def load_ratings(ratings_path: str):
    ratings = {}
    if not os.path.exists(ratings_path):
        return ratings

    with open(ratings_path, 'r', encoding='utf-8') as handle:
        reader = csv.reader(handle)
        for row in reader:
            if len(row) < 3:
                continue
            try:
                subject = int(row[0].strip())
                rest_rating = float(row[1].strip())
                test_rating = float(row[2].strip())
            except Exception:
                continue
            ratings[subject] = {
                'rating_rest': rest_rating,
                'rating_test': test_rating,
            }
    return ratings


def load_txt_matrix(path: str, n_channels: int):
    try:
        data = np.loadtxt(path)
    except Exception:
        data = pd.read_csv(path, header=None, sep=r'\s+', engine='python').values

    data = np.asarray(data, dtype=float)
    if data.ndim == 1:
        data = data[np.newaxis, :]

    if data.shape[1] == n_channels:
        data = data.T
    elif data.shape[0] == n_channels:
        pass
    else:
        raise ValueError(f'Unexpected matrix shape {data.shape} in {path}')

    return data


def to_volts(data: np.ndarray):
    data = np.asarray(data, dtype=float)
    scale = 1e-6 if np.nanmedian(np.abs(data)) > 1e-3 else 1.0
    return data * scale, scale


def create_montage():
    custom_montage = os.path.join(os.path.dirname(__file__), 'montages', 'emotiv_epoc_x_14.sfp')
    if os.path.exists(custom_montage):
        try:
            return mne.channels.read_custom_montage(custom_montage)
        except Exception:
            pass
    return mne.channels.make_standard_montage('standard_1020')


def create_raw(data, sfreq):
    info = mne.create_info(SAM40_CHANNELS, sfreq, ch_types='eeg')
    raw = mne.io.RawArray(data, info, verbose=False)
    raw.set_montage(create_montage(), on_missing='ignore', verbose=False)
    return raw


def calculate_notch_snr_db(data_inst, target_freq=50.0, bandwidth=2.0):
    """
    Compute the notch-frequency SNR in dB.

    Measures residual power at the notch frequency relative to the surrounding
    frequency band. Used as a QC metric for notch filter effectiveness.
    Consolidates the former calculate_notch_residual_db and calculate_robust_snr_db.
    """
    try:
        if isinstance(data_inst, mne.io.BaseRaw):
            data = data_inst.get_data()
            sfreq = float(data_inst.info['sfreq'])
        elif isinstance(data_inst, mne.BaseEpochs):
            data = np.hstack(data_inst.get_data())
            sfreq = float(data_inst.info['sfreq'])
        else:
            return np.nan

        n_ch, n_samp = data.shape
        if n_ch == 0 or n_samp < sfreq:
            return np.nan

        nperseg = int(min(n_samp, sfreq * 4))
        freqs, psd = welch(data, fs=sfreq, nperseg=nperseg, window='hann', average='mean')
        avg_psd = np.mean(psd, axis=0)

        idx_signal = np.where((freqs >= target_freq - bandwidth / 2) & (freqs <= target_freq + bandwidth / 2))[0]
        idx_noise = np.where((freqs >= target_freq - 5.0) & (freqs <= target_freq + 5.0))[0]
        idx_noise = np.setdiff1d(idx_noise, idx_signal)

        if len(idx_signal) == 0 or len(idx_noise) == 0:
            return np.nan

        power_signal = np.mean(avg_psd[idx_signal])
        power_noise = np.mean(avg_psd[idx_noise])
        if power_noise <= 0:
            return np.nan

        return 10 * np.log10(power_signal / power_noise)
    except Exception as exc:
        warnings.warn(f'Notch SNR metric error: {exc}')
        return np.nan


def make_fixed_epochs_from_raw(raw, duration, overlap=0.0, preload=True):
    overlap_duration = duration * overlap
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', category=RuntimeWarning)
        return mne.make_fixed_length_epochs(
            raw,
            duration=duration,
            overlap=overlap_duration,
            preload=preload,
            reject_by_annotation=True,
            verbose=False,
        )


class Logger:
    def __init__(self, log_path: str):
        ensure_dir(os.path.dirname(log_path) or '.')
        self.f = open(log_path, 'w', buffering=1, encoding='utf-8')

    def log(self, msg: str):
        t = time.strftime('%Y-%m-%d %H:%M:%S')
        line = f'[{t}] {msg}'
        print(line)
        try:
            self.f.write(line + '\n')
            self.f.flush()
        except Exception:
            pass

    def close(self):
        try:
            self.f.close()
        except Exception:
            pass


def parse_task_subject_from_base(base_token: str):
    token = str(base_token)
    subject_match = re.search(r'(\d+)', token)
    subject = int(subject_match.group(1)) if subject_match else None
    task = 'sam40'
    return task, subject


# =============================================================================
# STAGE 0: TXT -> RAW FIF
# =============================================================================


class SAM40Stage0:
    def __init__(self, input_folder, output_folder, logs_folder, qc_folder, n_jobs=1):
        self.input_folder = input_folder
        self.output_folder = output_folder
        self.logs_folder = logs_folder
        self.qc_folder = qc_folder
        self.n_jobs = n_jobs
        self.summary_file = os.path.join(self.qc_folder, "summary_stage0_mat_to_raw.csv")

        ensure_dir(self.output_folder)
        ensure_dir(self.logs_folder)
        ensure_dir(self.qc_folder)

    def discover_recordings(self):
        files = []
        for fname in sorted(os.listdir(self.input_folder)):
            if not fname.lower().endswith(".mat"):
                continue
            subject, task, trial, condition, task_raw = parse_mat_filename(fname)
            if subject is None:
                continue
            files.append(
                {
                    "path": os.path.join(self.input_folder, fname),
                    "file": fname,
                    "subject": subject,
                    "task": task,
                    "task_raw": task_raw,
                    "trial": trial,
                    "condition": condition,
                }
            )
        files.sort(key=lambda x: (x["subject"], x["task"], x["trial"]))
        return files

    def create_manifest(self, records):
        if not records:
            return
        manifest_path = os.path.join(self.qc_folder, "sam40_manifest.csv")
        pd.DataFrame(records).to_csv(manifest_path, index=False)
        print(f"[Manifest] Saved recording manifest to {manifest_path}")

    def _build_raw(self, data: np.ndarray):
        info = mne.create_info(SAM40_CHANNELS, SFREQ, ch_types="eeg")
        raw = mne.io.RawArray(data, info, verbose=False)

        montage = mne.channels.make_standard_montage("standard_1020")
        montage_by_lower = {ch.lower(): ch for ch in montage.ch_names}
        rename_map = {}
        for ch in raw.ch_names:
            resolved = montage_by_lower.get(ch.lower())
            if resolved is not None and resolved != ch:
                rename_map[ch] = resolved
        if rename_map:
            raw.rename_channels(rename_map)

        raw.set_montage(montage, on_missing="ignore", verbose=False)
        return raw

    def process_recording(self, info):
        path = info["path"]
        base = f"sub{info['subject']}_{info['condition']}_{info['task']}_trial{info['trial']}"
        logger = Logger(os.path.join(self.logs_folder, f"{base}_stage0_{os.getpid()}.log"))

        try:
            logger.log(f"Stage0 start: {info['file']}")
            mat_data = scipy.io.loadmat(path)
            data = extract_clean_data(mat_data, info["file"])
            logger.log(f"Loaded matrix shape: {tuple(data.shape)}")

            if data.ndim != 2:
                raise ValueError(f"Expected 2D matrix, got ndim={data.ndim}")

            if data.shape[0] == len(SAM40_CHANNELS):
                pass
            elif data.shape[1] == len(SAM40_CHANNELS):
                data = data.T
                logger.log("Transposed matrix to channels x samples")
            else:
                raise ValueError(
                    f"Expected one dimension to be {len(SAM40_CHANNELS)} channels, got {tuple(data.shape)}"
                )

            data_v, scale = to_volts(data)
            logger.log(f"Applied unit scale factor: {scale:g}")

            raw = self._build_raw(data_v)
            out_path = os.path.join(self.output_folder, f"{base}_raw.fif")
            raw.save(out_path, overwrite=True, verbose=False)
            logger.log(f"Saved raw FIF: {out_path}")

            append_to_csv(
                self.summary_file,
                {
                    "file": info["file"],
                    "subject": info["subject"],
                    "task": info["task"],
                    "trial": info["trial"],
                    "condition": info["condition"],
                    "n_channels": int(data_v.shape[0]),
                    "n_samples": int(data_v.shape[1]),
                    "sfreq": int(SFREQ),
                    "scale_factor": float(scale),
                    "output_file": os.path.basename(out_path),
                },
            )

            logger.close()
            return out_path
        except Exception as exc:
            logger.log(f"Stage0 failed: {exc}\n{traceback.format_exc()}")
            logger.close()
            return None

    def process_all(self):
        recordings = self.discover_recordings()
        print(f"Stage0: Found {len(recordings)} SAM40 recordings.")
        self.create_manifest(recordings)

        if not recordings:
            return []

        results = Parallel(n_jobs=self.n_jobs)(
            delayed(self.process_recording)(info) for info in recordings
        )
        created = [item for item in results if item]
        print(f"Stage0: Created {len(created)} raw FIF files.")
        return created

# =============================================================================
# ORCHESTRATION
# =============================================================================


class SAM40Stage1:
    def __init__(self, input_folder, output_folder, logs_folder, qc_folder, n_jobs=1, max_bad_channels=6):
        self.input_folder = input_folder
        self.output_folder = output_folder
        self.logs_folder = logs_folder
        self.qc_folder = qc_folder
        self.n_jobs = n_jobs
        self.max_bad_channels = max_bad_channels
        self.summary_file = os.path.join(qc_folder, 'summary_stage1_filtering.csv')

        ensure_dir(self.output_folder)
        ensure_dir(self.logs_folder)
        ensure_dir(self.qc_folder)

    def detect_bad_channels_eeg(self, raw):
        try:
            if not ENABLE_BAD_CHANNEL_DETECTION:
                return []
            data = raw.get_data()
            if data.size == 0 or data.shape[1] < 2:
                return []
            chan_std = np.nanstd(data, axis=1)
            bads = []
            for idx, std_val in enumerate(chan_std):
                if (not np.isfinite(std_val)) or (std_val < FLATLINE_STD_THRESHOLD):
                    bads.append(raw.ch_names[idx])
            return bads
        except Exception:
            return []

    def _process_file_inner(self, raw_fif):
        raw_fif = str(raw_fif)
        base = os.path.basename(raw_fif).replace('_raw.fif', '')
        task, subject = parse_task_subject_from_base(base)
        logger = Logger(os.path.join(self.logs_folder, f'{base}_stage1_{os.getpid()}.log'))

        try:
            logger.log(f'Stage1 start: {base}')
            raw = mne.io.read_raw_fif(raw_fif, preload=True, verbose=False)
            duration_s = raw.n_times / float(raw.info['sfreq'])

            notch_residual_pre_db = calculate_notch_snr_db(raw, target_freq=50.0)

            try:
                raw.apply_function(lambda x: x - np.mean(x), channel_wise=True, verbose=False)
                logger.log('Applied explicit DC removal.')
            except Exception as exc:
                logger.log(f'DC removal warning: {exc}')

            bads = self.detect_bad_channels_eeg(raw)
            if bads:
                logger.log(f'Marking {len(bads)} bad channels: {bads}')
                raw.info['bads'] = list(dict.fromkeys(list(raw.info.get('bads', [])) + bads))
            else:
                logger.log('Skipping bad-channel detection for SAM40 minimal preprocessing.')

            try:
                raw.notch_filter(NOTCH_FREQS, phase='zero', fir_design='firwin', verbose=False)
                raw.filter(l_freq=BP_LOW_FREQ, h_freq=BP_HIGH_FREQ, fir_design='firwin', phase='zero', verbose=False)
                logger.log(f'Applied notch {NOTCH_FREQS} and band-pass {BP_LOW_FREQ}-{BP_HIGH_FREQ} Hz.')
            except Exception as exc:
                logger.log(f'Filtering warning: {exc}')

            notch_residual_post_db = calculate_notch_snr_db(raw, target_freq=50.0)
            attenuation = np.nan
            if not np.isnan(notch_residual_pre_db) and not np.isnan(notch_residual_post_db):
                attenuation = notch_residual_pre_db - notch_residual_post_db
                logger.log(f'50 Hz attenuation: {attenuation:.2f} dB')

            try:
                has_avg_proj = any('average' in str(p.get('desc', '')).lower() for p in raw.info.get('projs', []))
                if not has_avg_proj:
                    raw.set_eeg_reference('average', projection=True, verbose=False)
                if raw.proj:
                    raw.apply_proj(verbose=False)
                    logger.log('Applied average reference projection.')
            except Exception as exc:
                logger.log(f'CAR warning: {exc}')

            out_path = os.path.join(self.output_folder, f'{base}_clean_raw.fif')
            raw.save(out_path, overwrite=True, verbose=False)
            logger.log(f'Saved cleaned raw: {out_path}')

            append_to_csv(self.summary_file, {
                'file_base': base,
                'task': task,
                'condition': 'hi' if '_hi' in base.lower() else 'lo',
                'subject': subject,
                'duration_s': round(duration_s, 2),
                'n_bad_channels': len(raw.info.get('bads', [])),
                'snr_50hz_pre_db': round(notch_residual_pre_db, 2) if not np.isnan(notch_residual_pre_db) else np.nan,
                'snr_50hz_post_db': round(notch_residual_post_db, 2) if not np.isnan(notch_residual_post_db) else np.nan,
                'snr_attenuation_db': round(attenuation, 2) if not np.isnan(attenuation) else np.nan,
                'notch_residual_50hz_pre_db': round(notch_residual_pre_db, 2) if not np.isnan(notch_residual_pre_db) else np.nan,
                'notch_residual_50hz_post_db': round(notch_residual_post_db, 2) if not np.isnan(notch_residual_post_db) else np.nan,
                'notch_attenuation_db': round(attenuation, 2) if not np.isnan(attenuation) else np.nan,
                'clean_integrity_check': 'PASS' if (np.isnan(attenuation) or attenuation > 0) else 'WARN',
            })

            logger.close()
            return out_path
        except Exception as exc:
            logger.log(f'Stage1 failed: {exc}\n{traceback.format_exc()}')
            logger.close()
            return None

    def process_all(self):
        files = [os.path.join(self.input_folder, f) for f in os.listdir(self.input_folder) if f.endswith('_raw.fif')]
        files.sort()
        results = Parallel(n_jobs=self.n_jobs)(delayed(self._process_file_inner)(path) for path in files)
        return [item for item in results if item]


# =============================================================================
# STAGE 2: ICA
# =============================================================================


class SAM40Stage2:
    def __init__(self, stage1_folder, output_folder, logs_folder, qc_folder, n_jobs=1):
        self.stage1_folder = stage1_folder
        self.output_folder = output_folder
        self.logs_folder = logs_folder
        self.qc_folder = qc_folder
        self.n_jobs = n_jobs
        self.summary_file = os.path.join(qc_folder, 'summary_stage2_ica.csv')

        ensure_dir(self.output_folder)
        ensure_dir(self.logs_folder)
        ensure_dir(self.qc_folder)

    def _process_file_inner(self, clean_raw_fif):
        clean_raw_fif = str(clean_raw_fif)
        base = os.path.basename(clean_raw_fif).replace('_clean_raw.fif', '')
        task, subject = parse_task_subject_from_base(base)
        logger = Logger(os.path.join(self.logs_folder, f'{base}_stage2_{os.getpid()}.log'))

        try:
            logger.log(f'Stage2 start: {base}')
            raw_clean = mne.io.read_raw_fif(clean_raw_fif, preload=True, verbose=False)
            raw_for_ica = raw_clean.copy()

            bad_channels = list(raw_for_ica.info.get('bads', []))
            if bad_channels:
                logger.log(f'Excluding {len(bad_channels)} bad channels from ICA fit: {bad_channels}')
                raw_for_ica.drop_channels(bad_channels)

            raw_for_ica.filter(l_freq=HP_FOR_ICA, h_freq=BP_HIGH_FOR_ICA, verbose=False)
            logger.log(f'Filtered for ICA fit at {HP_FOR_ICA}-{BP_HIGH_FOR_ICA} Hz on {len(raw_for_ica.ch_names)} channels.')

            if COARSE_REJECT_THRESHOLD_V is None:
                logger.log('Skipping coarse reject before ICA for minimal SAM40 preprocessing.')
            else:
                try:
                    epochs_temp = mne.make_fixed_length_epochs(raw_for_ica, duration=EPOCH_DURATION_S, preload=True, verbose=False)
                    good_idx = []
                    for idx in range(len(epochs_temp)):
                        epoch_data = epochs_temp.get_data()[idx]
                        peak_to_peak = np.ptp(epoch_data, axis=1).max()
                        if peak_to_peak < COARSE_REJECT_THRESHOLD_V:
                            good_idx.append(idx)

                    rejected = len(epochs_temp) - len(good_idx)
                    if rejected > 0:
                        logger.log(f'Coarse reject removed {rejected}/{len(epochs_temp)} epochs before ICA.')

                    if len(good_idx) >= 2:
                        temp_data = np.concatenate([epochs_temp.get_data()[idx] for idx in good_idx], axis=1)
                        raw_for_ica = mne.io.RawArray(temp_data, epochs_temp.info.copy(), verbose=False)
                        logger.log(f'Using {len(good_idx)} clean segments for ICA fit.')
                    else:
                        logger.log('Too few clean segments after coarse reject; using full data for ICA.')
                except Exception as exc:
                    logger.log(f'Coarse reject skipped: {exc}')

            n_channels_ica = len(raw_for_ica.ch_names)
            max_components = n_channels_ica - 1
            if max_components < 2:
                logger.log(
                    f'Skipping ICA: only {n_channels_ica} channel(s) available for ICA fit, '
                    f'so max supported n_components is {max_components}.'
                )
                logger.close()
                return None

            x = raw_for_ica.get_data().T
            if isinstance(ICA_N_COMPONENTS, float) and 0 < ICA_N_COMPONENTS <= 1:
                pca = PCA().fit(x)
                cumsum = pca.explained_variance_ratio_.cumsum()
                n_components = int(np.searchsorted(cumsum, ICA_N_COMPONENTS) + 1)
                n_components = max(2, min(n_components, max_components))
                logger.log(
                    f'PCA variance target {ICA_N_COMPONENTS:.0%} -> {n_components} ICA components '
                    f'(max allowed: {max_components})'
                )
            else:
                n_components = max(2, min(int(ICA_N_COMPONENTS), max_components))
                logger.log(f'Using fixed ICA components: {n_components} (max allowed: {max_components})')

            ica = ICA(
                method=ICA_METHOD,
                fit_params=dict(extended=True),
                max_iter=ICA_MAX_ITER,
                n_components=n_components,
                random_state=RANDOM_SEED,
            )
            ica.fit(raw_for_ica, verbose=False)
            logger.log(f'ICA fit complete with {ica.n_components_} components.')

            ica_out = os.path.join(self.output_folder, base + '_ica.fif')

            mean_artifact_prob = np.nan
            std_artifact_prob = np.nan

            if IC_LABEL_AVAILABLE:
                try:
                    raw_for_label = raw_clean.copy()
                    raw_for_label.filter(l_freq=1.0, h_freq=45.0, verbose=False)
                    epochs_label = make_fixed_epochs_from_raw(raw_for_label, duration=EPOCH_DURATION_S, overlap=0.0, preload=True)
                    if len(epochs_label) == 0:
                        logger.log('Skipping ICLabel because no epochs were created for labeling.')
                    else:
                        with warnings.catch_warnings():
                            warnings.simplefilter('ignore')
                            labels_info = label_components(epochs_label, ica, method='iclabel')

                        probs = labels_info.get('y_pred_proba', [])
                        labels = labels_info.get('labels', [])
                        excluded_probs = []
                        excluded_labels = []

                        for idx, lab in enumerate(labels):
                            try:
                                prob = float(np.max(probs[idx]))
                            except Exception:
                                prob = 0.0

                            lab_text = lab.lower() if hasattr(lab, 'lower') else str(lab).lower()
                            should_exclude = prob >= ICLABEL_PROB_THR and any(token in lab_text for token in ['muscle', 'eye', 'heart', 'line', 'chan'])
                            if should_exclude:
                                ica.exclude.append(idx)
                                excluded_probs.append(prob)
                                excluded_labels.append(lab_text)

                        if excluded_probs:
                            mean_artifact_prob = float(np.mean(excluded_probs))
                            std_artifact_prob = float(np.std(excluded_probs))
                        logger.log(f'ICLabel excluded {len(ica.exclude)} components: {sorted(set(excluded_labels)) if excluded_labels else "none"}')
                except Exception as exc:
                    logger.log(f'ICLabel failed: {exc}')

            ica.save(ica_out, overwrite=True)
            logger.log(f'Saved ICA: {ica_out}')

            n_comp_total = int(getattr(ica, 'n_components_', 0) or 0)
            n_comp_excl = int(len(getattr(ica, 'exclude', [])))
            pct_excl = round((n_comp_excl / max(1, n_comp_total)) * 100.0, 1)

            append_to_csv(self.summary_file, {
                'file_base': base,
                'task': task,
                'condition': 'hi' if '_hi' in base.lower() else 'lo',
                'subject': subject,
                'n_components_total': n_comp_total,
                'n_components_excluded': n_comp_excl,
                'percent_excluded': pct_excl,
                'mean_artifact_prob': round(mean_artifact_prob, 3) if not np.isnan(mean_artifact_prob) else 0.0,
                'std_artifact_prob': round(std_artifact_prob, 3) if not np.isnan(std_artifact_prob) else 0.0,
                'iclabel_available': str(IC_LABEL_AVAILABLE),
            })

            logger.close()
            return ica_out
        except Exception as exc:
            logger.log(f'Stage2 failed: {exc}\n{traceback.format_exc()}')
            logger.close()
            return None

    def process_all(self):
        files = [os.path.join(self.stage1_folder, f) for f in os.listdir(self.stage1_folder) if f.endswith('_clean_raw.fif')]
        files.sort()
        results = Parallel(n_jobs=self.n_jobs)(delayed(self._process_file_inner)(path) for path in files)
        return [item for item in results if item]


# =============================================================================
# STAGE 3: ICA -> 5S EPOCHS -> AUTOREJECT
# =============================================================================


class SAM40Stage3:
    def __init__(
        self,
        stage1_folder,
        stage2_folder,
        output_folder,
        logs_folder,
        qc_folder,
        n_jobs=1,
        min_epochs_for_ar=4,
        final_data_folder=None,
    ):
        self.stage1_folder = stage1_folder
        self.stage2_folder = stage2_folder
        self.output_folder = output_folder
        self.logs_folder = logs_folder
        self.qc_folder = qc_folder
        self.n_jobs = n_jobs
        self.min_epochs_for_ar = min_epochs_for_ar
        self.final_data_folder = str(final_data_folder)
        self.summary_file = os.path.join(qc_folder, 'summary_stage3_yield.csv')

        ensure_dir(self.output_folder)
        ensure_dir(self.logs_folder)
        ensure_dir(self.qc_folder)
        ensure_dir(self.final_data_folder)

    def _match_files(self):
        cr_map = {
            f.replace('_clean_raw.fif', ''): os.path.join(self.stage1_folder, f)
            for f in os.listdir(self.stage1_folder)
            if f.endswith('_clean_raw.fif')
        }
        pairs = []
        for f in os.listdir(self.stage2_folder):
            if f.endswith('_ica.fif'):
                base = f.replace('_ica.fif', '')
                if base in cr_map:
                    pairs.append((cr_map[base], os.path.join(self.stage2_folder, f)))
        pairs.sort(key=lambda pair: os.path.basename(pair[0]))
        return pairs

    def _process_pair_inner(self, clean_raw_fif, ica_fif):
        clean_raw_fif = str(clean_raw_fif)
        ica_fif = str(ica_fif)
        base = os.path.basename(clean_raw_fif).replace('_clean_raw.fif', '')
        task, subject = parse_task_subject_from_base(base)
        condition = 'hi' if '_hi' in base.lower() else 'lo'
        logger = Logger(os.path.join(self.logs_folder, f'{base}_stage3_{os.getpid()}.log'))

        try:
            logger.log(f'Stage3 start: {base}')
            raw_clean = mne.io.read_raw_fif(clean_raw_fif, preload=True, verbose=False)
            ica = mne.preprocessing.read_ica(ica_fif)

            logger.log('Applying ICA to continuous raw.')
            raw_ica = ica.apply(raw_clean, exclude=getattr(ica, 'exclude', []), verbose=False)

            bad_channels = list(raw_ica.info.get('bads', []))
            if bad_channels:
                logger.log(f'Interpolating {len(bad_channels)} bad channels after ICA: {bad_channels}')
                try:
                    raw_ica.interpolate_bads(reset_bads=True, verbose=False)
                except Exception as exc:
                    logger.log(f'Interpolation warning: {exc}')

            logger.log(f'Creating {EPOCH_DURATION_S:.1f}s epochs with {EPOCH_OVERLAP * 100:.0f}% overlap.')
            epochs = make_fixed_epochs_from_raw(raw_ica, duration=EPOCH_DURATION_S, overlap=EPOCH_OVERLAP, preload=True)

            n_epochs_initial = len(epochs)
            logger.log(f'Created {n_epochs_initial} epochs.')

            if n_epochs_initial == 0:
                logger.log('No epochs created; skipping file.')
                logger.close()
                return None

            epochs_clean = epochs
            ar_applied = False
            n_dropped = 0
            n_interpolated = 0

            if AUTOREJECT_AVAILABLE and n_epochs_initial >= self.min_epochs_for_ar:
                try:
                    with warnings.catch_warnings():
                        warnings.simplefilter('ignore', category=RuntimeWarning)
                        ar = AutoReject(
                            n_interpolate=AR_N_INTERPOLATE,
                            consensus=AR_CONSENSUS_GRID,
                            cv=min(5, n_epochs_initial),
                            n_jobs=1,
                            random_state=RANDOM_SEED,
                            verbose=False,
                        )
                        epochs_clean, reject_log = ar.fit_transform(epochs, return_log=True)
                    ar_applied = True
                    n_dropped = int(np.sum(reject_log.bad_epochs))
                    interpolated_mask = np.any(reject_log.labels == 1, axis=1)
                    n_interpolated = int(np.sum(~reject_log.bad_epochs & interpolated_mask))
                    logger.log(f'AutoReject dropped {n_dropped} epochs and interpolated {n_interpolated} epochs.')
                except Exception as exc:
                    logger.log(f'AutoReject failed: {exc}; continuing without repair.')
                    epochs_clean = epochs
            else:
                logger.log('Skipping AutoReject because it is unavailable or too few epochs.')

            n_epochs_final = len(epochs_clean)
            duration_raw_s = raw_ica.n_times / float(raw_ica.info['sfreq'])
            seconds_covered = min(duration_raw_s, n_epochs_final * EPOCH_DURATION_S)
            yield_pct = (seconds_covered / duration_raw_s) * 100.0 if duration_raw_s > 0 else 0.0

            final_notch_residual = np.nan
            if n_epochs_final > 0:
                final_notch_residual = calculate_notch_snr_db(epochs_clean, target_freq=50.0)

            logger.log(f'Yield: {yield_pct:.1f}%')
            logger.log(f'Final epochs: {n_epochs_final}')

            out = None
            if n_epochs_final > 0:
                out = os.path.join(self.output_folder, f'{base}_AutoReject-epo.fif')
                epochs_clean.save(out, overwrite=True, verbose=False)

                ensure_dir(self.final_data_folder)
                final_out = os.path.join(self.final_data_folder, f'{base}_final_epo.fif')
                epochs_clean.save(final_out, overwrite=True, verbose=False)
                logger.log(f'Saved final epochs: {final_out}')

                qc_counts_file = os.path.join(self.qc_folder, 'epoch_counts.csv')
                append_to_csv(qc_counts_file, {
                    'subject': subject,
                    'task': task,
                    'condition': condition,
                    'n_epochs': int(n_epochs_final),
                    'file_base': base,
                })

            append_to_csv(self.summary_file, {
                'file_base': base,
                'task': task,
                'condition': condition,
                'subject': subject,
                'duration_raw_s': round(duration_raw_s, 1),
                'n_epochs_initial': int(n_epochs_initial),
                'n_epochs_final': int(n_epochs_final),
                'autoreject_available': str(AUTOREJECT_AVAILABLE),
                'autoreject_applied': str(ar_applied),
                'n_dropped': int(n_dropped),
                'n_interpolated': int(n_interpolated),
                'yield_pct': round(yield_pct, 2),
                'final_snr_db': round(final_notch_residual, 2) if not np.isnan(final_notch_residual) else 0.0,
                'final_notch_residual_db': round(final_notch_residual, 2) if not np.isnan(final_notch_residual) else 0.0,
                'status': 'VALID' if yield_pct >= 20.0 else 'DROPPED',
            })

            logger.close()
            return out
        except Exception as exc:
            logger.log(f'Stage3 failed: {exc}\n{traceback.format_exc()}')
            logger.close()
            return None

    def process_all(self):
        pairs = self._match_files()
        print(f'Stage3: Processing {len(pairs)} paired recordings.')
        results = Parallel(n_jobs=self.n_jobs)(delayed(self._process_pair_inner)(cr, ic) for cr, ic in pairs)
        return [item for item in results if item]


# =============================================================================
# QC
# =============================================================================


def compute_file_qc(fpath):
    record = {'file': os.path.basename(fpath)}
    try:
        epochs = mne.read_epochs(fpath, preload=True, verbose=False)
    except Exception as exc:
        record.update({'error': f'read_error: {exc}'})
        return record

    info = epochs.info
    sfreq = info.get('sfreq', np.nan)
    bads = set(info.get('bads', []))
    ch_names = list(epochs.ch_names)
    good_ch_names = [ch for ch in ch_names if ch not in bads]

    try:
        data = epochs.get_data(copy=True)
    except Exception as exc:
        record.update({'error': f'get_data_error: {exc}'})
        return record

    if data.size == 0 or not np.isfinite(data).any():
        record.update({'error': 'no_data_or_all_nan'})
        return record

    flat = data.reshape(-1)
    max_abs = safe_nanmax(flat)
    percent_nan = 100.0 * np.isnan(flat).sum() / flat.size

    try:
        good_idx = [ch_names.index(ch) for ch in good_ch_names]
        if good_idx:
            ch_std_all = np.nanstd(data[:, good_idx, :], axis=(0, 2))
            n_flat_good = int(np.sum(ch_std_all < THRESH_FLAT_STD))
            pct_flat_good = 100.0 * n_flat_good / max(1, len(good_ch_names))
        else:
            pct_flat_good = 0.0
    except Exception:
        pct_flat_good = 0.0

    n_high = int(np.sum(np.abs(flat) > THRESH_AMP_V))
    pct_high = 100.0 * n_high / flat.size

    try:
        ptp_epochs = np.ptp(data, axis=2)
        ptp_median_uv = float(np.median(ptp_epochs) * 1e6)
    except Exception:
        ptp_median_uv = np.nan

    flag = 'PASS'
    notes = []
    if len(epochs) < MIN_EPOCHS_QC:
        flag = 'REVIEW'
        notes.append('few_epochs')
    if pct_flat_good > 18:
        flag = 'REVIEW'
        notes.append('flat_channels')
    if pct_high > 2:
        flag = 'REVIEW'
        notes.append('many_high_amp')
    if max_abs is not None and np.isfinite(max_abs) and max_abs > THRESH_AMP_V:
        flag = 'REVIEW'
        notes.append('very_high_amplitude')

    record.update({
        'n_epochs': int(len(epochs)),
        'sfreq': float(sfreq) if np.isfinite(sfreq) else np.nan,
        'max_abs_uv': float(max_abs) * 1e6 if np.isfinite(max_abs) else np.nan,
        'pct_nan': float(percent_nan),
        'ptp_median_uv': ptp_median_uv,
        'quality_flag': flag,
        'notes': ';'.join(notes),
    })
    return record


def run_session_qc(post_folder, qc_out_folder):
    ensure_dir(qc_out_folder)
    fif_files = sorted(glob(os.path.join(post_folder, '*_AutoReject-epo.fif')))
    if not fif_files:
        print(f'No FIF files found in {post_folder} for QC.')
        return None

    print(f'Running QC over {len(fif_files)} files.')
    qc_records = Parallel(n_jobs=DEFAULT_N_JOBS)(delayed(compute_file_qc)(path) for path in fif_files)
    df = pd.DataFrame(qc_records)
    out_csv = os.path.join(qc_out_folder, 'session_qc_detailed_summary.csv')
    df.to_csv(out_csv, index=False)
    print(f'QC summary saved to {out_csv}')
    return out_csv


# =============================================================================
# MAIN
# =============================================================================


def main():
    parser = argparse.ArgumentParser(
        description="SAM40 EEG preprocessing (full SAM40-style staged pipeline)."
    )
    parser.add_argument(
        "--input-folder",
        default=DEFAULT_INPUT_FOLDER,
        help="Path to sam40/raw/Raw_SAM40 containing trial .mat files.",
    )
    parser.add_argument(
        "--output-folder",
        default=DEFAULT_OUTPUT_ROOT,
        help="Root folder for SAM40 preprocessing outputs.",
    )
    parser.add_argument(
        "--logs-folder",
        default=DEFAULT_LOGS_FOLDER,
        help="Root folder for SAM40 preprocessing logs.",
    )
    parser.add_argument(
        "--qc-folder",
        default=DEFAULT_QC_FOLDER,
        help="Root folder for SAM40 preprocessing qc.",
    )
    parser.add_argument(
        "--n-jobs",
        type=int,
        default=DEFAULT_N_JOBS,
        help="Parallel workers for each stage.",
    )
    args = parser.parse_args()

    input_folder = resolve_cli_path(args.input_folder)
    output_root = resolve_cli_path(args.output_folder)
    logs_folder = resolve_cli_path(args.logs_folder)
    qc_folder = resolve_cli_path(args.qc_folder)
    n_jobs = max(1, int(args.n_jobs))

    if not os.path.exists(input_folder):
        raise FileNotFoundError(f"Input folder not found: {input_folder}")

    mne.set_log_level("WARNING")
    
    paths = {
        "stage0": os.path.join(output_root, FOLDER_EEGDATA),
        "stage1": os.path.join(output_root, FOLDER_PREICA),
        "stage2": os.path.join(output_root, FOLDER_ICA),
        "stage3": os.path.join(output_root, FOLDER_AUTOREJECT),
        "final": os.path.join(output_root, FOLDER_FINAL),
        "logs": logs_folder,
        "qc": qc_folder,
    }

    for path in paths.values():
        ensure_dir(path)

    print("=" * 72)
    print("SAM40 EEG PREPROCESSING (SAM40-ALIGNED)")
    print("=" * 72)
    print(f"Input folder  : {input_folder}")
    print(f"Output folder : {output_root}")
    print(f"Sampling rate : {SFREQ} Hz")
    print(f"Workers       : {n_jobs}")

    # Stage 0: MAT -> Raw FIF
    stage0 = SAM40Stage0(
        input_folder=input_folder,
        output_folder=paths["stage0"],
        logs_folder=paths["logs"],
        qc_folder=paths["qc"],
        n_jobs=n_jobs,
    )
    stage0.process_all()

    # Stage 1/2/3: reuse hardened SAM40 pipeline stages.
    stage1 = SAM40Stage1(
        input_folder=paths["stage0"],
        output_folder=paths["stage1"],
        logs_folder=paths["logs"],
        qc_folder=paths["qc"],
        n_jobs=n_jobs,
        max_bad_channels=MAX_BAD_CHANNELS,
    )
    stage1.process_all()

    stage2 = SAM40Stage2(
        stage1_folder=paths["stage1"],
        output_folder=paths["stage2"],
        logs_folder=paths["logs"],
        qc_folder=paths["qc"],
        n_jobs=n_jobs,
    )
    stage2.process_all()

    stage3 = SAM40Stage3(
        stage1_folder=paths["stage1"],
        stage2_folder=paths["stage2"],
        output_folder=paths["stage3"],
        logs_folder=paths["logs"],
        qc_folder=paths["qc"],
        n_jobs=n_jobs,
        min_epochs_for_ar=MIN_EPOCHS_FOR_AR,
        final_data_folder=paths["final"],
    )
    stage3.process_all()

    print("\n--- Session QC ---")
    run_session_qc(post_folder=paths["stage3"], qc_out_folder=paths["qc"])

    print("\n--- Pipeline Complete ---")
    print(f"Final valid epochs available in: {paths['final']}")

if __name__ == "__main__":
    main()

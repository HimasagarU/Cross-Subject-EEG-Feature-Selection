"""
STEW workload EEG preprocessing pipeline.

This script mirrors the legacy preprocessing flow used for the private dataset,
but adapts it for the STEW workload dataset:

Stage 0: text files -> Raw FIF
Stage 1: pre-ICA cleaning, bad channel marking, notch/band-pass filtering, CAR
Stage 2: ICA fitting and optional ICLabel annotation
Stage 3: apply ICA, interpolate bad channels, 5-second epoching, AutoReject

Labels are recording-level:
0 = lo condition
1 = hi condition
The self-rating from ratings.txt is preserved as metadata only.
"""

from __future__ import annotations

import argparse
import csv
import os
import re
import time
import traceback
import warnings
from glob import glob

import mne
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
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


# =============================================================================
# CONFIGURATION

_CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
STEW_ROOT = os.path.abspath(os.path.join(_CURRENT_DIR, '..', '..'))

RANDOM_SEED = 42
SFREQ = 128
EPOCH_DURATION_S = 5.0
EPOCH_OVERLAP = 0.0

EEG_CHANNELS = [
    'AF3', 'F7', 'F3', 'FC5', 'T7', 'P7', 'O1',
    'O2', 'P8', 'T8', 'FC6', 'F4', 'F8', 'AF4'
]

DEFAULT_DATASET_FOLDER = os.path.join(STEW_ROOT, 'raw', 'STEW Dataset')
DEFAULT_PREPROCESSED_DIR = os.path.join(STEW_ROOT, 'runs', 'preprocessing', 'outputs')
PREPROCESSED_DIR = DEFAULT_PREPROCESSED_DIR
STAGE0_OUT = os.path.join(PREPROCESSED_DIR, 'EEGData')
STAGE1_OUT = os.path.join(PREPROCESSED_DIR, 'PreICA')
STAGE2_OUT = os.path.join(PREPROCESSED_DIR, 'ICA')
STAGE3_OUT = os.path.join(PREPROCESSED_DIR, 'AutoReject')
FINAL_DATA_FOLDER = os.path.join(PREPROCESSED_DIR, 'FinalData')
LOGS_FOLDER = os.path.join(STEW_ROOT, 'runs', 'preprocessing', 'logs')
QC_FOLDER = os.path.join(STEW_ROOT, 'runs', 'preprocessing', 'qc')

RAW_FILE_GLOB = 'sub*_*.txt'
RATINGS_FILE = 'ratings.txt'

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

# HELPERS
# =============================================================================

def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def append_to_csv(filepath: str, row_dict: dict):
    ensure_dir(os.path.dirname(filepath) or '.')
    file_exists = os.path.isfile(filepath)
    with open(filepath, 'a', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=row_dict.keys())
        if not file_exists:
            writer.writeheader()
        writer.writerow(row_dict)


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
    info = mne.create_info(EEG_CHANNELS, sfreq, ch_types='eeg')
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
    task = 'stew'
    return task, subject


# =============================================================================
# STAGE 0: TXT -> RAW FIF
# =============================================================================

class STEWPreprocessor:
    def __init__(self, input_folder, output_folder, n_jobs=1):
        self.input_folder = input_folder
        self.output_folder = output_folder
        self.n_jobs = n_jobs
        self.summary_file = os.path.join(QC_FOLDER, 'stew_manifest.csv')
        self.ratings = load_ratings(os.path.join(self.input_folder, RATINGS_FILE))

        ensure_dir(self.output_folder)
        ensure_dir(QC_FOLDER)

    def discover_recordings(self):
        files = []
        pattern = os.path.join(self.input_folder, RAW_FILE_GLOB)
        for path in sorted(glob(pattern)):
            if not os.path.isfile(path):
                continue
            name = os.path.basename(path)
            if name.lower() == RATINGS_FILE:
                continue

            subject, condition, label = parse_recording_name(name)
            if subject is None:
                continue

            rating_info = self.ratings.get(subject, {})
            files.append({
                'path': path,
                'file': name,
                'subject': subject,
                'condition': condition,
                'label': label,
                'rating_rest': rating_info.get('rating_rest', np.nan),
                'rating_test': rating_info.get('rating_test', np.nan),
                'rating_available': subject in self.ratings,
            })

        files.sort(key=lambda item: (item['subject'], item['condition']))
        return files

    def create_manifest(self, records):
        if not records:
            return
        df = pd.DataFrame(records)
        manifest_path = os.path.join(QC_FOLDER, 'stew_manifest.csv')
        df.to_csv(manifest_path, index=False)
        print(f'[Manifest] Saved recording manifest to {manifest_path}')

    def process_recording(self, info):
        path = info['path']
        base = os.path.basename(path).replace('.txt', '')
        logger = Logger(os.path.join(LOGS_FOLDER, f'{base}_stage0_{os.getpid()}.log'))

        try:
            logger.log(f'Stage0 start: {base}')
            data = load_txt_matrix(path, len(EEG_CHANNELS))
            data, scale = to_volts(data)
            logger.log(f'Loaded matrix {data.shape[1]} samples x {data.shape[0]} channels; scale={scale:g}')

            raw = create_raw(data, SFREQ)
            out_path = os.path.join(self.output_folder, f'{base}_raw.fif')
            raw.save(out_path, overwrite=True, verbose=False)
            logger.log(f'Saved raw FIF: {out_path}')

            logger.close()
            return out_path
        except Exception as exc:
            logger.log(f'Stage0 failed: {exc}\n{traceback.format_exc()}')
            logger.close()
            return None

    def process_all(self):
        recordings = self.discover_recordings()
        print(f'Stage0: Found {len(recordings)} STEW recordings.')
        self.create_manifest(recordings)
        results = Parallel(n_jobs=self.n_jobs)(delayed(self.process_recording)(info) for info in recordings)
        created = [item for item in results if item]
        print(f'Stage0: Created {len(created)} raw FIF files.')
        return created


# =============================================================================
# STAGE 1: PRE-ICA CLEANING
# =============================================================================

class STEWStage1:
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
                logger.log('Skipping bad-channel detection for STEW minimal preprocessing.')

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

class STEWStage2:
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
                logger.log('Skipping coarse reject before ICA for minimal STEW preprocessing.')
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

class STEWStage3:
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
        self.final_data_folder = str(final_data_folder or FINAL_DATA_FOLDER)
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


def run_session_qc(post_folder=STAGE3_OUT, qc_out_folder=QC_FOLDER):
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
    parser = argparse.ArgumentParser(description='Preprocess the STEW workload EEG dataset.')
    parser.add_argument('--dataset-folder', default=DEFAULT_DATASET_FOLDER, help='Path to the STEW Dataset folder.')
    parser.add_argument('--output-folder', default=DEFAULT_PREPROCESSED_DIR, help='Root folder for preprocessing outputs.')
    parser.add_argument('--n-jobs', type=int, default=DEFAULT_N_JOBS, help='Parallel workers.')
    args = parser.parse_args()

    dataset_folder = args.dataset_folder
    output_root = args.output_folder

    global PREPROCESSED_DIR, STAGE0_OUT, STAGE1_OUT, STAGE2_OUT, STAGE3_OUT, FINAL_DATA_FOLDER, LOGS_FOLDER, QC_FOLDER
    PREPROCESSED_DIR = output_root
    STAGE0_OUT = os.path.join(PREPROCESSED_DIR, 'EEGData')
    STAGE1_OUT = os.path.join(PREPROCESSED_DIR, 'PreICA')
    STAGE2_OUT = os.path.join(PREPROCESSED_DIR, 'ICA')
    STAGE3_OUT = os.path.join(PREPROCESSED_DIR, 'AutoReject')
    FINAL_DATA_FOLDER = os.path.join(PREPROCESSED_DIR, 'FinalData')
    
    parent_runs = os.path.dirname(PREPROCESSED_DIR)
    LOGS_FOLDER = os.path.join(parent_runs, 'logs')
    QC_FOLDER = os.path.join(parent_runs, 'qc')
    manifests_folder = os.path.join(parent_runs, 'manifests')

    for folder in [STAGE0_OUT, STAGE1_OUT, STAGE2_OUT, STAGE3_OUT, FINAL_DATA_FOLDER, LOGS_FOLDER, QC_FOLDER, manifests_folder]:
        ensure_dir(folder)

    mne.set_log_level('WARNING')

    master_log_path = os.path.join(LOGS_FOLDER, 'run.log')
    master_logger = Logger(master_log_path)

    master_logger.log('=' * 72)
    master_logger.log('STEW WORKLOAD EEG PREPROCESSING')
    master_logger.log('=' * 72)
    master_logger.log(f'Dataset folder : {dataset_folder}')
    master_logger.log(f'Output folder   : {PREPROCESSED_DIR}')
    master_logger.log(f'Sampling rate   : {SFREQ} Hz')
    master_logger.log(f'Epoch duration  : {EPOCH_DURATION_S} s')
    master_logger.log(f'Labels          : lo=0, hi=1')
    master_logger.log(f'Ratings file    : {RATINGS_FILE}')

    if not os.path.exists(dataset_folder):
        raise FileNotFoundError(f'Dataset folder not found: {dataset_folder}')

    master_logger.log('Running Stage 0: Text to RAW FIF...')
    stage0 = STEWPreprocessor(dataset_folder, STAGE0_OUT, n_jobs=args.n_jobs)
    stage0.process_all()

    master_logger.log('Running Stage 1: Pre-ICA cleaning...')
    stage1 = STEWStage1(STAGE0_OUT, STAGE1_OUT, LOGS_FOLDER, QC_FOLDER, n_jobs=args.n_jobs, max_bad_channels=MAX_BAD_CHANNELS)
    stage1.process_all()

    master_logger.log('Running Stage 2: ICA fitting...')
    stage2 = STEWStage2(STAGE1_OUT, STAGE2_OUT, LOGS_FOLDER, QC_FOLDER, n_jobs=args.n_jobs)
    stage2.process_all()

    master_logger.log('Running Stage 3: AutoReject and epoching...')
    stage3 = STEWStage3(
        STAGE1_OUT,
        STAGE2_OUT,
        STAGE3_OUT,
        LOGS_FOLDER,
        QC_FOLDER,
        n_jobs=args.n_jobs,
        min_epochs_for_ar=MIN_EPOCHS_FOR_AR,
        final_data_folder=FINAL_DATA_FOLDER,
    )
    stage3.process_all()

    master_logger.log('Running Session QC...')
    run_session_qc(STAGE3_OUT, QC_FOLDER)

    # Write stage QC summaries explicitly
    # Stage 0 Raw discovery inventory
    inventory_path = os.path.join(QC_FOLDER, 'input_inventory.csv')
    raw_files = glob(os.path.join(dataset_folder, RAW_FILE_GLOB))
    inv_records = []
    for rf in sorted(raw_files):
        rf_name = os.path.basename(rf)
        base = rf_name.replace('.txt', '')
        out_fif = os.path.join(FINAL_DATA_FOLDER, f'{base}_final_epo.fif')
        inv_records.append({
            'raw_file': rf_name,
            'output_fif_exists': os.path.exists(out_fif)
        })
    pd.DataFrame(inv_records).to_csv(inventory_path, index=False)
    master_logger.log(f'Saved raw inventory to {inventory_path}')

    # Add run_manifest.json under manifests/
    import datetime, json, sys
    timestamp = datetime.datetime.now().strftime("%Y%m%dT%H%M%S")
    manifest_path = os.path.join(manifests_folder, f'run_manifest.json')
    
    final_fif_files = glob(os.path.join(FINAL_DATA_FOLDER, "*_final_epo.fif"))
    discovered_files = len(raw_files)
    
    manifest_data = {
        "script_filename": os.path.basename(__file__),
        "absolute_script_path": os.path.abspath(__file__),
        "created_at_utc": datetime.datetime.utcnow().isoformat() + "Z",
        "command_used": " ".join(sys.argv),
        "input_folder_paths": [os.path.abspath(dataset_folder)],
        "output_paths": [os.path.abspath(PREPROCESSED_DIR)],
        "default_parameters": {
            "RANDOM_SEED": RANDOM_SEED,
            "SFREQ": SFREQ,
            "EPOCH_DURATION_S": EPOCH_DURATION_S,
            "EPOCH_OVERLAP": EPOCH_OVERLAP,
            "BP_LOW_FREQ": BP_LOW_FREQ,
            "BP_HIGH_FREQ": BP_HIGH_FREQ,
            "NOTCH_FREQS": NOTCH_FREQS,
            "ICA_METHOD": ICA_METHOD,
            "ICA_N_COMPONENTS": ICA_N_COMPONENTS,
        },
        "metrics": {
            "discovered_files_count": discovered_files,
            "successful_files_count": len(final_fif_files),
            "failed_files_count": discovered_files - len(final_fif_files)
        }
    }
    with open(manifest_path, "w", encoding="utf-8") as mh:
        json.dump(manifest_data, mh, indent=2)
    master_logger.log(f'Saved run manifest to {manifest_path}')
    
    # Save a latest shortcut in registry/latest
    latest_manifest = os.path.join(STEW_ROOT, "registry", "latest", "preprocessing_manifest.json")
    ensure_dir(os.path.dirname(latest_manifest))
    with open(latest_manifest, "w", encoding="utf-8") as mh:
        json.dump(manifest_data, mh, indent=2)

    master_logger.log('=' * 72)
    master_logger.log('--- Pipeline Complete ---')
    master_logger.log(f'Final valid epochs available in: {FINAL_DATA_FOLDER}')
    master_logger.log('=' * 72)
    master_logger.close()


if __name__ == '__main__':
    main()

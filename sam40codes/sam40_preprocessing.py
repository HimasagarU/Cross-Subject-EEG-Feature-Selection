"""
SAM40 EEG preprocessing pipeline.

This script mirrors the full staged preprocessing flow used in
stew_preprocessing.py, adapted for SAM40 .mat trial inputs.

Stage 0: .mat -> Raw FIF
Stage 1: pre-ICA cleaning (DC removal, notch/band-pass, CAR)
Stage 2: ICA fitting (+ optional ICLabel annotation)
Stage 3: apply ICA, interpolate bads, 5-second epoching, AutoReject

Inputs:
- sam40/filtered_data/*.mat

Outputs:
- Preprocessed_SAM40/EEGData/*_raw.fif
- Preprocessed_SAM40/PreICA/*_clean_raw.fif
- Preprocessed_SAM40/ICA/*_ica.fif
- Preprocessed_SAM40/AutoReject/*_AutoReject-epo.fif
- Preprocessed_SAM40/FinalData/*_final_epo.fif
"""

from __future__ import annotations

import argparse
import csv
import os
import re
import sys
import time
import traceback
from pathlib import Path

import mne
import numpy as np
import pandas as pd
import scipy.io
from joblib import Parallel, delayed

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import stew_preprocessing as stew_prep

# =============================================================================
# CONFIGURATION
# =============================================================================

SFREQ = 128

# SAM40 32-channel layout from Coordinates.locs (electrode order 1-32)
SAM40_CHANNELS = [
    "Cz",
    "Fz",
    "Fp1",
    "F7",
    "F3",
    "FC1",
    "C3",
    "FC5",
    "FT9",
    "T7",
    "CP5",
    "CP1",
    "P3",
    "P7",
    "PO9",
    "O1",
    "Pz",
    "Oz",
    "O2",
    "PO10",
    "P8",
    "P4",
    "CP2",
    "CP6",
    "T8",
    "FT10",
    "FC6",
    "C4",
    "FC2",
    "F4",
    "F8",
    "Fp2",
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

DEFAULT_INPUT_FOLDER = os.path.join(ROOT_DIR, "sam40", "filtered_data")
DEFAULT_OUTPUT_ROOT = os.path.join(ROOT_DIR, "Preprocessed_SAM40")

FOLDER_EEGDATA = "EEGData"
FOLDER_PREICA = "PreICA"
FOLDER_ICA = "ICA"
FOLDER_AUTOREJECT = "AutoReject"
FOLDER_FINAL = "FinalData"
FOLDER_LOGS = "Logs"
FOLDER_QC = "QC"


# =============================================================================
# HELPERS
# =============================================================================

def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def resolve_cli_path(path: str) -> str:
    if os.path.isabs(path):
        return path
    return os.path.normpath(os.path.join(ROOT_DIR, path))


def append_to_csv(filepath: str, row_dict: dict) -> None:
    ensure_dir(os.path.dirname(filepath) or ".")
    file_exists = os.path.isfile(filepath)
    with open(filepath, "a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=row_dict.keys())
        if not file_exists:
            writer.writeheader()
        writer.writerow(row_dict)


class Logger:
    def __init__(self, log_path: str):
        ensure_dir(os.path.dirname(log_path) or ".")
        self.f = open(log_path, "w", buffering=1, encoding="utf-8")

    def log(self, msg: str):
        t = time.strftime("%Y-%m-%d %H:%M:%S")
        line = f"[{t}] {msg}"
        print(line)
        try:
            self.f.write(line + "\n")
            self.f.flush()
        except Exception:
            pass

    def close(self):
        try:
            self.f.close()
        except Exception:
            pass


def parse_mat_filename(fname: str):
    """
    Parse SAM40 .mat filename.

    Examples:
    - Relax_sub_1_trial1.mat
    - Stroop_sub_10_trial2.mat
    - Arithmetic_sub_5_trial3.mat
    - Mirror_image_sub_7_trial1.mat
    """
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


def parse_task_subject_from_base(base_token: str):
    """SAM40-aware task/subject parser injected into stew_preprocessing module."""
    token = str(base_token).lower()
    subject_match = re.search(r"sub(\d+)", token)
    subject = int(subject_match.group(1)) if subject_match else None

    task = "sam40"
    for candidate in ["relax", "stroop", "arithmetic", "mirror"]:
        if f"_{candidate}_" in token:
            task = candidate
            break
    return task, subject


def to_volts(data: np.ndarray):
    data = np.asarray(data, dtype=float)
    scale = 1e-6 if np.nanmedian(np.abs(data)) > 1e-3 else 1.0
    return data * scale, scale


def extract_clean_data(mat_dict: dict, file_name: str) -> np.ndarray:
    if "Clean_data" in mat_dict:
        return np.asarray(mat_dict["Clean_data"], dtype=float)

    # Fallback for alternate exports: first numeric 2D array that is not metadata.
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

def configure_stew_stage_globals(output_root: str) -> dict[str, str]:
    stage0_out = os.path.join(output_root, FOLDER_EEGDATA)
    stage1_out = os.path.join(output_root, FOLDER_PREICA)
    stage2_out = os.path.join(output_root, FOLDER_ICA)
    stage3_out = os.path.join(output_root, FOLDER_AUTOREJECT)
    final_out = os.path.join(output_root, FOLDER_FINAL)
    logs_out = os.path.join(output_root, FOLDER_LOGS)
    qc_out = os.path.join(output_root, FOLDER_QC)

    # Keep stew Stage3 output targets inside SAM40 output root.
    stew_prep.PREPROCESSED_DIR = output_root
    stew_prep.STAGE0_OUT = stage0_out
    stew_prep.STAGE1_OUT = stage1_out
    stew_prep.STAGE2_OUT = stage2_out
    stew_prep.STAGE3_OUT = stage3_out
    stew_prep.FINAL_DATA_FOLDER = final_out
    stew_prep.LOGS_FOLDER = logs_out
    stew_prep.QC_FOLDER = qc_out

    # SAM40 uses task in the file name, unlike STEW. Inject parser so summary CSVs
    # from shared Stage1/2/3 use correct task labels.
    stew_prep.parse_task_subject_from_base = parse_task_subject_from_base

    return {
        "stage0": stage0_out,
        "stage1": stage1_out,
        "stage2": stage2_out,
        "stage3": stage3_out,
        "final": final_out,
        "logs": logs_out,
        "qc": qc_out,
    }


def main():
    parser = argparse.ArgumentParser(
        description="SAM40 EEG preprocessing (full STEW-style staged pipeline)."
    )
    parser.add_argument(
        "--input-folder",
        default=DEFAULT_INPUT_FOLDER,
        help="Path to sam40/filtered_data containing trial .mat files.",
    )
    parser.add_argument(
        "--output-folder",
        default=DEFAULT_OUTPUT_ROOT,
        help="Root folder for SAM40 preprocessing outputs.",
    )
    parser.add_argument(
        "--n-jobs",
        type=int,
        default=stew_prep.DEFAULT_N_JOBS,
        help="Parallel workers for each stage.",
    )
    args = parser.parse_args()

    input_folder = resolve_cli_path(args.input_folder)
    output_root = resolve_cli_path(args.output_folder)
    n_jobs = max(1, int(args.n_jobs))

    if not os.path.exists(input_folder):
        raise FileNotFoundError(f"Input folder not found: {input_folder}")

    mne.set_log_level("WARNING")
    paths = configure_stew_stage_globals(output_root)
    for path in paths.values():
        ensure_dir(path)

    print("=" * 72)
    print("SAM40 EEG PREPROCESSING (STEW-ALIGNED)")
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

    # Stage 1/2/3: reuse hardened STEW pipeline stages.
    stage1 = stew_prep.STEWStage1(
        input_folder=paths["stage0"],
        output_folder=paths["stage1"],
        logs_folder=paths["logs"],
        qc_folder=paths["qc"],
        n_jobs=n_jobs,
        max_bad_channels=stew_prep.MAX_BAD_CHANNELS,
    )
    stage1.process_all()

    stage2 = stew_prep.STEWStage2(
        stage1_folder=paths["stage1"],
        output_folder=paths["stage2"],
        logs_folder=paths["logs"],
        qc_folder=paths["qc"],
        n_jobs=n_jobs,
    )
    stage2.process_all()

    stage3 = stew_prep.STEWStage3(
        stage1_folder=paths["stage1"],
        stage2_folder=paths["stage2"],
        output_folder=paths["stage3"],
        logs_folder=paths["logs"],
        qc_folder=paths["qc"],
        n_jobs=n_jobs,
        min_epochs_for_ar=stew_prep.MIN_EPOCHS_FOR_AR,
        final_data_folder=paths["final"],
    )
    stage3.process_all()

    print("\n--- Session QC ---")
    stew_prep.run_session_qc(post_folder=paths["stage3"], qc_out_folder=paths["qc"])

    print("\n--- Pipeline Complete ---")
    print(f"Final valid epochs available in: {paths['final']}")


if __name__ == "__main__":
    main()

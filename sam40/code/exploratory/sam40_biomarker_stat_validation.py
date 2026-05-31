"""
sam40_biomarker_stat_validation.py
==================================
Stage: Biomarker Statistical Validation (SAM40 Dataset)
-------------------------------------------------------
Purpose:
  - Identify task-invariant, workload-discriminative EEG biomarkers
    from the SAM40 dataset (hi = high workload, lo = low workload)
  - LOSO cross-validation with hierarchical bootstrap and Wilcoxon
  - BH-FDR correction + robustness threshold for final selection
  - NO classifier is trained — purely statistical biomarker discovery

Inputs:
  - Features/sam40_features_enhanced.parquet
  - Features/Wasserstein/selected_features_w1.csv      (preferred)
  - Features/Redundancy/selected_features_redundancy_pruned.csv (fallback)

Outputs (Features/Biomarker/Validation/):
  - loso_summary_{method}_{timestamp}.csv
  - loso_fold_results_{method}_{timestamp}.csv
  - final_selected_features_{method}_{timestamp}.csv
  - fdr_only_features_{method}_{timestamp}.csv
  - fdr_survival_features_{method}_{timestamp}.csv
  - fdr_effect_features_{method}_{timestamp}.csv
  - manifest_{timestamp}.json

WARNING:
  Exploratory biomarker discovery only.
  Do not use outputs directly as leakage-safe ML training features.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import logging
import os
import zlib
from datetime import datetime
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.stats import norm, wilcoxon
from tqdm import tqdm

# ─────────────────────────────────────────────
# Configuration defaults (no external config file required)
# ─────────────────────────────────────────────
RANDOM_SEED           = 42
FDR_Q                 = 0.05
LOSO_RESAMPLES        = 20        # number of bootstrap resamples of subjects
MIN_SUBJECTS_FOR_LOSO = 5
MIN_EFFECT_SIZE       = 0.0       # minimum |Hedges' g| to pass
NORMALIZATION_METHOD  = "zscore"  # "zscore" | "robust" | "baseline"
# Per the pipeline specification, only hboot is used for both W1 and SWD inputs.
# Wilcoxon is available as a --methods CLI override for comparison experiments.
STATS_METHODS         = ["hboot"]
# Intentional anti-leakage design: when POOL_RELAXED=False the lo (baseline)
# pool is restricted to TRAINING subjects only. This ensures the test subject's
# baseline data never influences the statistical test, maintaining strict LOSO
# separation.
POOL_RELAXED          = False     # SAM40: lo is the resting condition; False = strict
N_BOOT_FINAL          = 200
N_BOOT_SMOKE          = 50
SMOKE_MODE            = False
ROBUSTNESS_THRESHOLD  = 0.75      # fraction of LOSO folds a feature must pass
EXCLUDE_SUBJECTS: List = []

N_BOOT = N_BOOT_SMOKE if SMOKE_MODE else N_BOOT_FINAL

# ─────────────────────────────────────────────
# Paths  (SAM40-specific)
# ─────────────────────────────────────────────

_CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_ROOT = os.path.abspath(os.path.join(_CURRENT_DIR, '..', '..'))

FEATURES_DIR   = os.path.join(DATASET_ROOT, 'runs', 'feature_extraction', 'outputs')
WASSERSTEIN_DIR = os.path.join(DATASET_ROOT, 'runs', 'wasserstein', 'outputs')
REDUNDANCY_DIR  = os.path.join(DATASET_ROOT, 'runs', 'redundancy', 'outputs')
OUTPUT_DIR      = os.path.join(DATASET_ROOT, 'runs', 'biomarker_validation', 'outputs')

INPUT_PATH      = os.path.join(FEATURES_DIR, 'sam40_features_enhanced.parquet')

CANDIDATE_PATHS = [
    os.path.join(WASSERSTEIN_DIR, 'selected_features_w1.csv'),
    os.path.join(REDUNDANCY_DIR,  'selected_features_redundancy_pruned.csv'),
]

CANDIDATE_SOURCE_PATHS = {
    'w1': os.path.join(WASSERSTEIN_DIR, 'selected_features_w1.csv'),
    'redundancy': os.path.join(REDUNDANCY_DIR, 'selected_features_redundancy_pruned.csv'),
}
COND_HI = "hi"   # high workload (attention)
COND_LO = "lo"   # low workload  (relaxed baseline)

# ─────────────────────────────────────────────
# Logging
# ─────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s: %(message)s",
)
log = logging.getLogger(__name__)


# ══════════════════════════════════════════════════════════════════════
# I/O helpers
# ══════════════════════════════════════════════════════════════════════

def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def load_data(input_path: str = INPUT_PATH,
              exclude_subjects: List = EXCLUDE_SUBJECTS) -> pd.DataFrame:
    if not os.path.exists(input_path):
        raise FileNotFoundError(f"Input not found: {input_path}")
    df = pd.read_parquet(input_path) if input_path.endswith(".parquet") else pd.read_csv(input_path)
    if exclude_subjects and "subject" in df.columns:
        df = df[~df["subject"].isin(exclude_subjects)].copy()
    # Normalise condition labels to lowercase
    if "condition" in df.columns:
        df["condition"] = df["condition"].astype(str).str.strip().str.lower()
    log.info(f"Loaded {len(df)} rows × {df.shape[1]} cols from {input_path}")
    return df


def _load_candidates_from_path(path: str, df: pd.DataFrame) -> List[str]:
    if not os.path.exists(path):
        return []
    cdf = pd.read_csv(path)
    if cdf.empty:
        return []
    col = "feature" if "feature" in cdf.columns else cdf.columns[0]
    return [f for f in cdf[col].astype(str).tolist() if f and f.strip() and f in df.columns]


def load_candidate_sets(df: pd.DataFrame, mode: str = "w1") -> List[Tuple[str, List[str], str]]:
    """
    Returns list of (candidate_tag, features, source_path).
    mode:
      - first: first available by priority (W1 -> redundancy)
            - all: all available non-empty sources
            - w1 / redundancy: one explicit source
    """
    mode = str(mode).strip().lower()

    if mode == "first":
        for path in CANDIDATE_PATHS:
            feats = _load_candidates_from_path(path, df)
            if feats:
                tag = "w1" if path == CANDIDATE_SOURCE_PATHS["w1"] else "redundancy"
                log.info(f"Loaded {len(feats)} candidates from {path}")
                return [(tag, feats, path)]
        raise FileNotFoundError(
            "No candidate feature list found. Run Wasserstein or redundancy pruning first."
        )

    if mode == "all":
        out: List[Tuple[str, List[str], str]] = []
        for tag in ["w1", "redundancy"]:
            path = CANDIDATE_SOURCE_PATHS[tag]
            feats = _load_candidates_from_path(path, df)
            if feats:
                log.info(f"Loaded {len(feats)} candidates from {path}")
                out.append((tag, feats, path))
        if not out:
            raise FileNotFoundError(
                "No candidate feature list found. Run Wasserstein or redundancy pruning first."
            )
        return out

    if mode in CANDIDATE_SOURCE_PATHS:
        path = CANDIDATE_SOURCE_PATHS[mode]
        feats = _load_candidates_from_path(path, df)
        if not feats:
            raise FileNotFoundError(f"Candidate list empty or missing for mode='{mode}': {path}")
        log.info(f"Loaded {len(feats)} candidates from {path}")
        return [(mode, feats, path)]

    raise ValueError("Invalid candidate mode. Use: first, all, w1, redundancy")


# ══════════════════════════════════════════════════════════════════════
# Statistical helpers
# ══════════════════════════════════════════════════════════════════════

def compute_hedges_g(diffs: np.ndarray) -> float:
    """Hedges' g for paired subject-level differences (small-sample corrected)."""
    diffs = np.asarray(diffs, dtype=float)
    diffs = diffs[np.isfinite(diffs)]
    n = len(diffs)
    if n < 2:
        return float(np.nanmean(diffs)) if n == 1 else 0.0
    mean_d = np.mean(diffs)
    std_d  = np.std(diffs, ddof=1)
    if std_d < 1e-12:
        return 0.0
    correction = 1.0 - (3.0 / (4.0 * (n - 1) - 1.0))
    return float((mean_d / std_d) * correction)


def stouffer_combine(pvals: List[float]) -> float:
    """Combine per-task p-values (two-sided) via Stouffer's Z method."""
    pv = np.asarray([p for p in pvals if np.isfinite(p)])
    if len(pv) == 0:
        return np.nan
    pv = np.clip(pv, 1e-12, 1.0 - 1e-12)
    zs = norm.isf(pv / 2.0)
    Z  = zs.sum() / np.sqrt(len(zs))
    return float(2.0 * norm.sf(abs(Z)))


def stable_mod_hash(text: str, mod: int) -> int:
    """Deterministic small hash helper (stable across processes/runs)."""
    return int(zlib.crc32(text.encode("utf-8")) % mod)


def benjamini_hochberg_qvalues(pvals: np.ndarray) -> np.ndarray:
    """Return BH-FDR q-values aligned to input pvals (NaN preserved)."""
    p = np.asarray(pvals, dtype=float)
    valid_idx = np.where(np.isfinite(p))[0]
    if len(valid_idx) == 0:
        return np.full_like(p, np.nan)
    pv    = p[valid_idx]
    n     = len(pv)
    order = np.argsort(pv)
    rev   = np.argsort(order)
    q     = pv[order] * n / np.arange(1, n + 1)
    q     = np.minimum.accumulate(q[::-1])[::-1]
    q     = np.clip(q, 0.0, 1.0)
    full_q = np.full_like(p, np.nan)
    full_q[valid_idx] = q[rev]
    return full_q


# ══════════════════════════════════════════════════════════════════════
# Subject-level difference builder  (SAM40: hi vs lo)
# ══════════════════════════════════════════════════════════════════════

def get_subject_diffs(df_hi_pool: pd.DataFrame,
                      df_lo_pool: pd.DataFrame,
                      feature_col: str,
                      subjects: List) -> np.ndarray:
    """
    Compute per-subject median(hi) - median(lo) for one feature.

    df_hi_pool and df_lo_pool are expected to be pre-filtered to the correct
    conditions by the caller. No internal condition re-filter is applied.
    """
    diffs = []
    for s in subjects:
        hi_vals = df_hi_pool[
            df_hi_pool["subject"] == s
        ][feature_col].dropna().values
        lo_vals = df_lo_pool[
            df_lo_pool["subject"] == s
        ][feature_col].dropna().values
        if len(hi_vals) > 0 and len(lo_vals) > 0:
            diffs.append(float(np.median(hi_vals) - np.median(lo_vals)))
    return np.array(diffs, dtype=float)


# ══════════════════════════════════════════════════════════════════════
# Statistical engines
# ══════════════════════════════════════════════════════════════════════

def wilcoxon_test(diffs: np.ndarray) -> Tuple[float, float]:
    """Wilcoxon signed-rank test on subject-level hi-lo diffs."""
    diffs = diffs[np.isfinite(diffs)]
    if len(diffs) < 3:
        return np.nan, np.nan
    try:
        _, p = wilcoxon(diffs, zero_method="wilcox",
                        alternative="two-sided", mode="exact")
    except Exception:
        try:
            _, p = wilcoxon(diffs, alternative="two-sided")
        except Exception:
            return np.nan, np.nan
    return compute_hedges_g(diffs), float(p)


def hierarchical_bootstrap(df_train: pd.DataFrame,
                            df_lo_pool: pd.DataFrame,
                            feature_col: str,
                            subjects: List,
                            n_boot: int,
                            rng: np.random.Generator,
                            fast_boot: bool = False) -> Tuple[float, float, Tuple]:
    """
    Nested hierarchical bootstrap for SAM40:
      Level 1 — resample subjects with replacement
      Level 2 — resample epochs within each resampled subject
    Returns (hedges_g, p_value, (ci_low, ci_high))
    """
    # Pre-cache per-subject epoch arrays.
    # df_train and df_lo_pool are expected to be pre-filtered to hi/lo respectively
    # by the caller — no internal condition re-filter is applied.
    subj_data = []
    for s in subjects:
        hi_v = df_train[
            df_train["subject"] == s
        ][feature_col].dropna().values
        lo_v = df_lo_pool[
            df_lo_pool["subject"] == s
        ][feature_col].dropna().values
        if len(hi_v) > 0 and len(lo_v) > 0:
            subj_data.append((hi_v, lo_v))

    n_subs = len(subj_data)
    if n_subs < max(3, MIN_SUBJECTS_FOR_LOSO):
        return np.nan, np.nan, (np.nan, np.nan)

    obs_diffs = [float(np.median(h) - np.median(l)) for h, l in subj_data]
    obs_stat  = compute_hedges_g(obs_diffs)

    boot_stats = np.zeros(n_boot, dtype=float)
    if fast_boot:
        # Vectorized bootstrap with NaN padding to preserve variable epoch lengths.
        hi_lens = np.array([len(h) for h, _ in subj_data], dtype=int)
        lo_lens = np.array([len(l) for _, l in subj_data], dtype=int)
        max_hi = int(np.max(hi_lens))
        max_lo = int(np.max(lo_lens))

        hi_pad = np.full((n_subs, max_hi), np.nan, dtype=float)
        lo_pad = np.full((n_subs, max_lo), np.nan, dtype=float)
        for i, (h, l) in enumerate(subj_data):
            hi_pad[i, :len(h)] = h
            lo_pad[i, :len(l)] = l

        row_idx = np.arange(n_subs)[:, None]
        hi_col_idx = np.arange(max_hi)[None, :]
        lo_col_idx = np.arange(max_lo)[None, :]

        for i in range(n_boot):
            idxs = rng.integers(0, n_subs, size=n_subs)

            hi_boot = hi_pad[idxs]
            lo_boot = lo_pad[idxs]
            hi_l_boot = hi_lens[idxs]
            lo_l_boot = lo_lens[idxs]

            hi_safe = np.maximum(hi_l_boot, 1)[:, None]
            lo_safe = np.maximum(lo_l_boot, 1)[:, None]
            hi_draw_idx = rng.integers(0, max_hi, size=(n_subs, max_hi)) % hi_safe
            lo_draw_idx = rng.integers(0, max_lo, size=(n_subs, max_lo)) % lo_safe

            hi_draw = hi_boot[row_idx, hi_draw_idx]
            lo_draw = lo_boot[row_idx, lo_draw_idx]

            hi_mask = hi_col_idx < hi_l_boot[:, None]
            lo_mask = lo_col_idx < lo_l_boot[:, None]

            hi_res = np.where(hi_mask, hi_draw, np.nan)
            lo_res = np.where(lo_mask, lo_draw, np.nan)
            iter_diffs = np.nanmedian(hi_res, axis=1) - np.nanmedian(lo_res, axis=1)
            boot_stats[i] = compute_hedges_g(iter_diffs)
    else:
        for i in range(n_boot):
            idxs = rng.integers(0, n_subs, size=n_subs)
            iter_diffs = []
            for idx in idxs:
                hi_v, lo_v = subj_data[idx]
                hi_res = rng.choice(hi_v, size=len(hi_v), replace=True)
                lo_res = rng.choice(lo_v, size=len(lo_v), replace=True)
                iter_diffs.append(float(np.median(hi_res) - np.median(lo_res)))
            boot_stats[i] = compute_hedges_g(iter_diffs)

    ci_low, ci_high = float(np.percentile(boot_stats, 2.5)), float(np.percentile(boot_stats, 97.5))

    # Shift bootstrap distribution to null (centred at 0) for p-value
    null_dist = boot_stats - np.mean(boot_stats)
    p = float(max(np.mean(np.abs(null_dist) >= np.abs(obs_stat)), 1.0 / n_boot))

    return obs_stat, p, (ci_low, ci_high)


def compute_pvalue(df_train: pd.DataFrame,
                   df_lo_pool: pd.DataFrame,
                   feature_col: str,
                   subjects: List,
                   method: str,
                   n_boot: int,
                   rng: np.random.Generator,
                   fast_boot: bool = False) -> Tuple[float, float, Tuple]:
    """Unified p-value wrapper. Returns (effect, p, (ci_low, ci_high))."""
    if method == "hboot":
        eff, p, ci = hierarchical_bootstrap(
            df_train, df_lo_pool, feature_col, subjects, n_boot, rng,
            fast_boot=fast_boot)
        if not np.isnan(p):
            return eff, p, ci
        # fallback to wilcoxon
        method = "wilcoxon"

    # Wilcoxon on subject medians
    diffs = get_subject_diffs(df_train, df_lo_pool, feature_col, subjects)
    if len(diffs) < 3:
        return np.nan, np.nan, (np.nan, np.nan)
    eff, p = wilcoxon_test(diffs)
    # Bootstrap CI on Hedges' g
    boot_g = []
    for _ in range(n_boot):
        samp = rng.choice(diffs, size=len(diffs), replace=True)
        boot_g.append(compute_hedges_g(samp))
    ci = (float(np.percentile(boot_g, 2.5)), float(np.percentile(boot_g, 97.5)))
    return eff, p, ci


# ══════════════════════════════════════════════════════════════════════
# Data utilities
# ══════════════════════════════════════════════════════════════════════

def normalize_split(df_train: pd.DataFrame,
                    df_test: pd.DataFrame | None,
                    cols: List[str],
                    method: str = NORMALIZATION_METHOD
                    ) -> Tuple[pd.DataFrame, pd.DataFrame | None]:
    """Fit normalisation on train only, apply to both splits."""
    if not cols:
        return df_train, df_test
    df_train = df_train.copy()
    df_test  = df_test.copy() if df_test is not None else None

    if method == "zscore":
        mu = df_train[cols].mean()
        sd = df_train[cols].std().replace(0, 1.0)
        df_train[cols] = (df_train[cols] - mu) / sd
        if df_test is not None:
            df_test[cols] = (df_test[cols] - mu) / sd

    elif method == "robust":
        med = df_train[cols].median()
        iqr = (df_train[cols].quantile(0.75)
               - df_train[cols].quantile(0.25)).replace(0, 1.0)
        df_train[cols] = (df_train[cols] - med) / iqr
        if df_test is not None:
            df_test[cols] = (df_test[cols] - med) / iqr

    elif method == "baseline":
        lo_rows = df_train[df_train["condition"] == COND_LO]
        subj_means = lo_rows.groupby("subject")[cols].mean()
        pooled_mean = subj_means.mean()
        pooled_std  = subj_means.std().replace(0, 1.0)
        df_train[cols] = (df_train[cols] - pooled_mean) / pooled_std
        if df_test is not None:
            df_test[cols] = (df_test[cols] - pooled_mean) / pooled_std

    return df_train, df_test


def filter_subjects_by_epoch_count(df: pd.DataFrame,
                                   k_floor: int = 5,
                                   k_percentile: int = 10
                                   ) -> Tuple[int, List, List]:
    """
    Retain subjects that have at least K epochs in BOTH hi and lo.
    K = max(k_floor, percentile(min_count_per_subject, k_percentile)).
    """
    counts = []
    for _, g in df.groupby("subject"):
        n_hi = int((g["condition"] == COND_HI).sum())
        n_lo = int((g["condition"] == COND_LO).sum())
        counts.append(min(n_hi, n_lo))

    if not counts:
        return k_floor, [], list(df["subject"].unique())

    K = int(max(k_floor, np.percentile(counts, k_percentile)))
    valid, dropped = [], []
    for s, g in df.groupby("subject"):
        n_hi = int((g["condition"] == COND_HI).sum())
        n_lo = int((g["condition"] == COND_LO).sum())
        if min(n_hi, n_lo) >= K:
            valid.append(s)
        else:
            dropped.append(s)
    return K, sorted(valid), sorted(dropped)


# ══════════════════════════════════════════════════════════════════════
# Core LOSO fold processor
# ══════════════════════════════════════════════════════════════════════

def process_loso_fold(resample_idx: int,
                      fold_idx: int,
                      test_subject,
                      df_train_norm: pd.DataFrame,
                      candidates: List[str],
                      tasks: List[str],
                      n_boot: int,
                      method: str,
                      n_jobs: int = 1,
                      fast_boot: bool = False) -> Tuple[Dict[str, Tuple[float, float, bool | None]], List[Dict]]:
    """
    Run statistical tests for every candidate feature on one LOSO fold.
    Lo (low-workload) epochs are pooled globally from the entire training set (condition 'lo').
    We evaluate the features by comparing the COND_HI condition for each workload stress task
    against this global COND_LO baseline pool.
    """
    fold_feature_results: Dict[str, Tuple[float, float, bool | None]] = {}
    fold_records: List[Dict] = []

    # Pool low-workload baseline globally from all training subjects (condition "lo" lives in "relax" task)
    df_lo_pool = df_train_norm[df_train_norm["condition"] == COND_LO].copy()

    # Filter tasks to only stress workload tasks (those containing COND_HI data, i.e., arithmetic, mirror, stroop)
    stress_tasks = [
        t for t in tasks
        if df_train_norm[(df_train_norm["task"] == t) & (df_train_norm["condition"] == COND_HI)].shape[0] > 0
    ]

    for feat in tqdm(candidates,
                     desc=f"Fold {fold_idx} (excl. subj {test_subject})",
                     leave=False,
                     disable=(n_jobs > 1)):
        per_task_p      = []
        per_task_effect = []
        valid_for_feat  = True

        for task in stress_tasks:
            df_task_hi = df_train_norm[(df_train_norm["task"] == task) & (df_train_norm["condition"] == COND_HI)].copy()
            train_subjects = sorted(df_task_hi["subject"].unique())

            if len(train_subjects) < 3:
                valid_for_feat = False
                break

            task_rng = np.random.default_rng(
                RANDOM_SEED + resample_idx * 10000 + fold_idx * 100
                + stable_mod_hash(str(task), 97)
            )

            eff, p, ci = compute_pvalue(
                df_train=df_task_hi,
                df_lo_pool=df_lo_pool,
                feature_col=feat,
                subjects=train_subjects,
                method=method,
                n_boot=n_boot,
                rng=task_rng,
                fast_boot=fast_boot,
            )

            if np.isnan(p):
                valid_for_feat = False
                break

            per_task_p.append(p)
            per_task_effect.append(eff)

        if (not valid_for_feat) or (len(per_task_p) == 0):
            fold_feature_results[feat] = (np.nan, np.nan, None)
            continue

        # Combine p-values across stress tasks via Stouffer's method
        p_comb      = stouffer_combine(per_task_p)
        effect_mean = float(np.nanmean(per_task_effect))
        passed      = (np.isfinite(p_comb) and p_comb < 0.05
                       and abs(effect_mean) >= MIN_EFFECT_SIZE)

        fold_feature_results[feat] = (
            float(p_comb) if np.isfinite(p_comb) else 1.0,
            effect_mean,
            bool(passed),
        )

        fold_records.append({
            "resample_idx":  resample_idx,
            "fold_idx":      fold_idx,
            "test_subject":  test_subject,
            "feature":       feat,
            "p_comb":        float(p_comb) if np.isfinite(p_comb) else np.nan,
            "effect_mean":   effect_mean,
            "passed":        bool(passed),
        })

    for feat in candidates:
        if feat not in fold_feature_results:
            fold_feature_results[feat] = (np.nan, np.nan, None)

    return fold_feature_results, fold_records


def process_loso_fold_job(resample_idx: int,
                          fold_idx: int,
                          test_subject,
                          current_subjects: List,
                          df: pd.DataFrame,
                          candidates: List[str],
                          tasks: List[str],
                          n_boot: int,
                          method: str,
                          n_jobs: int = 1,
                          fast_boot: bool = False
                          ) -> Tuple[int, Dict[str, Tuple[float, float, bool | None]], List[Dict]]:
    """Run one LOSO fold job and return fold-local feature/fold records."""
    train_subjects_dedup = sorted({s for s in current_subjects if s != test_subject})
    if len(train_subjects_dedup) == 0:
        empty = {f: (np.nan, np.nan, None) for f in candidates}
        return fold_idx, empty, []

    df_train_raw = df[df["subject"].isin(train_subjects_dedup)].copy()
    df_test_raw = df[df["subject"] == test_subject].copy()

    df_train_norm, _ = normalize_split(
        df_train_raw, df_test_raw, candidates, NORMALIZATION_METHOD
    )

    fold_feature_results, fold_records = process_loso_fold(
        resample_idx=resample_idx,
        fold_idx=fold_idx,
        test_subject=test_subject,
        df_train_norm=df_train_norm,
        candidates=candidates,
        tasks=tasks,
        n_boot=n_boot,
        method=method,
        n_jobs=n_jobs,
        fast_boot=fast_boot,
    )
    return fold_idx, fold_feature_results, fold_records


def resolve_n_jobs(n_jobs: int) -> int:
    """Resolve CLI n_jobs convention: -1 means all available CPUs."""
    n_jobs = int(n_jobs)
    if n_jobs == -1:
        return max(1, (os.cpu_count() or 1))
    if n_jobs <= 0:
        return 1
    return n_jobs


def resolve_parallel_backend(parallel_backend: str, n_jobs: int) -> str:
    """
    Choose execution backend.
    auto -> thread on Windows (more stable), process elsewhere.
    """
    backend = str(parallel_backend).strip().lower()
    if backend not in {"auto", "serial", "thread", "process"}:
        raise ValueError("Invalid parallel backend. Use: auto, serial, thread, process")
    if n_jobs <= 1:
        return "serial"
    if backend == "auto":
        return "thread" if os.name == "nt" else "process"
    return backend


_WORKER_DF: pd.DataFrame | None = None
_WORKER_CANDIDATES: List[str] = []
_WORKER_TASKS: List[str] = []
_WORKER_N_BOOT: int = N_BOOT
_WORKER_METHOD: str = "hboot"
_WORKER_N_JOBS: int = 1
_WORKER_FAST_BOOT: bool = False


def _init_loso_fold_worker(df: pd.DataFrame,
                           candidates: List[str],
                           tasks: List[str],
                           n_boot: int,
                           method: str,
                           n_jobs: int,
                           fast_boot: bool) -> None:
    """Initializer for process workers to avoid re-sending large payloads per task."""
    global _WORKER_DF
    global _WORKER_CANDIDATES
    global _WORKER_TASKS
    global _WORKER_N_BOOT
    global _WORKER_METHOD
    global _WORKER_N_JOBS
    global _WORKER_FAST_BOOT

    _WORKER_DF = df
    _WORKER_CANDIDATES = candidates
    _WORKER_TASKS = tasks
    _WORKER_N_BOOT = int(n_boot)
    _WORKER_METHOD = str(method)
    _WORKER_N_JOBS = int(max(1, n_jobs))
    _WORKER_FAST_BOOT = bool(fast_boot)


def _run_loso_fold_job_with_args(job_args):
    """Thread/serial helper: unpack arguments into process_loso_fold_job."""
    return process_loso_fold_job(*job_args)


def _run_loso_fold_job_in_worker(job_payload):
    """Process helper: uses worker-initialized globals."""
    if _WORKER_DF is None:
        raise RuntimeError("Worker state not initialized.")
    resample_idx, fold_idx, test_subject, current_subjects = job_payload
    return process_loso_fold_job(
        resample_idx=resample_idx,
        fold_idx=fold_idx,
        test_subject=test_subject,
        current_subjects=current_subjects,
        df=_WORKER_DF,
        candidates=_WORKER_CANDIDATES,
        tasks=_WORKER_TASKS,
        n_boot=_WORKER_N_BOOT,
        method=_WORKER_METHOD,
        n_jobs=_WORKER_N_JOBS,
        fast_boot=_WORKER_FAST_BOOT,
    )


# ══════════════════════════════════════════════════════════════════════
# Main biomarker discovery pipeline
# ══════════════════════════════════════════════════════════════════════

def biomarker_discovery(df_all: pd.DataFrame,
                        candidates: List[str],
                        output_dir: str = OUTPUT_DIR,
                        method: str = "hboot",
                        n_boot: int = N_BOOT,
                        loso_resamples: int = LOSO_RESAMPLES,
                        n_jobs: int = 1,
                        parallel_backend: str = "auto",
                        fast_boot: bool = False,
                        candidate_source: str = "unknown",
                        candidate_tag: str = "first") -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    LOSO biomarker discovery for SAM40 (hi vs lo):
      1. Filter subjects by epoch count
      2. Repeated LOSO resampling (bootstrap over subjects)
      3. Per-feature per-fold statistical test (hboot or Wilcoxon)
      4. Stouffer combine across tasks (single task in SAM40 → identity)
      5. Aggregate fold results → median p, survival rate, Hedges' g
      6. BH-FDR → robustness threshold → final selection
    """
    ensure_dir(output_dir)

    df = df_all.copy()
    candidates = [c for c in candidates if c in df.columns]
    if not candidates:
        raise ValueError("No candidate features found in the dataframe columns.")

    tasks = sorted(df["task"].unique()) if "task" in df.columns else ["sam40"]
    log.info(f"Tasks found: {tasks}")

    K, valid_subjects, dropped_subjects = filter_subjects_by_epoch_count(df)
    log.info(f"Epoch threshold K={K}  |  valid={len(valid_subjects)}  |  dropped={len(dropped_subjects)}")
    if dropped_subjects:
        log.warning(f"Dropped subjects (insufficient epochs): {dropped_subjects}")

    if len(valid_subjects) < MIN_SUBJECTS_FOR_LOSO:
        raise ValueError(
            f"Only {len(valid_subjects)} subjects pass epoch filter "
            f"(need ≥ {MIN_SUBJECTS_FOR_LOSO})."
        )

    # Accumulation structures
    feature_fold_pass   = {f: [] for f in candidates}
    feature_fold_pvals  = {f: [] for f in candidates}
    feature_fold_effect = {f: [] for f in candidates}
    fold_records: List[Dict] = []

    n_resamples = max(1, loso_resamples)
    effective_n_jobs = min(resolve_n_jobs(n_jobs), len(valid_subjects))
    resolved_backend = resolve_parallel_backend(parallel_backend, effective_n_jobs)
    log.info(
        f"Method={method}  |  n_boot={n_boot}  |  loso_resamples={n_resamples}  |  "
        f"n_jobs={effective_n_jobs} ({resolved_backend})  |  fast_boot={fast_boot}"
    )

    process_pool: cf.ProcessPoolExecutor | None = None
    try:
        for r_idx in range(n_resamples):
            resample_rng = np.random.default_rng(RANDOM_SEED + r_idx)
            if loso_resamples > 1:
                current_subjects = list(
                    resample_rng.choice(valid_subjects,
                                        size=len(valid_subjects),
                                        replace=True)
                )
            else:
                current_subjects = list(valid_subjects)

            log.info(f"Resample {r_idx + 1}/{n_resamples}  subjects: {len(current_subjects)}")

            fold_jobs = [(i, test_subj) for i, test_subj in enumerate(current_subjects)]
            fold_outputs: List[Tuple[int, Dict[str, Tuple[float, float, bool | None]], List[Dict]]] = []

            ran = False
            if resolved_backend == "process" and effective_n_jobs > 1:
                payloads = [(r_idx, i, test_subj, current_subjects) for i, test_subj in fold_jobs]
                try:
                    if process_pool is None:
                        process_pool = cf.ProcessPoolExecutor(
                            max_workers=effective_n_jobs,
                            initializer=_init_loso_fold_worker,
                            initargs=(
                                df,
                                candidates,
                                tasks,
                                n_boot,
                                method,
                                effective_n_jobs,
                                fast_boot,
                            ),
                        )
                    fold_outputs = list(process_pool.map(_run_loso_fold_job_in_worker, payloads, chunksize=1))
                    ran = True
                except Exception as exc:
                    log.warning(
                        "Process backend failed (%s). Falling back to thread backend.",
                        exc,
                    )
                    if process_pool is not None:
                        process_pool.shutdown(wait=False, cancel_futures=True)
                        process_pool = None
                    resolved_backend = "thread" if effective_n_jobs > 1 else "serial"

            if not ran:
                job_args = [
                    (
                        r_idx,
                        i,
                        test_subj,
                        current_subjects,
                        df,
                        candidates,
                        tasks,
                        n_boot,
                        method,
                        effective_n_jobs,
                        fast_boot,
                    )
                    for i, test_subj in fold_jobs
                ]
                if resolved_backend == "thread" and effective_n_jobs > 1:
                    with cf.ThreadPoolExecutor(max_workers=effective_n_jobs) as ex:
                        fold_outputs = list(ex.map(_run_loso_fold_job_with_args, job_args))
                else:
                    fold_outputs = [_run_loso_fold_job_with_args(args) for args in job_args]

            # Deterministic merge order irrespective of worker scheduling.
            for fold_idx, fold_feature_results, fold_records_local in sorted(fold_outputs, key=lambda x: x[0]):
                for feat in candidates:
                    p_val, eff_val, passed = fold_feature_results[feat]
                    feature_fold_pvals[feat].append(p_val)
                    feature_fold_effect[feat].append(eff_val)
                    if passed is not None:
                        feature_fold_pass[feat].append(bool(passed))

                if fold_records_local:
                    fold_records.extend(sorted(
                        fold_records_local,
                        key=lambda r: (r["resample_idx"], r["fold_idx"], r["feature"])
                    ))
    finally:
        if process_pool is not None:
            process_pool.shutdown(wait=True, cancel_futures=False)

    # ── Aggregation ────────────────────────────────────────────────
    records = []
    for feat in candidates:
        pvals_f  = [p for p in feature_fold_pvals[feat] if np.isfinite(p)]
        median_p = float(np.median(pvals_f)) if pvals_f else 1.0
        surv     = float(np.mean(feature_fold_pass[feat])) \
                   if feature_fold_pass[feat] else 0.0
        mean_g   = float(np.nanmean(feature_fold_effect[feat])) \
                   if feature_fold_effect[feat] else 0.0
        records.append({
            "feature":         feat,
            "median_p_value":  median_p,
            "survival_rate":   surv,
            "hedges_g":        mean_g,
            "n_folds_tested":  len(feature_fold_pvals[feat]),
        })

    results_df = pd.DataFrame(records).sort_values(
        "median_p_value").reset_index(drop=True)

    if results_df.empty:
        return results_df, pd.DataFrame(fold_records)

    results_df["q_value"]          = benjamini_hochberg_qvalues(
        results_df["median_p_value"].values)
    results_df["fdr_significant"]   = results_df["q_value"] <= FDR_Q
    results_df["effect_size_pass"]  = results_df["hedges_g"].abs() >= MIN_EFFECT_SIZE
    results_df["final_selected"]    = (
        results_df["fdr_significant"]
        & (results_df["survival_rate"] >= ROBUSTNESS_THRESHOLD)
        & results_df["effect_size_pass"]
    )

    # ── Save outputs ───────────────────────────────────────────────
    ts = datetime.now().strftime("%Y%m%dT%H%M%S")

    paths = {
        "summary":      os.path.join(output_dir, f"loso_summary_{candidate_tag}_{method}_{ts}.csv"),
        "fold_results": os.path.join(output_dir, f"loso_fold_results_{candidate_tag}_{method}_{ts}.csv"),
        "final":        os.path.join(output_dir, f"final_selected_features_{candidate_tag}_{method}_{ts}.csv"),
        "fdr_only":     os.path.join(output_dir, f"fdr_only_features_{candidate_tag}_{method}_{ts}.csv"),
        "fdr_survival": os.path.join(output_dir, f"fdr_survival_features_{candidate_tag}_{method}_{ts}.csv"),
        "fdr_effect":   os.path.join(output_dir, f"fdr_effect_features_{candidate_tag}_{method}_{ts}.csv"),
        "manifest":     os.path.join(output_dir, f"manifest_{candidate_tag}_{method}_{ts}.json"),
    }

    results_df.to_csv(paths["summary"], index=False)
    pd.DataFrame(fold_records).to_csv(paths["fold_results"], index=False)

    def save_feat_list(feat_list: List[str], path: str) -> None:
        pd.DataFrame({"feature": feat_list}).to_csv(path, index=False)

    final_feats    = results_df[results_df["final_selected"]]["feature"].tolist()
    fdr_only_f     = results_df[results_df["fdr_significant"]]["feature"].tolist()
    fdr_surv_f     = results_df[
        results_df["fdr_significant"]
        & (results_df["survival_rate"] >= ROBUSTNESS_THRESHOLD)
    ]["feature"].tolist()
    fdr_effect_f   = results_df[
        results_df["fdr_significant"] & results_df["effect_size_pass"]
    ]["feature"].tolist()

    save_feat_list(final_feats,  paths["final"])
    save_feat_list(fdr_only_f,   paths["fdr_only"])
    save_feat_list(fdr_surv_f,   paths["fdr_survival"])
    save_feat_list(fdr_effect_f, paths["fdr_effect"])

    manifest = {
        "created_at_utc":    datetime.utcnow().isoformat(),
        "warning":           "EXPLORATORY ONLY. Not for leakage-safe CV training.",
        "dataset":           "SAM40",
        "candidate_tag":     candidate_tag,
        "candidate_source":  candidate_source,
        "conditions":        {"hi": COND_HI, "lo": COND_LO},
        "stats_method":      method,
        "n_bootstrap":       n_boot,
        "loso_resamples":    n_resamples,
        "n_jobs":            int(max(1, n_jobs)),
        "fast_boot":         bool(fast_boot),
        "normalization":     NORMALIZATION_METHOD,
        "fdr_q":             FDR_Q,
        "robustness_threshold": ROBUSTNESS_THRESHOLD,
        "min_effect_size":   MIN_EFFECT_SIZE,
        "n_candidates":      len(candidates),
        "n_valid_subjects":  len(valid_subjects),
        "epoch_threshold_K": int(K),
        "n_final_selected":  len(final_feats),
        "n_fdr_only":        len(fdr_only_f),
        "n_fdr_survival":    len(fdr_surv_f),
        "n_fdr_effect":      len(fdr_effect_f),
        "output_files":      {k: os.path.basename(v) for k, v in paths.items()},
    }
    with open(paths["manifest"], "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)

    # Copy manifest to manifests/
    manifests_folder = os.path.join(os.path.dirname(output_dir), "manifests")
    ensure_dir(manifests_folder)
    with open(os.path.join(manifests_folder, f"manifest_{ts}.json"), "w", encoding="utf-8") as mfh:
        json.dump(manifest, mfh, indent=2)
    
    # Save a latest shortcut in registry/latest
    latest_manifest = os.path.join(DATASET_ROOT, "registry", "latest", "biomarker_validation_manifest.json")
    ensure_dir(os.path.dirname(latest_manifest))
    with open(latest_manifest, "w", encoding="utf-8") as mfh:
        json.dump(manifest, mfh, indent=2)

    # Save latest validated selected feature pointer in registry/latest
    latest_feature_path = os.path.join(DATASET_ROOT, "registry", "latest", f"final_selected_features_{candidate_tag}.txt")
    with open(latest_feature_path, "w", encoding="utf-8") as rf:
        rf.write(os.path.abspath(paths["final"]))


    log.info("=" * 60)
    log.info(f"[{method}] Final selected : {len(final_feats)}")
    log.info(f"[{method}] FDR only       : {len(fdr_only_f)}")
    log.info(f"[{method}] FDR + survival : {len(fdr_surv_f)}")
    log.info("Saved outputs:")
    for label, path in paths.items():
        log.info(f"  {label:14s}: {path}")
    log.info("=" * 60)

    if not results_df.empty:
        top10 = results_df.head(10)[
            ["feature", "median_p_value", "q_value",
             "survival_rate", "hedges_g", "final_selected"]
        ]
        log.info(f"\nTop-10 features [{method}]:\n{top10.to_string(index=False)}")

    return results_df, pd.DataFrame(fold_records)


# ══════════════════════════════════════════════════════════════════════
# CLI
# ══════════════════════════════════════════════════════════════════════

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="SAM40 biomarker statistical validation (LOSO hboot + Wilcoxon)"
    )
    p.add_argument("--input",         default=INPUT_PATH,
                   help="Path to sam40_features_enhanced.parquet")
    p.add_argument("--output-dir",    default=OUTPUT_DIR,
                   help="Output directory for validation artifacts")
    p.add_argument("--methods",       default=",".join(STATS_METHODS),
                   help="Comma-separated methods: hboot,wilcoxon")
    p.add_argument("--n-boot",        type=int, default=N_BOOT,
                   help="Bootstrap resamples per fold")
    p.add_argument("--loso-resamples",type=int, default=LOSO_RESAMPLES,
                   help="Number of subject bootstrap resamples (0 = standard LOSO)")
    p.add_argument("--candidate-mode", default="redundancy",
                   help="Candidate source mode: w1 | redundancy | first | all (default: redundancy)")
    p.add_argument("--n-jobs", type=int, default=1,
                   help="Parallel workers for fold processing (1=serial, -1=all CPUs)")
    p.add_argument("--parallel-backend", default="auto",
                   choices=["auto", "serial", "thread", "process"],
                   help="Parallel backend: auto|serial|thread|process (default: auto)")
    p.add_argument("--fast-boot", action="store_true", default=True,
                   help="Use vectorized numpy bootstrap (faster; default on)")
    p.add_argument("--smoke",         action="store_true",
                   help=f"Smoke-test mode: n_boot={N_BOOT_SMOKE}, resamples=2")
    return p


def main() -> None:
    parser = build_parser()
    args   = parser.parse_args()

    log_dir = os.path.join(os.path.dirname(args.output_dir), "logs")
    ensure_dir(log_dir)
    fh = logging.FileHandler(os.path.join(log_dir, "biomarker_validation.log"), encoding="utf-8")
    fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s: %(message)s"))
    logging.getLogger().addHandler(fh)

    n_boot        = N_BOOT_SMOKE if args.smoke else args.n_boot
    loso_resamples = 2 if args.smoke else args.loso_resamples
    methods       = [m.strip() for m in args.methods.split(",") if m.strip()]

    log.info("=" * 60)
    log.info("SAM40 BIOMARKER STATISTICAL VALIDATION")
    log.info("WARNING: OUTPUTS ARE EXPLORATORY — NOT FOR ML TRAINING")
    log.info("=" * 60)

    df = load_data(args.input)
    candidate_sets = load_candidate_sets(df, mode=args.candidate_mode)

    for cand_tag, candidates, cand_source in candidate_sets:
        run_output_dir = os.path.join(args.output_dir, cand_tag)
        ensure_dir(run_output_dir)
        log.info(
            f"\n{'='*60}\nCandidate set: {cand_tag}\n"
            f"Source: {cand_source}\nCandidates loaded: {len(candidates)}\n"
            f"Output dir: {run_output_dir}\n{'='*60}"
        )

        for method in methods:
            log.info(f"\n{'─'*60}\nRunning method: {method} [{cand_tag}]\n{'─'*60}")
            results_df, fold_df = biomarker_discovery(
                df_all          = df,
                candidates      = candidates,
                output_dir      = run_output_dir,
                method          = method,
                n_boot          = n_boot,
                loso_resamples  = loso_resamples,
                n_jobs          = int(args.n_jobs),
                parallel_backend= str(args.parallel_backend),
                fast_boot       = bool(args.fast_boot),
                candidate_source= cand_source,
                candidate_tag   = cand_tag,
            )
            if results_df.empty:
                log.warning(f"No results produced for method={method} candidate={cand_tag}")
            else:
                n_final = results_df["final_selected"].sum()
                log.info(f"[{method}|{cand_tag}] complete — {n_final} final biomarkers selected.")

    log.info("\nAll methods complete.")


if __name__ == "__main__":
    main()
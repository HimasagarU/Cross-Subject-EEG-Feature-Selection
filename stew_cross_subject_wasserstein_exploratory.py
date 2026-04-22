"""
Cross-subject Wasserstein exploratory analysis for STEW.
FIXED VERSION — all critical issues from review addressed.

Fixes applied:
  [F1] delta_shift now averages hi-hi AND lo-lo pair drifts (not just hi-hi)
  [F2] delta_sep is now paired within-subject (mean per-subject hi vs lo W1),
       not global pooled hi vs lo — eliminates subject-effect confound
  [F3] Features are z-score normalized before W1/SWD so distances are scale-invariant
  [F4] Selection rule adds absolute delta_sep floor (median, not just q25 relative)
  [F5] SWD feature scores are computed per-feature (1D SWD = W1 on normalized data),
       not region-inherited — each feature gets its own score
  [F6] lo-lo pairs are sampled from the same eligible subject pool as hi-hi pairs
  [F7] Seed per region replaced with unique deterministic seeds via hashing

Inputs:
  - Features/stew_features_enhanced.parquet
    - Optional reference list: Features/Redundancy/selected_features_redundancy_pruned.csv

Outputs (Features/Wasserstein):
  - compatibility_report.json
  - w1_full_metrics.csv
  - selected_features_w1.csv
    - preselected_features_w1_for_redundancy.csv
    - swd_feature_metrics.csv       (only if --with-swd is enabled)
    - swd_region_metrics.csv        (only if --with-swd is enabled)
    - selected_features_swd.csv     (only if --with-swd is enabled)
  - manifest_wasserstein.json

Warning:
  - Exploratory analysis only.
  - Do not use global outputs directly as leakage-safe training artifacts.
"""

from __future__ import annotations

import argparse
from collections import Counter
import datetime
import json
import os
import zlib
from itertools import combinations
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance

try:
    import ot
    HAS_POT = True
except Exception:
    HAS_POT = False


DEFAULT_INPUT = os.path.join("Features", "stew_features_enhanced.parquet")
DEFAULT_PRUNED_LIST = os.path.join("Features", "Redundancy", "selected_features_redundancy_pruned.csv")
DEFAULT_OUTPUT_DIR = os.path.join("Features", "Wasserstein")
DEFAULT_W1_PRESELECT_TOPK = 0

EPSILON = 1e-9
RANDOM_SEED = 42
W1_MAX_SELECTED = 20
W1_MIN_SUBJECTS_SEP = 10
W1_MIN_PAIR_FRACTION = 0.60

METADATA_COLS = [
    "unique_id", "file", "task", "subject", "condition",
    "epoch_idx", "target", "label", "channel",
    "rating", "rating_rest", "rating_test",
]

REGION_GROUPS = {
    "frontal":       ["AF3", "AF4", "F7", "F8", "F3", "F4"],
    "frontocentral": ["FC5", "FC6"],
    "temporal":      ["T7", "T8"],
    "parietal":      ["P7", "P8"],
    "occipital":     ["O1", "O2"],
}

REGION_ORDER = ["frontal", "frontocentral", "temporal", "parietal", "occipital"]


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------

def now_iso() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def stable_seed(text: str) -> int:
    return int(zlib.crc32(str(text).encode("utf-8")))


def load_table(path: str) -> pd.DataFrame:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Input file not found: {path}")
    if path.lower().endswith(".parquet"):
        return pd.read_parquet(path)
    return pd.read_csv(path)


def load_pruned_feature_list(path: str, required: bool = True) -> List[str]:
    if not os.path.exists(path):
        if required:
            raise FileNotFoundError(f"Pruned feature list not found: {path}")
        return []
    df = pd.read_csv(path)
    if df.empty:
        return []
    col = df["feature"] if "feature" in df.columns else df.iloc[:, 0]
    return [f for f in col.astype(str).tolist() if f and f.strip()]


def prepare_wide_features(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Returns:
      feature_df : numeric wide feature matrix (rows=samples, cols=features)
      meta_df    : metadata aligned to feature_df rows
    """
    if "channel" in df.columns:
        index_cols = [c for c in METADATA_COLS if c in df.columns and c != "channel"]
        if "unique_id" not in df.columns:
            if "file" not in df.columns or "epoch_idx" not in df.columns:
                raise ValueError("Cannot pivot narrow table: missing unique_id and file/epoch_idx.")
            df = df.copy()
            df["unique_id"] = df["file"].astype(str) + "_" + df["epoch_idx"].astype(str)
            index_cols = ["unique_id"] + [c for c in index_cols if c != "unique_id"]

        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        value_cols = [c for c in numeric_cols if c not in METADATA_COLS]
        if not value_cols:
            raise ValueError("No numeric feature columns found for pivot.")

        pv = df.set_index(index_cols + ["channel"])[value_cols].unstack(level="channel")
        pv.columns = [f"{ch}_{feat}" for feat, ch in pv.columns]
        pv = pv.reset_index()

        meta_df = pv[[c for c in METADATA_COLS if c in pv.columns]].copy()
        feature_df = pv.select_dtypes(include=[np.number]).copy()
        feature_df = feature_df.drop(
            columns=[c for c in METADATA_COLS if c in feature_df.columns], errors="ignore"
        )
        return feature_df, meta_df

    meta_df = df[[c for c in METADATA_COLS if c in df.columns]].copy()
    feature_df = df.select_dtypes(include=[np.number]).copy()
    feature_df = feature_df.drop(
        columns=[c for c in METADATA_COLS if c in feature_df.columns], errors="ignore"
    )
    return feature_df, meta_df


# [F3] Z-score normalize the entire feature matrix so W1/SWD distances
# are scale-invariant across features with different units (e.g., power vs entropy).
def zscore_normalize(feature_df: pd.DataFrame) -> pd.DataFrame:
    """
    Standardize each feature column to zero mean and unit variance.
    Columns with zero std are dropped (they are constant after median imputation).
    """
    mu = feature_df.mean()
    sigma = feature_df.std()
    nonzero = sigma[sigma > EPSILON].index.tolist()
    if len(nonzero) < feature_df.shape[1]:
        n_dropped = feature_df.shape[1] - len(nonzero)
        print(f"  [zscore] Dropping {n_dropped} zero-variance columns after normalization.")
    normalized = (feature_df[nonzero] - mu[nonzero]) / sigma[nonzero]
    return normalized


# ---------------------------------------------------------------------------
# Region inference
# ---------------------------------------------------------------------------

def infer_feature_region(feature_name: str) -> str:
    name_u = str(feature_name).upper()
    if "FRONTOCENTRAL" in name_u:
        return "frontocentral"
    if "FRONTAL" in name_u:
        return "frontal"
    if "TEMPORAL" in name_u:
        return "temporal"
    if "PARIETAL" in name_u:
        return "parietal"
    if "OCCIPITAL" in name_u:
        return "occipital"
    for region in REGION_ORDER:
        for ch in sorted(REGION_GROUPS[region], key=len, reverse=True):
            token = ch.upper()
            if name_u.startswith(token + "_") or name_u == token:
                return region
    if "ASYMMETRY" in name_u:
        return "frontal"
    return "unmapped"


def assign_regions(feature_cols: List[str]) -> Dict[str, str]:
    return {f: infer_feature_region(f) for f in feature_cols}


# ---------------------------------------------------------------------------
# Compatibility report
# ---------------------------------------------------------------------------

def build_compatibility_report(
    df_all: pd.DataFrame,
    feature_df: pd.DataFrame,
    meta_df: pd.DataFrame,
    feature_cols: List[str],
    pruned_features: List[str],
    region_map: Dict[str, str],
    args: argparse.Namespace,
    output_path: str,
) -> Dict[str, object]:
    available_pruned = [f for f in pruned_features if f in feature_cols]
    missing_pruned = [f for f in pruned_features if f not in feature_cols]
    feature_source = str(getattr(args, "feature_source", "all")).strip().lower()

    condition_values: List[str] = []
    if "condition" in meta_df.columns:
        condition_values = sorted(
            meta_df["condition"].dropna().astype(str).str.lower().unique().tolist()
        )

    hi_count, lo_count = 0, 0
    if "condition" in meta_df.columns:
        cond = meta_df["condition"].astype(str).str.lower()
        hi_count = int((cond == "hi").sum())
        lo_count = int((cond == "lo").sum())

    subject_count = int(meta_df["subject"].nunique()) if "subject" in meta_df.columns else 0

    region_counts: Dict[str, int] = {}
    for f in available_pruned:
        r = region_map.get(f, "unmapped")
        region_counts[r] = region_counts.get(r, 0) + 1

    report = {
        "created_at_utc": now_iso(),
        "warning": "EXPLORATORY ONLY. Not for leakage-safe CV training.",
        "input": args.input,
        "pruned_list": args.pruned_list,
        "output_dir": args.output_dir,
        "shape_raw": [int(df_all.shape[0]), int(df_all.shape[1])],
        "shape_wide_features": [int(feature_df.shape[0]), int(feature_df.shape[1])],
        "subject_count": subject_count,
        "condition_values": condition_values,
        "hi_rows": hi_count,
        "lo_rows": lo_count,
        "pruned_feature_count": int(len(pruned_features)),
        "available_pruned_count": int(len(available_pruned)),
        "missing_pruned_count": int(len(missing_pruned)),
        "missing_pruned_examples_first_50": missing_pruned[:50],
        "feature_source": feature_source,
        "region_counts_available_pruned": region_counts,
        "has_required_hi_lo": ("hi" in condition_values and "lo" in condition_values),
        "has_subject_column": ("subject" in meta_df.columns),
        "has_condition_column": ("condition" in meta_df.columns),
        "compatible_for_analysis": bool(
            ("subject" in meta_df.columns)
            and ("condition" in meta_df.columns)
            and ("hi" in condition_values)
            and ("lo" in condition_values)
            and (
                (len(available_pruned) > 0)
                if feature_source == "pruned"
                else (len(feature_cols) > 0)
            )
        ),
        "args": {
            "fold": args.fold,
            "max_pairs": args.max_pairs,
            "n_projections": args.n_projections,
            "min_epochs": args.min_epochs,
            "check_only": bool(args.check_only),
        },
    }
    with open(output_path, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
    return report


# ---------------------------------------------------------------------------
# Subject pair sampling
# [F6] Separate samplers for hi-hi and lo-lo pairs from their respective
#      eligible subject pools.
# ---------------------------------------------------------------------------

def sample_subject_pairs(
    subjects: List[object],
    max_pairs: Optional[int],
    seed: int,
) -> List[Tuple[object, object]]:
    all_pairs = list(combinations(subjects, 2))
    if not all_pairs:
        return all_pairs
    if max_pairs is None or max_pairs <= 0 or max_pairs >= len(all_pairs):
        return all_pairs
    rng = np.random.default_rng(seed)
    chosen_idx = np.sort(rng.choice(len(all_pairs), size=max_pairs, replace=False))
    return [all_pairs[i] for i in chosen_idx]


# ---------------------------------------------------------------------------
# SWD (multivariate sliced Wasserstein)
# ---------------------------------------------------------------------------

def random_projection_swd(
    x_arr: np.ndarray,
    y_arr: np.ndarray,
    n_projections: int,
    rng: np.random.Generator,
) -> float:
    if x_arr.ndim != 2 or y_arr.ndim != 2:
        raise ValueError("SWD expects 2D arrays.")
    if x_arr.shape[1] != y_arr.shape[1]:
        raise ValueError("SWD arrays must share feature dimension.")
    if x_arr.shape[0] < 1 or y_arr.shape[0] < 1:
        return np.nan

    if HAS_POT:
        seed_val = int(rng.integers(0, 2**31 - 1))
        return float(ot.sliced_wasserstein_distance(x_arr, y_arr, n_projections=n_projections, seed=seed_val))

    dim = x_arr.shape[1]
    dists = []
    for _ in range(n_projections):
        direction = rng.normal(size=dim)
        norm = np.linalg.norm(direction)
        if norm <= EPSILON:
            continue
        direction /= norm
        dists.append(wasserstein_distance(x_arr @ direction, y_arr @ direction))
    return float(np.mean(dists)) if dists else np.nan


# ---------------------------------------------------------------------------
# Core metric computation
# ---------------------------------------------------------------------------

def _pair_drift(
    vals_by_subject: Dict[object, np.ndarray],
    pairs: List[Tuple[object, object]],
    min_epochs: int,
) -> Tuple[float, int]:
    """
    Compute mean W1 distance over subject pairs for a single 1-D feature array.
    Returns (mean_drift, n_valid_pairs).
    """
    dists, valid = [], 0
    for s1, s2 in pairs:
        a = vals_by_subject.get(s1, np.array([]))
        b = vals_by_subject.get(s2, np.array([]))
        if len(a) >= min_epochs and len(b) >= min_epochs:
            dists.append(wasserstein_distance(a, b))
            valid += 1
    return (float(np.mean(dists)) if dists else np.nan), valid


def compute_w1_feature_metrics(
    feature_df: pd.DataFrame,
    meta_df: pd.DataFrame,
    features: List[str],
    hi_pairs: List[Tuple[object, object]],
    lo_pairs: List[Tuple[object, object]],   # [F1] lo-lo pairs added
    min_epochs: int,
) -> pd.DataFrame:
    """
    Per-feature W1 metrics.

    delta_shift : mean of (hi-hi pair drift + lo-lo pair drift) / 2
                  [F1] was only hi-hi before — now symmetric across conditions.
    delta_sep   : mean per-subject W1(hi_epochs, lo_epochs) averaged over subjects
                  [F2] was global pooled hi vs lo — now paired within-subject.
    J           : delta_shift / (delta_sep + eps) — want J < 1
    """
    cond = meta_df["condition"].astype(str).str.lower()
    subj = meta_df["subject"]

    hi_mask = cond == "hi"
    lo_mask = cond == "lo"

    rows = []
    total_hi_pairs = len(hi_pairs)
    total_lo_pairs = len(lo_pairs)

    for feat in features:
        feat_vals = feature_df[feat]

        # ---- Build per-subject arrays for hi and lo ----
        hi_feat = feat_vals.loc[hi_mask].reset_index(drop=True)
        hi_subj = subj.loc[hi_mask].reset_index(drop=True)
        lo_feat = feat_vals.loc[lo_mask].reset_index(drop=True)
        lo_subj = subj.loc[lo_mask].reset_index(drop=True)

        hi_by_subj: Dict[object, np.ndarray] = {}
        for s, grp in pd.DataFrame({"f": hi_feat, "s": hi_subj}).groupby("s"):
            v = grp["f"].dropna().values
            hi_by_subj[s] = v

        lo_by_subj: Dict[object, np.ndarray] = {}
        for s, grp in pd.DataFrame({"f": lo_feat, "s": lo_subj}).groupby("s"):
            v = grp["f"].dropna().values
            lo_by_subj[s] = v

        # ---- [F1] delta_shift = mean of hi-hi drift AND lo-lo drift ----
        hi_drift, hi_valid = _pair_drift(hi_by_subj, hi_pairs, min_epochs)
        lo_drift, lo_valid = _pair_drift(lo_by_subj, lo_pairs, min_epochs)

        if np.isnan(hi_drift) and np.isnan(lo_drift):
            delta_shift = np.nan
        elif np.isnan(hi_drift):
            delta_shift = lo_drift
        elif np.isnan(lo_drift):
            delta_shift = hi_drift
        else:
            delta_shift = float(np.mean([hi_drift, lo_drift]))

        # ---- [F2] delta_sep = mean per-subject W1(hi, lo) ----
        # Subjects that have both hi and lo epochs contribute a within-subject distance.
        shared_subjects = set(hi_by_subj.keys()) & set(lo_by_subj.keys())
        sep_dists = []
        for s in shared_subjects:
            a = hi_by_subj[s]
            b = lo_by_subj[s]
            if len(a) >= min_epochs and len(b) >= min_epochs:
                sep_dists.append(wasserstein_distance(a, b))
        delta_sep = float(np.mean(sep_dists)) if sep_dists else np.nan

        # ---- J score ----
        if np.isnan(delta_shift) or np.isnan(delta_sep):
            j_val = np.nan
        else:
            j_val = float(delta_shift / (delta_sep + EPSILON))

        rows.append({
            "feature":       feat,
            "delta_shift":   delta_shift,
            "hi_drift":      hi_drift,
            "lo_drift":      lo_drift,
            "delta_sep":     delta_sep,
            "n_subjects_sep": int(len(sep_dists)),
            "J":             j_val,
            "hi_valid_pairs": int(hi_valid),
            "lo_valid_pairs": int(lo_valid),
            "total_hi_pairs": int(total_hi_pairs),
            "total_lo_pairs": int(total_lo_pairs),
            "method":        "W1_feature",
            "warning":       "EXPLORATORY ONLY",
        })

    out = pd.DataFrame(rows)
    out = out.sort_values(["J", "delta_sep"], ascending=[True, False], na_position="last").reset_index(drop=True)
    return out


# ---------------------------------------------------------------------------
# SWD region-level (multivariate block)
# [F7] Deterministic region seeds via hash, not magic offsets.
# ---------------------------------------------------------------------------

def _region_seed(base_seed: int, region: str) -> int:
    """Deterministic seed per region derived from base seed + stable region hash."""
    return (base_seed + stable_seed(region)) % (2**31)


def compute_swd_block_metrics(
    block_df: pd.DataFrame,
    meta_df: pd.DataFrame,
    hi_pairs: List[Tuple[object, object]],
    lo_pairs: List[Tuple[object, object]],   # [F1]
    n_projections: int,
    min_epochs: int,
    seed: int,
) -> Tuple[float, float, int, int]:
    """
    Returns: (delta_shift, delta_sep, hi_valid_pairs, lo_valid_pairs)

    delta_shift : mean SWD over hi-hi pairs AND lo-lo pairs  [F1]
    delta_sep   : mean per-subject SWD(hi_block, lo_block)   [F2]
    """
    cond = meta_df["condition"].astype(str).str.lower()
    subj = meta_df["subject"]

    hi_mask = cond == "hi"
    lo_mask = cond == "lo"

    # Global imputation before split to avoid condition-specific bias
    block_df = block_df.fillna(block_df.median(numeric_only=True))

    hi_block = block_df.loc[hi_mask].reset_index(drop=True)
    lo_block = block_df.loc[lo_mask].reset_index(drop=True)
    hi_subj  = subj.loc[hi_mask].reset_index(drop=True)
    lo_subj  = subj.loc[lo_mask].reset_index(drop=True)

    hi_by_subj: Dict[object, np.ndarray] = {}
    for s_key in hi_subj.unique():
        idx = hi_subj == s_key
        hi_by_subj[s_key] = hi_block.loc[idx].values

    lo_by_subj: Dict[object, np.ndarray] = {}
    for s_key in lo_subj.unique():
        idx = lo_subj == s_key
        lo_by_subj[s_key] = lo_block.loc[idx].values

    rng = np.random.default_rng(seed)

    # [F1] hi-hi drift
    hi_pair_dists, hi_valid = [], 0
    for s1, s2 in hi_pairs:
        ax, ay = hi_by_subj.get(s1), hi_by_subj.get(s2)
        if ax is None or ay is None:
            continue
        if ax.shape[0] < min_epochs or ay.shape[0] < min_epochs:
            continue
        d = random_projection_swd(ax, ay, n_projections, rng)
        if not np.isnan(d):
            hi_pair_dists.append(d)
            hi_valid += 1

    # [F1] lo-lo drift
    lo_pair_dists, lo_valid = [], 0
    for s1, s2 in lo_pairs:
        ax, ay = lo_by_subj.get(s1), lo_by_subj.get(s2)
        if ax is None or ay is None:
            continue
        if ax.shape[0] < min_epochs or ay.shape[0] < min_epochs:
            continue
        d = random_projection_swd(ax, ay, n_projections, rng)
        if not np.isnan(d):
            lo_pair_dists.append(d)
            lo_valid += 1

    all_drifts = hi_pair_dists + lo_pair_dists
    delta_shift = float(np.mean(all_drifts)) if all_drifts else np.nan

    # [F2] per-subject paired SWD(hi, lo)
    shared = set(hi_by_subj.keys()) & set(lo_by_subj.keys())
    sep_dists = []
    for s in shared:
        a = hi_by_subj[s]
        b = lo_by_subj[s]
        if a.shape[0] >= min_epochs and b.shape[0] >= min_epochs:
            d = random_projection_swd(a, b, n_projections, rng)
            if not np.isnan(d):
                sep_dists.append(d)
    delta_sep = float(np.mean(sep_dists)) if sep_dists else np.nan

    return delta_shift, delta_sep, int(hi_valid), int(lo_valid)


def compute_swd_region_metrics(
    feature_df: pd.DataFrame,
    meta_df: pd.DataFrame,
    region_to_features: Dict[str, List[str]],
    hi_pairs: List[Tuple[object, object]],
    lo_pairs: List[Tuple[object, object]],
    n_projections: int,
    min_epochs: int,
    seed: int,
) -> pd.DataFrame:
    rows = []
    total_hi_pairs = len(hi_pairs)
    total_lo_pairs = len(lo_pairs)

    for region in REGION_ORDER:
        feats = region_to_features.get(region, [])
        if not feats:
            continue

        r_seed = _region_seed(seed, region)   # [F7]
        delta_shift, delta_sep, hi_valid, lo_valid = compute_swd_block_metrics(
            block_df=feature_df[feats].copy(),
            meta_df=meta_df,
            hi_pairs=hi_pairs,
            lo_pairs=lo_pairs,
            n_projections=n_projections,
            min_epochs=min_epochs,
            seed=r_seed,
        )

        j_val = float(delta_shift / (delta_sep + EPSILON)) \
            if not (np.isnan(delta_shift) or np.isnan(delta_sep)) else np.nan

        rows.append({
            "region":         region,
            "n_features":     int(len(feats)),
            "delta_shift":    delta_shift,
            "delta_sep":      delta_sep,
            "J":              j_val,
            "hi_valid_pairs": int(hi_valid),
            "lo_valid_pairs": int(lo_valid),
            "total_hi_pairs": int(total_hi_pairs),
            "total_lo_pairs": int(total_lo_pairs),
            "n_projections":  int(n_projections),
            "method":         "SWD_region",
            "warning":        "EXPLORATORY ONLY",
        })

    out = pd.DataFrame(rows)
    if not out.empty:
        out = out.sort_values(["J", "delta_sep"], ascending=[True, False], na_position="last").reset_index(drop=True)
    return out


# ---------------------------------------------------------------------------
# [F5] True per-feature SWD — each feature gets its own score
#      (was: region-inherited, all features in same region had identical scores)
# ---------------------------------------------------------------------------

def compute_swd_feature_metrics(
    feature_df: pd.DataFrame,
    meta_df: pd.DataFrame,
    features: List[str],
    region_map: Dict[str, str],
    hi_pairs: List[Tuple[object, object]],
    lo_pairs: List[Tuple[object, object]],
    n_projections: int,
    min_epochs: int,
    seed: int,
) -> pd.DataFrame:
    """
    Per-feature SWD computed as 1-D sliced Wasserstein (= W1) on normalized data.
    This gives every feature its own distinct score instead of inheriting from its region.
    """
    cond = meta_df["condition"].astype(str).str.lower()
    subj = meta_df["subject"]
    hi_mask = cond == "hi"
    lo_mask = cond == "lo"

    total_hi_pairs = len(hi_pairs)
    total_lo_pairs = len(lo_pairs)

    rows = []
    for feat in features:
        feat_vals = feature_df[feat]

        hi_feat = feat_vals.loc[hi_mask].reset_index(drop=True)
        hi_subj = subj.loc[hi_mask].reset_index(drop=True)
        lo_feat = feat_vals.loc[lo_mask].reset_index(drop=True)
        lo_subj = subj.loc[lo_mask].reset_index(drop=True)

        hi_by_subj: Dict[object, np.ndarray] = {}
        for s, grp in pd.DataFrame({"f": hi_feat, "s": hi_subj}).groupby("s"):
            hi_by_subj[s] = grp["f"].dropna().values

        lo_by_subj: Dict[object, np.ndarray] = {}
        for s, grp in pd.DataFrame({"f": lo_feat, "s": lo_subj}).groupby("s"):
            lo_by_subj[s] = grp["f"].dropna().values

        # [F1] hi-hi and lo-lo drift
        hi_drift, hi_valid = _pair_drift(hi_by_subj, hi_pairs, min_epochs)
        lo_drift, lo_valid = _pair_drift(lo_by_subj, lo_pairs, min_epochs)

        if np.isnan(hi_drift) and np.isnan(lo_drift):
            delta_shift = np.nan
        elif np.isnan(hi_drift):
            delta_shift = lo_drift
        elif np.isnan(lo_drift):
            delta_shift = hi_drift
        else:
            delta_shift = float(np.mean([hi_drift, lo_drift]))

        # [F2] per-subject paired separation
        shared = set(hi_by_subj.keys()) & set(lo_by_subj.keys())
        sep_dists = []
        for s in shared:
            a, b = hi_by_subj[s], lo_by_subj[s]
            if len(a) >= min_epochs and len(b) >= min_epochs:
                sep_dists.append(wasserstein_distance(a, b))
        delta_sep = float(np.mean(sep_dists)) if sep_dists else np.nan

        j_val = float(delta_shift / (delta_sep + EPSILON)) \
            if not (np.isnan(delta_shift) or np.isnan(delta_sep)) else np.nan

        rows.append({
            "feature":          feat,
            "region":           region_map.get(feat, "unmapped"),
            "delta_shift":      delta_shift,
            "hi_drift":         hi_drift,
            "lo_drift":         lo_drift,
            "delta_sep":        delta_sep,
            "n_subjects_sep":   int(len(sep_dists)),
            "J":                j_val,
            "hi_valid_pairs":   int(hi_valid),
            "lo_valid_pairs":   int(lo_valid),
            "total_hi_pairs":   int(total_hi_pairs),
            "total_lo_pairs":   int(total_lo_pairs),
            "n_projections":    int(n_projections),
            "source":           "per_feature_1D_SWD",   # [F5]
            "method":           "SWD_feature_direct",
            "warning":          "EXPLORATORY ONLY",
        })

    out = pd.DataFrame(rows)
    out = out.sort_values(["J", "delta_sep"], ascending=[True, False], na_position="last").reset_index(drop=True)
    return out


# ---------------------------------------------------------------------------
# Feature selection rule
# [F4] Added absolute delta_sep floor (median) on top of q25 relative threshold.
# ---------------------------------------------------------------------------

def select_features_by_rule(
    metrics_df: pd.DataFrame,
    method_tag: str,
    max_selected: int = W1_MAX_SELECTED,
    min_subjects_sep: int = W1_MIN_SUBJECTS_SEP,
    min_pair_fraction: float = W1_MIN_PAIR_FRACTION,
    j_max: float = 1.0,
    j_threshold_mode: str = "dynamic",
    j_quantile: float = 0.75,
    abs_sep_floor_ratio: float = 0.5,
    sep_quantile: float = 0.25,
    balanced_region_fallback: bool = False,
) -> pd.DataFrame:
    """
    Keep all features that are eligible by coverage, separation and J-threshold.
    No hard max-selected cap is applied.

    Eligibility:
    - coverage constraints (subjects + pair fractions)
    - delta_sep >= max(q(sep_quantile), median(delta_sep) * abs_sep_floor_ratio)
    - J <= effective_j_threshold

    J threshold:
    - fixed   : effective_j_threshold = j_max
    - dynamic : effective_j_threshold = quantile(J, j_quantile) over sep-eligible pool

    The absolute floor prevents features with near-zero delta_sep from passing
    simply because all features are weak (q25 relative threshold alone fails here).
    """
    valid = metrics_df.dropna(subset=["delta_sep", "J"]).copy()
    if valid.empty:
        return pd.DataFrame(columns=list(metrics_df.columns) + ["selection_reason", "selection_method"])

    sep_quantile = float(np.clip(sep_quantile, 0.0, 1.0))
    j_quantile = float(np.clip(j_quantile, 0.0, 1.0))
    j_max = float(j_max)
    abs_sep_floor_ratio = float(max(0.0, abs_sep_floor_ratio))
    j_threshold_mode = str(j_threshold_mode).strip().lower()
    if j_threshold_mode not in {"fixed", "dynamic"}:
        raise ValueError("j_threshold_mode must be one of: fixed, dynamic")

    q_floor = float(valid["delta_sep"].quantile(sep_quantile))
    median_sep = float(valid["delta_sep"].median())
    abs_floor = median_sep * abs_sep_floor_ratio   # [F4]
    total_hi_pairs = max(int(valid["total_hi_pairs"].max()), 1) if "total_hi_pairs" in valid.columns else 1
    total_lo_pairs = max(int(valid["total_lo_pairs"].max()), 1) if "total_lo_pairs" in valid.columns else 1

    coverage_ok = (
        (valid["n_subjects_sep"] >= int(min_subjects_sep))
        & ((valid["hi_valid_pairs"] / total_hi_pairs) >= float(min_pair_fraction))
        & ((valid["lo_valid_pairs"] / total_lo_pairs) >= float(min_pair_fraction))
    )

    # Apply separation thresholds together.
    effective_floor = max(q_floor, abs_floor)
    sep_eligible = valid[
        coverage_ok
        & (valid["delta_sep"] >= effective_floor)
    ].copy()

    if sep_eligible.empty:
        fallback_pool = valid[coverage_ok].copy() if coverage_ok.any() else valid.copy()
        if fallback_pool.empty:
            return pd.DataFrame(columns=list(metrics_df.columns) + ["selection_reason", "selection_method"])
        sep_eligible = fallback_pool
        effective_floor = np.nan
        sep_reason = "fallback_no_sep_eligible"
    else:
        sep_reason = "sep_eligible"

    j_series = sep_eligible["J"].replace([np.inf, -np.inf], np.nan).dropna()
    if j_series.empty:
        return pd.DataFrame(columns=list(metrics_df.columns) + ["selection_reason", "selection_method"])

    if j_threshold_mode == "dynamic":
        effective_j_threshold = float(j_series.quantile(j_quantile))
        j_reason = f"dynamic_j_q{j_quantile:.2f}"
    else:
        effective_j_threshold = float(j_max)
        j_reason = f"fixed_j_{j_max:.3f}"

    selected = sep_eligible[sep_eligible["J"] <= effective_j_threshold].copy()
    if selected.empty:
        # If no feature passes J threshold (rare), keep all sep-eligible to avoid
        # over-pruning to an empty set.
        selected = sep_eligible.copy()
        j_reason += "_fallback_all_sep_eligible"

    if balanced_region_fallback and selected.empty and "region" in valid.columns:
        # Defensive fallback path (normally unreachable due sep_eligible fallback above).
        selected = valid.sort_values(["J", "delta_sep"], ascending=[True, False]).copy()

    selected = selected.sort_values(["J", "delta_sep"], ascending=[True, False]).copy()
    selected["selection_reason"] = (
        f"{sep_reason}_sep_ge_{effective_floor if np.isnan(effective_floor) else f'{effective_floor:.4f}'}_"
        f"{j_reason}_subjects_ge_{int(min_subjects_sep)}_pairfrac_ge_{float(min_pair_fraction):.2f}"
    )

    # Backward compatibility: keep argument accepted but intentionally not applied.
    selected["max_selected_ignored"] = int(max_selected)

    selected["selection_method"] = method_tag
    selected = selected.sort_values(["J", "delta_sep"], ascending=[True, False]).reset_index(drop=True)
    return selected


def preselect_w1_for_redundancy(
    w1_metrics: pd.DataFrame,
    top_k: int,
    min_subjects_sep: int,
    min_pair_fraction: float,
    j_threshold_mode: str,
    j_max: float,
    j_quantile: float,
) -> pd.DataFrame:
    """Build a broader W1 candidate pool for redundancy pruning.

    This intentionally prioritizes coverage and ranking quality over strict gating,
    so redundancy can act on a meaningful feature pool after W1-first screening.
    """
    if w1_metrics.empty:
        return pd.DataFrame(columns=list(w1_metrics.columns) + ["selection_reason", "selection_method"])

    valid = w1_metrics.dropna(subset=["delta_sep", "J"]).copy()
    if valid.empty:
        return pd.DataFrame(columns=list(w1_metrics.columns) + ["selection_reason", "selection_method"])

    top_k = int(top_k)
    total_hi_pairs = max(int(valid["total_hi_pairs"].max()), 1) if "total_hi_pairs" in valid.columns else 1
    total_lo_pairs = max(int(valid["total_lo_pairs"].max()), 1) if "total_lo_pairs" in valid.columns else 1

    coverage_ok = (
        (valid["n_subjects_sep"] >= int(min_subjects_sep))
        & ((valid["hi_valid_pairs"] / total_hi_pairs) >= float(min_pair_fraction))
        & ((valid["lo_valid_pairs"] / total_lo_pairs) >= float(min_pair_fraction))
    )

    pool = valid[coverage_ok].copy() if coverage_ok.any() else valid.copy()
    j_series = pool["J"].replace([np.inf, -np.inf], np.nan).dropna()
    if j_series.empty:
        return pd.DataFrame(columns=list(w1_metrics.columns) + ["selection_reason", "selection_method"])

    mode = str(j_threshold_mode).strip().lower()
    if mode == "dynamic":
        effective_j = float(j_series.quantile(float(np.clip(j_quantile, 0.0, 1.0))))
        reason_j = f"dynamic_j_q{float(np.clip(j_quantile, 0.0, 1.0)):.2f}"
    else:
        effective_j = float(j_max)
        reason_j = f"fixed_j_{j_max:.3f}"

    selected = pool[pool["J"] <= effective_j].copy()
    if selected.empty:
        selected = pool.copy()
        reason_j += "_fallback_all_pool"

    selected = selected.sort_values(["J", "delta_sep"], ascending=[True, False]).copy()
    if top_k > 0:
        selected = selected.head(top_k).copy()
        reason_k = f"top{top_k}"
    else:
        reason_k = "all_eligible"

    selected["selection_reason"] = f"w1_for_redundancy_{reason_j}_{reason_k}"
    selected["selection_method"] = "W1_preselection_for_redundancy"
    return selected.reset_index(drop=True)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="STEW cross-subject W1/SWD exploratory analysis (fixed)")
    parser.add_argument("--input",        default=DEFAULT_INPUT)
    parser.add_argument("--pruned-list",  default=DEFAULT_PRUNED_LIST)
    parser.add_argument("--output-dir",   default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--feature-source",
        choices=["all", "pruned"],
        default="all",
        help="Feature universe for W1 scoring: all wide features or only those in --pruned-list.",
    )
    parser.add_argument("--fold",         type=int,   default=None)
    parser.add_argument("--max-pairs",    type=int,   default=None,
                        help="Cap on subject pairs PER CONDITION (applied to both hi-hi and lo-lo)")
    parser.add_argument("--n-projections",type=int,   default=100)
    parser.add_argument("--min-epochs",   type=int,   default=5)
    parser.add_argument(
        "--w1-max-selected",
        type=int,
        default=W1_MAX_SELECTED,
        help="Legacy argument (ignored): selection now keeps all eligible features.",
    )
    parser.add_argument("--w1-min-subjects-sep", type=int, default=W1_MIN_SUBJECTS_SEP)
    parser.add_argument("--w1-min-pair-fraction", type=float, default=W1_MIN_PAIR_FRACTION)
    parser.add_argument("--w1-j-max", type=float, default=1.0,
                        help="Fixed J threshold used when --w1-j-threshold-mode=fixed.")
    parser.add_argument(
        "--w1-j-threshold-mode",
        choices=["fixed", "dynamic"],
        default="dynamic",
        help="How to derive J threshold for eligibility.",
    )
    parser.add_argument(
        "--w1-j-quantile",
        type=float,
        default=0.75,
        help="Quantile used when --w1-j-threshold-mode=dynamic.",
    )
    parser.add_argument("--w1-abs-sep-floor-ratio", type=float, default=0.5,
                        help="Absolute separation floor ratio vs median(delta_sep).")
    parser.add_argument("--w1-sep-quantile", type=float, default=0.25,
                        help="Relative separation quantile floor in [0, 1].")
    parser.add_argument(
        "--w1-preselect-top-k",
        type=int,
        default=DEFAULT_W1_PRESELECT_TOPK,
        help="Cap W1 preselection for redundancy (0 keeps all eligible features).",
    )
    parser.add_argument("--check-only",   action="store_true")
    swd_group = parser.add_mutually_exclusive_group()
    swd_group.add_argument("--skip-swd", dest="skip_swd", action="store_true",
                           help="Skip SWD diagnostics (default: on).")
    swd_group.add_argument("--with-swd", dest="skip_swd", action="store_false",
                           help="Enable SWD diagnostics in addition to W1 selection.")
    parser.set_defaults(skip_swd=True)
    return parser


# ---------------------------------------------------------------------------
# Main run
# ---------------------------------------------------------------------------

def run(args: argparse.Namespace) -> None:
    print("=" * 70)
    print("STEW CROSS-SUBJECT WASSERSTEIN EXPLORATORY ANALYSIS  [FIXED]")
    print("WARNING: OUTPUTS ARE EXPLORATORY ONLY.")
    print("=" * 70)

    ensure_dir(args.output_dir)

    df_raw = load_table(args.input)
    feature_df, meta_df = prepare_wide_features(df_raw)

    if feature_df.empty:
        raise RuntimeError("No wide numeric features found after data preparation.")
    if "subject" not in meta_df.columns or "condition" not in meta_df.columns:
        raise ValueError("Input data must contain subject and condition metadata columns.")

    # Drop RIEM features, drop near-constant columns, global median impute
    all_feature_cols = [c for c in feature_df.columns if not str(c).startswith("RIEM__")]
    feature_df = feature_df[all_feature_cols].copy()
    variances = feature_df.var(numeric_only=True)
    keep = variances[variances > 1e-12].index.tolist()
    feature_df = feature_df[keep].fillna(feature_df[keep].median(numeric_only=True))

    # [F3] Z-score normalize AFTER imputation so distances are scale-invariant
    print("  [F3] Applying z-score normalization...")
    feature_df = zscore_normalize(feature_df)

    feature_source = str(getattr(args, "feature_source", "all")).strip().lower()
    if feature_source not in {"all", "pruned"}:
        raise ValueError("feature_source must be 'all' or 'pruned'.")

    pruned_features = load_pruned_feature_list(args.pruned_list, required=(feature_source == "pruned"))
    region_map_all = assign_regions(feature_df.columns.tolist())

    compatibility_path = os.path.join(args.output_dir, "compatibility_report.json")
    compatibility = build_compatibility_report(
        df_all=df_raw, feature_df=feature_df, meta_df=meta_df,
        feature_cols=feature_df.columns.tolist(), pruned_features=pruned_features,
        region_map=region_map_all, args=args, output_path=compatibility_path,
    )

    if not compatibility["compatible_for_analysis"]:
        raise RuntimeError("Compatibility check failed. See compatibility_report.json.")

    if args.check_only:
        print("Check-only mode complete.")
        return

    if feature_source == "pruned":
        features = [f for f in pruned_features if f in feature_df.columns]
        if not features:
            raise RuntimeError("No pruned features available after compatibility filtering.")
    else:
        features = feature_df.columns.tolist()
        if not features:
            raise RuntimeError("No features available for W1 analysis.")

    feature_df = feature_df[features].copy()

    cond_col = meta_df["condition"].astype(str).str.lower()

    # [F6] Build eligible subject pools separately for hi and lo
    hi_subj_counts = meta_df.loc[cond_col == "hi", "subject"].value_counts()
    lo_subj_counts = meta_df.loc[cond_col == "lo", "subject"].value_counts()
    eligible_hi = sorted([s for s, n in hi_subj_counts.items() if int(n) >= args.min_epochs])
    eligible_lo = sorted([s for s, n in lo_subj_counts.items() if int(n) >= args.min_epochs])

    if len(eligible_hi) < 2:
        raise RuntimeError("Need at least 2 subjects with enough hi epochs.")
    if len(eligible_lo) < 2:
        raise RuntimeError("Need at least 2 subjects with enough lo epochs.")

    seed = RANDOM_SEED + (0 if args.fold is None else int(args.fold))
    hi_pairs = sample_subject_pairs(eligible_hi, args.max_pairs, seed=seed)
    lo_pairs = sample_subject_pairs(eligible_lo, args.max_pairs, seed=seed + 1)

    print(f"  Hi-eligible subjects: {len(eligible_hi)}, pairs: {len(hi_pairs)}")
    print(f"  Lo-eligible subjects: {len(eligible_lo)}, pairs: {len(lo_pairs)}")

    region_map = assign_regions(features)
    region_dist = Counter(region_map.values())
    print(f"  Feature source: {feature_source}")
    print(f"  Region distribution of analyzed features: {dict(region_dist)}")
    unmapped = [f for f, r in region_map.items() if r == "unmapped"]
    if unmapped:
        print(f"  WARNING: {len(unmapped)} unmapped features, first 20: {unmapped[:20]}")

    region_to_features: Dict[str, List[str]] = {k: [] for k in REGION_ORDER}
    for feat in features:
        r = region_map.get(feat, "unmapped")
        if r in region_to_features:
            region_to_features[r].append(feat)

    # ---- W1 per-feature ----
    print("  Computing W1 per-feature metrics...")
    w1_df = compute_w1_feature_metrics(
        feature_df=feature_df, meta_df=meta_df, features=features,
        hi_pairs=hi_pairs, lo_pairs=lo_pairs, min_epochs=args.min_epochs,
    )

    # ---- SWD region-level ----
    swd_region_df = pd.DataFrame()
    if not args.skip_swd:
        print("  Computing SWD region-level metrics...")
        swd_region_df = compute_swd_region_metrics(
            feature_df=feature_df, meta_df=meta_df,
            region_to_features=region_to_features,
            hi_pairs=hi_pairs, lo_pairs=lo_pairs,
            n_projections=args.n_projections, min_epochs=args.min_epochs, seed=seed,
        )
    else:
        print("  [SKIP] Skipping SWD region-level metrics.")

    # ---- SWD per-feature (direct, not inherited) ----
    swd_feature_df = pd.DataFrame()
    if not args.skip_swd:
        print("  Computing SWD per-feature metrics (direct 1D)...")
        swd_feature_df = compute_swd_feature_metrics(
            feature_df=feature_df, meta_df=meta_df, features=features,
            region_map=region_map,
            hi_pairs=hi_pairs, lo_pairs=lo_pairs,
            n_projections=args.n_projections, min_epochs=args.min_epochs, seed=seed,
        )
    else:
        print("  [SKIP] Skipping SWD per-feature metrics.")

    # ---- Selection ----
    selected_w1  = select_features_by_rule(
        w1_df,
        method_tag="W1",
        max_selected=int(getattr(args, "w1_max_selected", W1_MAX_SELECTED)),
        min_subjects_sep=int(getattr(args, "w1_min_subjects_sep", W1_MIN_SUBJECTS_SEP)),
        min_pair_fraction=float(getattr(args, "w1_min_pair_fraction", W1_MIN_PAIR_FRACTION)),
        j_max=float(getattr(args, "w1_j_max", 1.0)),
        j_threshold_mode=str(getattr(args, "w1_j_threshold_mode", "dynamic")),
        j_quantile=float(getattr(args, "w1_j_quantile", 0.75)),
        abs_sep_floor_ratio=float(getattr(args, "w1_abs_sep_floor_ratio", 0.5)),
        sep_quantile=float(getattr(args, "w1_sep_quantile", 0.25)),
    )
    preselected_w1 = preselect_w1_for_redundancy(
        w1_metrics=w1_df,
        top_k=int(getattr(args, "w1_preselect_top_k", DEFAULT_W1_PRESELECT_TOPK)),
        min_subjects_sep=int(getattr(args, "w1_min_subjects_sep", W1_MIN_SUBJECTS_SEP)),
        min_pair_fraction=float(getattr(args, "w1_min_pair_fraction", W1_MIN_PAIR_FRACTION)),
        j_threshold_mode=str(getattr(args, "w1_j_threshold_mode", "dynamic")),
        j_max=float(getattr(args, "w1_j_max", 1.0)),
        j_quantile=float(getattr(args, "w1_j_quantile", 0.75)),
    )

    selected_swd = pd.DataFrame()
    if not args.skip_swd:
        selected_swd = select_features_by_rule(
            swd_feature_df,
            method_tag="SWD",
            balanced_region_fallback=True,
            j_threshold_mode=str(getattr(args, "w1_j_threshold_mode", "dynamic")),
            j_max=float(getattr(args, "w1_j_max", 1.0)),
            j_quantile=float(getattr(args, "w1_j_quantile", 0.75)),
        )

    # ---- Save outputs ----
    paths = {
        "w1_full_metrics.csv":    w1_df,
        "selected_features_w1.csv":  selected_w1,
        "preselected_features_w1_for_redundancy.csv": preselected_w1,
    }
    if not args.skip_swd:
        paths.update({
            "swd_region_metrics.csv": swd_region_df,
            "swd_feature_metrics.csv":swd_feature_df,
            "selected_features_swd.csv": selected_swd,
        })
    for fname, df in paths.items():
        df.to_csv(os.path.join(args.output_dir, fname), index=False)

    manifest = {
        "created_at_utc": now_iso(),
        "warning": "EXPLORATORY ONLY. Not for leakage-safe CV training.",
        "input": args.input,
        "pruned_list": args.pruned_list,
        "output_dir": args.output_dir,
        "feature_source": feature_source,
        "w1_only_mode": bool(args.skip_swd),
        "fold": args.fold,
        "max_pairs_per_condition": args.max_pairs,
        "n_projections": int(args.n_projections),
        "min_epochs": int(args.min_epochs),
        "hi_eligible_subjects": int(len(eligible_hi)),
        "lo_eligible_subjects": int(len(eligible_lo)),
        "hi_pair_count": int(len(hi_pairs)),
        "lo_pair_count": int(len(lo_pairs)),
        "n_reference_features_requested": int(len(pruned_features)),
        "n_features_analyzed": int(len(features)),
        "n_selected_w1": int(len(selected_w1)),
        "n_preselected_w1_for_redundancy": int(len(preselected_w1)),
        "n_selected_swd": int(len(selected_swd)),
        "diagnostic_only_outputs": ["swd_region_metrics.csv"],
        "w1_selection": {
            "max_selected_legacy_ignored": int(getattr(args, "w1_max_selected", W1_MAX_SELECTED)),
            "min_subjects_sep": int(getattr(args, "w1_min_subjects_sep", W1_MIN_SUBJECTS_SEP)),
            "min_pair_fraction": float(getattr(args, "w1_min_pair_fraction", W1_MIN_PAIR_FRACTION)),
            "j_max": float(getattr(args, "w1_j_max", 1.0)),
            "j_threshold_mode": str(getattr(args, "w1_j_threshold_mode", "dynamic")),
            "j_quantile": float(getattr(args, "w1_j_quantile", 0.75)),
            "abs_sep_floor_ratio": float(getattr(args, "w1_abs_sep_floor_ratio", 0.5)),
            "sep_quantile": float(getattr(args, "w1_sep_quantile", 0.25)),
            "preselect_top_k_for_redundancy": int(getattr(args, "w1_preselect_top_k", DEFAULT_W1_PRESELECT_TOPK)),
        },
        "fixes_applied": [
            "F1: delta_shift = mean(hi-hi drift, lo-lo drift)",
            "F2: delta_sep = mean per-subject paired W1(hi, lo)",
            "F3: z-score normalization before all W1/SWD",
            "F4: absolute delta_sep floor = 0.5 * median(delta_sep)",
            "F5: SWD feature scores are true per-feature (1D SWD = W1), not region-inherited",
            "F6: lo-lo pairs sampled from lo-eligible subject pool separately",
            "F7: region seeds via deterministic hash, not magic offsets",
        ],
        "methods": {
            "W1_feature": "delta_shift=mean(hi-hi+lo-lo pair W1)/2; delta_sep=mean per-subject W1(hi,lo); J=shift/(sep+eps)",
            "W1_preselection_for_redundancy": "all eligible by default, optional top-k cap after J-threshold gating",
            "SWD_region": "region-level multivariate SWD; same delta_shift/delta_sep logic",
            "SWD_feature_direct": "per-feature 1D W1 on z-scored data; not region-inherited",
            "selection_rule": (
                "delta_sep >= max(q(sep_quantile), abs_sep_floor_ratio*median) "
                "AND J <= effective threshold (fixed or dynamic quantile); no hard max-selected cap"
            ),
        },
    }
    with open(os.path.join(args.output_dir, "manifest_wasserstein.json"), "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)

    print("\nOutputs saved:")
    for fname in list(paths.keys()) + ["manifest_wasserstein.json", "compatibility_report.json"]:
        print(f"  {os.path.join(args.output_dir, fname)}")
    print(f"\nSelected (W1): {len(selected_w1)} features")
    print(f"Preselected (W1->redundancy): {len(preselected_w1)} features")
    print(f"Selected (SWD): {len(selected_swd)} features")


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
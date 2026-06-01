from __future__ import annotations

"""Leakage-free LOSO classification for the SAM40 workload dataset.

What this script does per fold:
  1) Split by subject (Leave-One-Subject-Out).
  2) Fit baseline normalization using TRAIN subjects only.
     - Training subjects use their own 'lo' baseline when available.
     - The held-out test subject uses TRAIN-derived global baseline stats only.
  3) Perform W1 ranking on TRAIN only across all usable features.
  4) Prune redundancy on the fold-local W1 candidate pool (TRAIN only).
  5) Perform final W1 ranking and selection on TRAIN only.
  6) Balance the training set only.
  7) Train a classifier suite and evaluate on the held-out subject.

This is intentionally conservative and leakage-safe.

Expected input format:
  - Features/sam40_features_enhanced.parquet (narrow format, one row per epoch×channel)

Outputs:
  - CSV summary of all folds/models/feature sets
  - Per-fold selected feature lists
  - Aggregate summary
"""

import argparse
import json
import os
from dataclasses import dataclass
from datetime import datetime
from itertools import combinations
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from scipy.stats import wasserstein_distance
from sklearn.base import clone
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import AdaBoostClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import LeaveOneGroupOut, GroupKFold, GridSearchCV
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from lightgbm import LGBMClassifier
import warnings
warnings.filterwarnings("ignore", category=UserWarning, module="sklearn.utils.validation", message=".*X does not have valid feature names.*")

try:
    from xgboost import XGBClassifier  # type: ignore
    HAS_XGB = True
except Exception:
    HAS_XGB = False


RANDOM_SEED = 42
EPS = 1e-9

# ─────────────────────────────────────────────
# Path plumbing (SAM40-specific)
# ─────────────────────────────────────────────
_CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_ROOT = os.path.abspath(os.path.join(_CURRENT_DIR, "..", ".."))

DEFAULT_FEATURES = os.path.join(DATASET_ROOT, "runs", "feature_extraction", "outputs", "sam40_features_enhanced.parquet")
DEFAULT_OUTDIR = os.path.join(DATASET_ROOT, "runs", "loso_leakage_free", "outputs")

META_COLS = [
    "unique_id",
    "file",
    "task",
    "subject",
    "condition",
    "epoch_idx",
    "target",
    "label",
    "channel",
    "rating",
    "rating_rest",
    "rating_test",
]

ALGORITHMS = [
    ("LDA", LinearDiscriminantAnalysis()),
    ("LogRegL1", LogisticRegression(penalty="l1", solver="liblinear", class_weight="balanced", random_state=RANDOM_SEED, max_iter=2000)),
    ("RF", RandomForestClassifier(n_estimators=200, random_state=RANDOM_SEED, n_jobs=1)),
    ("LightGBM", LGBMClassifier(random_state=RANDOM_SEED, verbosity=-1, n_jobs=1)),
]

NEED_STANDARD_SCALER = {"LogRegL1", "LDA"}


_log_file = None

def init_file_logger(outdir: str) -> None:
    global _log_file
    log_dir = os.path.join(os.path.dirname(outdir), "logs")
    os.makedirs(log_dir, exist_ok=True)
    _log_file = open(os.path.join(log_dir, "loso_leakage_free.log"), "a", encoding="utf-8")

def log(msg: str) -> None:
    formatted = f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(formatted, flush=True)
    if _log_file is not None:
        _log_file.write(formatted + "\n")
        _log_file.flush()


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def load_table(path: str) -> pd.DataFrame:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Input file not found: {path}")
    if path.lower().endswith(".parquet"):
        return pd.read_parquet(path)
    return pd.read_csv(path)


def to_lower_str(series: pd.Series) -> pd.Series:
    return series.astype(str).str.strip().str.lower()


def safe_id(value: object) -> str:
    raw = str(value)
    return "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in raw)


def prepare_wide_features(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Convert narrow epoch×channel table into wide epoch rows."""
    if "subject" not in df.columns or "condition" not in df.columns:
        raise ValueError("Input must contain at least 'subject' and 'condition'.")

    df = df.copy().reset_index(drop=True)
    df["condition"] = to_lower_str(df["condition"])

    if "channel" not in df.columns:
        meta_df = df[[c for c in META_COLS if c in df.columns]].reset_index(drop=True)
        feat_df = df.select_dtypes(include=[np.number]).copy()
        feat_df = feat_df.drop(columns=[c for c in feat_df.columns if c in META_COLS], errors="ignore")
        return feat_df.reset_index(drop=True), meta_df.reset_index(drop=True)

    if "unique_id" not in df.columns:
        if "file" not in df.columns or "epoch_idx" not in df.columns:
            raise ValueError("Cannot pivot narrow table: missing unique_id and file/epoch_idx.")
        df["unique_id"] = df["file"].astype(str) + "_" + df["epoch_idx"].astype(str)

    index_cols = [c for c in META_COLS if c in df.columns and c != "channel"]
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    value_cols = [c for c in numeric_cols if c not in META_COLS]
    if not value_cols:
        raise ValueError("No numeric feature columns found.")

    pv = df.set_index(index_cols + ["channel"])[value_cols].unstack(level="channel")
    pv.columns = [f"{ch}_{feat}" for feat, ch in pv.columns]
    pv = pv.reset_index()

    meta_df = pv[[c for c in META_COLS if c in pv.columns]].copy().reset_index(drop=True)
    feat_df = pv.select_dtypes(include=[np.number]).copy()
    feat_df = feat_df.drop(columns=[c for c in META_COLS if c in feat_df.columns], errors="ignore")
    feat_df = feat_df.reset_index(drop=True)
    return feat_df, meta_df


@dataclass
class BaselineStats:
    mean: pd.Series
    std: pd.Series


class SubjectBaselineNormalizer:
    """Per-subject baseline normalization fit only on training data.

    Training subjects use their own 'lo' baseline if available.
    The held-out test subject is transformed using TRAIN-global baseline stats.
    """

    def __init__(self) -> None:
        self.subject_stats: Dict[object, BaselineStats] = {}
        self.global_stats: Optional[BaselineStats] = None
        self.feature_cols: Optional[List[str]] = None

    def fit(self, X: pd.DataFrame, meta: pd.DataFrame) -> "SubjectBaselineNormalizer":
        self.feature_cols = list(X.columns)
        meta = meta.reset_index(drop=True)
        X = X.reset_index(drop=True)

        cond = to_lower_str(meta["condition"]) if "condition" in meta.columns else None
        subjects = meta["subject"].dropna().unique().tolist()

        # Global training baseline stats (used for unseen test subject)
        if cond is not None:
            lo_mask = cond == "lo"
            if lo_mask.any():
                gmu = X.loc[lo_mask].mean()
                gsd = X.loc[lo_mask].std(ddof=1).replace(0.0, 1.0)
            else:
                gmu = X.mean()
                gsd = X.std(ddof=1).replace(0.0, 1.0)
        else:
            gmu = X.mean()
            gsd = X.std(ddof=1).replace(0.0, 1.0)

        self.global_stats = BaselineStats(mean=gmu, std=gsd)

        for subj in subjects:
            mask = meta["subject"] == subj
            subj_X = X.loc[mask]
            if cond is not None:
                lo_mask = mask & (cond == "lo")
                if lo_mask.any():
                    base = X.loc[lo_mask]
                else:
                    base = subj_X
            else:
                base = subj_X

            mu = base.mean()
            sd = base.std(ddof=1).replace(0.0, 1.0)
            self.subject_stats[subj] = BaselineStats(mean=mu, std=sd)

        return self

    def transform(self, X: pd.DataFrame, meta: pd.DataFrame) -> pd.DataFrame:
        if self.global_stats is None or self.feature_cols is None:
            raise RuntimeError("Normalizer must be fit before transform.")

        X = X.copy().reset_index(drop=True)
        meta = meta.reset_index(drop=True)
        out = pd.DataFrame(index=X.index, columns=self.feature_cols, dtype=float)

        for subj in meta["subject"].dropna().unique():
            mask = meta["subject"] == subj
            stats = self.subject_stats.get(subj, self.global_stats)
            out.loc[mask, self.feature_cols] = (X.loc[mask, self.feature_cols] - stats.mean) / stats.std

        # Any rows with missing subject fall back to global stats.
        missing = out.isna().any(axis=1)
        if missing.any():
            out.loc[missing, self.feature_cols] = (X.loc[missing, self.feature_cols] - self.global_stats.mean) / self.global_stats.std

        # Clean up infinities/NaNs.
        out = out.replace([np.inf, -np.inf], np.nan)
        out = out.fillna(0.0)
        return out

    def fit_transform(self, X: pd.DataFrame, meta: pd.DataFrame) -> pd.DataFrame:
        return self.fit(X, meta).transform(X, meta)


def redundancy_prune_features(
    X: pd.DataFrame,
    min_features_after_pruning: int = 30,
    thresh_range: Tuple[float, float] = (0.05, 0.30),
    thresh_step: float = 0.01,
) -> Tuple[List[str], Dict[str, object]]:
    """Hierarchical clustering on Spearman distance with medoid selection."""
    if X.shape[1] == 0:
        return [], {"threshold": None, "n_clusters": 0}

    if X.shape[1] == 1:
        return [X.columns[0]], {"threshold": 0.0, "n_clusters": 1}

    corr = X.corr(method="spearman").abs().fillna(0.0)
    dist = 1.0 - corr
    np.fill_diagonal(dist.values, 0.0)
    dist = dist.clip(lower=0.0, upper=2.0)

    # squareform requires symmetric matrix with zero diagonal.
    condensed = squareform(dist.values, checks=False)
    Z = linkage(condensed, method="average")

    thresholds = np.arange(thresh_range[0], thresh_range[1] + 1e-12, thresh_step)
    feasible: List[Tuple[float, int, np.ndarray]] = []
    for t in thresholds:
        clusters = fcluster(Z, t=t, criterion="distance")
        n_clusters = len(np.unique(clusters))
        if n_clusters >= min_features_after_pruning:
            feasible.append((float(t), int(n_clusters), clusters))

    if Z.shape[0] == 0:
        return X.columns.tolist(), {"threshold": 0.0, "n_clusters": X.shape[1]}

    if feasible:
        threshold, n_clusters, clusters = feasible[-1]
    else:
        threshold = float(thresh_range[1])
        clusters = fcluster(Z, t=threshold, criterion="distance")
        n_clusters = len(np.unique(clusters))

    selected: List[str] = []
    cluster_ids = np.unique(clusters)
    for c in cluster_ids:
        cols = X.columns[clusters == c].tolist()
        if len(cols) == 1:
            selected.append(cols[0])
            continue
        sub = dist.loc[cols, cols]
        medoid = sub.mean(axis=1).idxmin()
        selected.append(medoid)

    info = {
        "threshold": threshold,
        "n_clusters": int(n_clusters),
        "input_features": int(X.shape[1]),
        "selected_features": int(len(selected)),
    }
    return selected, info


def _subject_feature_arrays(
    X: pd.DataFrame,
    meta: pd.DataFrame,
    feature: str,
) -> Tuple[Dict[object, np.ndarray], Dict[object, np.ndarray], List[object]]:
    hi_by_subj: Dict[object, np.ndarray] = {}
    lo_by_subj: Dict[object, np.ndarray] = {}

    cond = to_lower_str(meta["condition"])
    subjects = meta["subject"].dropna().unique().tolist()

    for subj in subjects:
        mask_s = meta["subject"] == subj
        hi_vals = X.loc[mask_s & (cond == "hi"), feature].dropna().to_numpy(dtype=float)
        lo_vals = X.loc[mask_s & (cond == "lo"), feature].dropna().to_numpy(dtype=float)
        if len(hi_vals) > 0:
            hi_by_subj[subj] = hi_vals
        if len(lo_vals) > 0:
            lo_by_subj[subj] = lo_vals

    eligible = [s for s in subjects if s in hi_by_subj and s in lo_by_subj]
    return hi_by_subj, lo_by_subj, eligible


def compute_w1_metrics(
    X: pd.DataFrame,
    meta: pd.DataFrame,
    features: Sequence[str],
    max_pairs: Optional[int] = None,
) -> pd.DataFrame:
    """Compute delta_shift, delta_sep, and J score for each feature on TRAIN only."""
    meta = meta.reset_index(drop=True)
    cond = to_lower_str(meta["condition"])
    subjects = meta["subject"].dropna().unique().tolist()

    rows = []
    for feat in features:
        hi_by_subj, lo_by_subj, eligible = _subject_feature_arrays(X, meta, feat)
        if len(eligible) < 3:
            continue

        # Within-subject separation: mean W1(hi, lo) over training subjects.
        sep_vals = []
        for subj in eligible:
            sep_vals.append(wasserstein_distance(hi_by_subj[subj], lo_by_subj[subj]))
        delta_sep = float(np.mean(sep_vals)) if sep_vals else np.nan

        # Between-subject drift: average hi-hi and lo-lo pairwise W1.
        all_pairs = list(combinations(eligible, 2))
        if max_pairs is not None and max_pairs > 0 and len(all_pairs) > max_pairs:
            rng = np.random.default_rng(RANDOM_SEED)
            idx = np.sort(rng.choice(len(all_pairs), size=max_pairs, replace=False))
            all_pairs = [all_pairs[i] for i in idx]

        hi_dists = []
        lo_dists = []
        for s1, s2 in all_pairs:
            hi_dists.append(wasserstein_distance(hi_by_subj[s1], hi_by_subj[s2]))
            lo_dists.append(wasserstein_distance(lo_by_subj[s1], lo_by_subj[s2]))

        delta_shift = float(0.5 * (np.mean(hi_dists) + np.mean(lo_dists))) if hi_dists and lo_dists else np.nan
        J = float(delta_shift / (delta_sep + EPS)) if np.isfinite(delta_shift) and np.isfinite(delta_sep) else np.nan

        rows.append(
            {
                "feature": feat,
                "delta_shift": delta_shift,
                "delta_sep": delta_sep,
                "J": J,
                "n_subjects": int(len(eligible)),
                "n_pairs": int(len(all_pairs)),
            }
        )

    out = pd.DataFrame(rows)
    if out.empty:
        return out

    out = out.sort_values(["J", "delta_sep"], ascending=[True, False]).reset_index(drop=True)
    return out


def select_w1_features(
    metrics: pd.DataFrame,
    top_k: int = 30,
    use_threshold_rule: bool = True,
    min_delta_sep_abs: float = 0.0,
    j_max: float = 1.0,
    j_threshold_mode: str = "dynamic",
    j_quantile: float = 0.75,
) -> List[str]:
    if metrics.empty:
        return []

    m = metrics.copy()
    m = m.replace([np.inf, -np.inf], np.nan).dropna(subset=["delta_sep", "J"])
    if m.empty:
        return []

    if use_threshold_rule:
        j_threshold_mode = str(j_threshold_mode).strip().lower()
        if j_threshold_mode not in {"fixed", "dynamic"}:
            raise ValueError("j_threshold_mode must be one of: fixed, dynamic")

        j_quantile = float(np.clip(j_quantile, 0.0, 1.0))
        q25 = float(m["delta_sep"].quantile(0.25))
        med = float(m["delta_sep"].median())
        sep_floor = max(q25, 0.5 * med, float(max(0.0, min_delta_sep_abs)))
        sep_eligible = m[m["delta_sep"] >= sep_floor].copy()
        if sep_eligible.empty:
            sep_eligible = m.copy()

        j_series = sep_eligible["J"].replace([np.inf, -np.inf], np.nan).dropna()
        if j_series.empty:
            return []

        if j_threshold_mode == "dynamic":
            effective_j_threshold = float(j_series.quantile(j_quantile))
        else:
            effective_j_threshold = float(j_max)

        chosen = sep_eligible[sep_eligible["J"] <= effective_j_threshold].copy()
        if chosen.empty:
            chosen = sep_eligible.copy()

        chosen = chosen.sort_values(["J", "delta_sep"], ascending=[True, False])
        return chosen["feature"].tolist()

    ranked = m.sort_values(["J", "delta_sep"], ascending=[True, False])
    if int(top_k) > 0:
        ranked = ranked.head(int(top_k))
    return ranked["feature"].tolist()


def compute_subject_diffs(
    X: pd.DataFrame,
    meta: pd.DataFrame,
    feature: str,
    subjects: Sequence[object],
) -> np.ndarray:
    cond = to_lower_str(meta["condition"])
    diffs = []
    for subj in subjects:
        mask_s = meta["subject"] == subj
        hi = X.loc[mask_s & (cond == "hi"), feature].dropna().to_numpy(dtype=float)
        lo = X.loc[mask_s & (cond == "lo"), feature].dropna().to_numpy(dtype=float)
        if len(hi) > 0 and len(lo) > 0:
            diffs.append(float(np.median(hi) - np.median(lo)))
    return np.asarray(diffs, dtype=float)


def undersample_training_set(X: pd.DataFrame, y: pd.Series) -> Tuple[pd.DataFrame, pd.Series]:
    counts = y.value_counts()
    if len(counts) < 2:
        return X, y
    minority = counts.min()
    rng = np.random.default_rng(RANDOM_SEED)
    idx_parts = []
    for cls in sorted(counts.index.tolist()):
        cls_idx = y[y == cls].index.to_numpy()
        if len(cls_idx) > minority:
            cls_idx = rng.choice(cls_idx, size=minority, replace=False)
        idx_parts.append(cls_idx)
    idx = np.concatenate(idx_parts)
    rng.shuffle(idx)
    return X.loc[idx].reset_index(drop=True), y.loc[idx].reset_index(drop=True)


def predict_scores(model, X):
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X)
        if proba.ndim == 2 and proba.shape[1] >= 2:
            return proba[:, 1]
    if hasattr(model, "decision_function"):
        scores = model.decision_function(X)
        return np.asarray(scores, dtype=float)
    return np.asarray(model.predict(X), dtype=float)


def tune_feature_selection(
    X_tr: pd.DataFrame,
    meta_tr: pd.DataFrame,
    y_tr: pd.Series,
    max_pairs: Optional[int] = None,
    w1_scale: bool = True,
    min_delta_sep_abs: float = 0.05,
    w1_j_max: float = 1.0,
    w1_j_threshold_mode: str = "dynamic",
) -> Tuple[int, float]:
    best_score = -1.0
    best_min_feats = 30
    best_q = 0.75
    
    logo_inner = LeaveOneGroupOut()
    groups_inner = meta_tr["subject"].to_numpy()
    
    inner_splits = list(logo_inner.split(X_tr, y_tr, groups=groups_inner))
    if len(inner_splits) > 3:
        # systematic selection of 3 splits to ensure speed
        step = len(inner_splits) // 3
        inner_splits = [inner_splits[i * step] for i in range(3)]
        
    for min_feats in [20, 30, 40]:
        for q in [0.5, 0.6, 0.7, 0.8]:
            inner_scores = []
            for inner_tr_idx, inner_te_idx in inner_splits:
                in_tr_meta = meta_tr.iloc[inner_tr_idx].reset_index(drop=True)
                in_te_meta = meta_tr.iloc[inner_te_idx].reset_index(drop=True)
                in_X_tr = X_tr.iloc[inner_tr_idx].reset_index(drop=True)
                in_X_te = X_tr.iloc[inner_te_idx].reset_index(drop=True)
                in_y_tr = y_tr.iloc[inner_tr_idx].reset_index(drop=True)
                in_y_te = y_tr.iloc[inner_te_idx].reset_index(drop=True)
                
                in_tr_std = in_X_tr.std(ddof=1)
                k_cols = in_tr_std[in_tr_std > 0].index.tolist()
                if not k_cols:
                    continue
                
                # First pass W1 ranking
                if w1_scale:
                    scaler = StandardScaler()
                    in_X_tr_w1 = pd.DataFrame(scaler.fit_transform(in_X_tr[k_cols]), columns=k_cols)
                else:
                    in_X_tr_w1 = in_X_tr[k_cols].copy()
                    
                w1_m_pre = compute_w1_metrics(in_X_tr_w1, in_tr_meta, k_cols, max_pairs=100)
                preselected_in = select_w1_features(
                    w1_m_pre,
                    top_k=100,
                    use_threshold_rule=True,
                    min_delta_sep_abs=min_delta_sep_abs,
                    j_max=w1_j_max,
                    j_threshold_mode=w1_j_threshold_mode,
                    j_quantile=q,
                )
                if not preselected_in:
                    continue
                
                # Redundancy prune
                pruned_in, _ = redundancy_prune_features(
                    in_X_tr[preselected_in],
                    min_features_after_pruning=min_feats,
                    thresh_range=(0.05, 0.30),
                    thresh_step=0.01,
                )
                if not pruned_in:
                    continue
                    
                normalizer_in = SubjectBaselineNormalizer().fit(in_X_tr[pruned_in], in_tr_meta)
                X_tr_in_n = normalizer_in.transform(in_X_tr[pruned_in], in_tr_meta)
                X_te_in_n = normalizer_in.transform(in_X_te[pruned_in], in_te_meta)
                
                clf_in = LinearDiscriminantAnalysis(solver='lsqr', shrinkage='auto')
                clf_in.fit(X_tr_in_n, in_y_tr)
                pred_in = clf_in.predict(X_te_in_n)
                inner_scores.append(balanced_accuracy_score(in_y_te, pred_in))
                
            if inner_scores:
                mean_sc = np.mean(inner_scores)
                if mean_sc > best_score:
                    best_score = mean_sc
                    best_min_feats = min_feats
                    best_q = q
    return best_min_feats, best_q


def run_loso(
    df: pd.DataFrame,
    outdir: str,
    top_k: int = 30,
    min_features_after_pruning: int = 30,
    max_pairs: Optional[int] = None,
    use_threshold_rule: bool = True,
    min_delta_sep_abs: float = 0.05,
    w1_j_max: float = 1.0,
    w1_j_threshold_mode: str = "dynamic",
    w1_j_quantile: float = 0.75,
    pre_w1_top_k: int = 0,
    w1_scale: bool = True,
    tune: bool = False,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    feat_df, meta_df = prepare_wide_features(df)
    if "condition" not in meta_df.columns or "subject" not in meta_df.columns:
        raise ValueError("Prepared data must contain 'subject' and 'condition'.")

    meta_df = meta_df.reset_index(drop=True)
    feat_df = feat_df.reset_index(drop=True)
    meta_df["condition"] = to_lower_str(meta_df["condition"])
    meta_df["target"] = (meta_df["condition"] == "hi").astype(int)

    selection_order = "w1_then_redundancy"

    top_k = int(top_k)
    pre_w1_top_k = int(pre_w1_top_k)
    if pre_w1_top_k < 0:
        pre_w1_top_k = 0

    # Remove RIEM/COV-like features if present.
    keep_cols = [c for c in feat_df.columns if not any(k in c.lower() for k in ("riem", "cov", "riem__"))]
    feat_df = feat_df[keep_cols].copy()

    groups = meta_df["subject"].to_numpy()
    y_all = meta_df["target"].astype(int)

    logo = LeaveOneGroupOut()
    rows = []
    fold_selected_records = []

    fold_manifests_dir = os.path.join(os.path.dirname(outdir), "fold_manifests")
    ensure_dir(fold_manifests_dir)

    for fold, (train_idx, test_idx) in enumerate(logo.split(feat_df, y_all, groups=groups)):
        train_meta = meta_df.iloc[train_idx].reset_index(drop=True)
        test_meta = meta_df.iloc[test_idx].reset_index(drop=True)
        X_train = feat_df.iloc[train_idx].reset_index(drop=True)
        X_test = feat_df.iloc[test_idx].reset_index(drop=True)
        y_train = y_all.iloc[train_idx].reset_index(drop=True)
        y_test = y_all.iloc[test_idx].reset_index(drop=True)

        test_subj = str(test_meta["subject"].iloc[0])
        test_subj_safe = safe_id(test_subj)
        log(f"Fold {fold + 1}/{len(np.unique(groups))} | test_subject={test_subj} | Tune={tune}")

        # Guard invalid folds early.
        if y_train.nunique() < 2 or y_test.nunique() < 2:
            log(f"  [SKIP] Subject {test_subj}: single class in train/test")
            continue

        # Strict fold-local feature sanitation to avoid global leakage.
        X_train = X_train.replace([np.inf, -np.inf], np.nan)
        X_test = X_test.replace([np.inf, -np.inf], np.nan)

        train_std = X_train.std(ddof=1)
        keep_cols_fold = train_std[train_std > 0].index.tolist()
        if not keep_cols_fold:
            log(f"  [SKIP] Subject {test_subj}: no non-constant training features")
            continue

        X_train = X_train[keep_cols_fold].copy()
        X_test = X_test[keep_cols_fold].copy()

        train_median = X_train.median(numeric_only=True)
        X_train = X_train.fillna(train_median).fillna(0.0)
        X_test = X_test.fillna(train_median).fillna(0.0)

        # 1) Leakage-free baseline normalization.
        normalizer = SubjectBaselineNormalizer().fit(X_train, train_meta)
        X_train_n = normalizer.transform(X_train, train_meta)
        X_test_n = normalizer.transform(X_test, test_meta)

        if tune:
            log(f"  [Tuning FS] running fold-local inner GroupKFold feature selection tuning...")
            opt_min_feats, opt_q = tune_feature_selection(
                X_train_n,
                train_meta,
                y_train,
                max_pairs=max_pairs,
                w1_scale=w1_scale,
                min_delta_sep_abs=min_delta_sep_abs,
                w1_j_max=w1_j_max,
                w1_j_threshold_mode=w1_j_threshold_mode,
            )
            log(f"  [Tuning FS] Selected best min_features_after_pruning={opt_min_feats}, w1_j_quantile={opt_q:.2f}")
        else:
            opt_min_feats = min_features_after_pruning
            opt_q = w1_j_quantile

        # Fold-local scaling for W1 ranking only (train-derived stats only).
        if w1_scale:
            w1_scaler = StandardScaler()
            X_train_w1 = pd.DataFrame(
                w1_scaler.fit_transform(X_train_n),
                columns=X_train_n.columns,
            )
        else:
            X_train_w1 = X_train_n.copy()

        # First pass W1 ranking on all train features to keep a stronger candidate pool.
        w1_metrics_pre = compute_w1_metrics(
            X_train_w1,
            train_meta,
            X_train_w1.columns.tolist(),
            max_pairs=max_pairs,
        )
        preselected = select_w1_features(
            w1_metrics_pre,
            top_k=pre_w1_top_k,
            use_threshold_rule=use_threshold_rule,
            min_delta_sep_abs=min_delta_sep_abs,
            j_max=w1_j_max,
            j_threshold_mode=w1_j_threshold_mode,
            j_quantile=opt_q,
        )
        if len(preselected) == 0:
            if not w1_metrics_pre.empty:
                ranked_pre = (
                    w1_metrics_pre
                    .sort_values(["J", "delta_sep"], ascending=[True, False])["feature"]
                    .tolist()
                )
                preselected = ranked_pre[:pre_w1_top_k] if pre_w1_top_k > 0 else ranked_pre
            else:
                fallback_pre = X_train_n.columns.tolist()
                preselected = fallback_pre[:pre_w1_top_k] if pre_w1_top_k > 0 else fallback_pre

        X_train_pool = X_train_n[preselected].copy()

        # Redundancy pruning on the W1 candidate pool (TRAIN only).
        pruned_features, prune_info = redundancy_prune_features(
            X_train_pool,
            min_features_after_pruning=opt_min_feats,
            thresh_range=(0.05, 0.30),
            thresh_step=0.01,
        )
        if len(pruned_features) == 0:
            raise RuntimeError("Redundancy pruning produced no features.")

        X_train_p = X_train_n[pruned_features].copy()
        X_test_p = X_test_n[pruned_features].copy()
        X_train_w1_pruned = X_train_w1[pruned_features].copy()

        # Final W1 ranking on TRAIN only after pruning.
        w1_metrics = compute_w1_metrics(X_train_w1_pruned, train_meta, pruned_features, max_pairs=max_pairs)
        selected = select_w1_features(
            w1_metrics,
            top_k=top_k,
            use_threshold_rule=use_threshold_rule,
            min_delta_sep_abs=min_delta_sep_abs,
            j_max=w1_j_max,
            j_threshold_mode=w1_j_threshold_mode,
            j_quantile=opt_q,
        )
        if len(selected) == 0:
            if top_k > 0:
                selected = pruned_features[: min(top_k, len(pruned_features))]
            else:
                selected = pruned_features.copy()

        X_train_s = X_train_p[selected].copy()
        X_test_s = X_test_p[selected].copy()

        # Save selected features for this fold under fold_manifests.
        fold_id = int(fold)
        fold_feat_path = os.path.join(fold_manifests_dir, f"fold_{fold_id:02d}_subject_{test_subj_safe}_selected_features.json")
        with open(fold_feat_path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "fold": fold_id,
                    "test_subject": test_subj,
                    "pruning": prune_info,
                    "selection_order": selection_order,
                    "w1_scaled_for_ranking": bool(w1_scale),
                    "min_delta_sep_abs": float(min_delta_sep_abs),
                    "w1_j_max": float(w1_j_max),
                    "w1_j_threshold_mode": str(w1_j_threshold_mode),
                    "w1_j_quantile": float(opt_q),
                    "selected_feature_count": len(selected),
                    "selected_features": selected,
                },
                f,
                indent=2,
            )

        # Prepare a common train/test numpy view.
        X_train_np = X_train_s.to_numpy(dtype=float)
        X_test_np = X_test_s.to_numpy(dtype=float)

        # 4) Balance training data only.
        X_train_bal_df = pd.DataFrame(X_train_np, columns=selected)
        X_train_bal_df["__y__"] = y_train.values
        X_train_bal_df["__subject__"] = train_meta["subject"].values
        X_bal_df, y_bal = undersample_training_set(X_train_bal_df[selected + ["__subject__"]], y_train)
        
        # Keep sub_bal for GroupKFold tuning
        sub_bal = X_bal_df["__subject__"].copy()
        X_bal_df = X_bal_df[selected].copy()
        
        y_bal = y_bal.astype(int)
        if y_bal.nunique() < 2:
            log(f"  [SKIP] Subject {test_subj}: single class after undersampling")
            continue

        # 5) Train each classifier.
        for model_name, base_clf in ALGORITHMS:
            try:
                Xb = X_bal_df.copy()
                Xt = pd.DataFrame(X_test_np, columns=selected)

                if model_name in NEED_STANDARD_SCALER:
                    scaler = StandardScaler()
                    Xtr_train = scaler.fit_transform(Xb)
                    Xte_test = scaler.transform(Xt)
                else:
                    Xtr_train = Xb.to_numpy()
                    Xte_test = Xt.to_numpy()

                # Ensure C-contiguous float64 memory layout to prevent OpenBLAS striding/GEMM segfaults on Windows
                Xtr_train = np.ascontiguousarray(Xtr_train, dtype=float)
                Xte_test = np.ascontiguousarray(Xte_test, dtype=float)

                # Classifier parameter tuning inside fold
                if tune:
                    n_unique_groups = len(np.unique(sub_bal))
                    inner_cv = GroupKFold(n_splits=min(5, n_unique_groups))
                    
                    if model_name == "LDA":
                        estimator = LinearDiscriminantAnalysis(solver='lsqr')
                        param_grid = {"shrinkage": [None, "auto", 0.1, 0.5, 0.9]}
                    elif model_name == "LogRegL1":
                        estimator = LogisticRegression(penalty="l1", solver="liblinear", class_weight="balanced", random_state=RANDOM_SEED, max_iter=2000)
                        param_grid = {"C": [0.01, 0.1, 1.0, 10.0]}
                    elif model_name == "RF":
                        estimator = RandomForestClassifier(n_estimators=200, random_state=RANDOM_SEED, n_jobs=1)
                        param_grid = {"max_depth": [5, 10, None], "min_samples_split": [2, 5, 10]}
                    elif model_name == "LightGBM":
                        estimator = LGBMClassifier(random_state=RANDOM_SEED, verbosity=-1, n_jobs=1)
                        param_grid = {"learning_rate": [0.01, 0.05, 0.1], "max_depth": [3, 5, -1]}
                    else:
                        raise ValueError(f"Unknown model: {model_name}")

                    grid = GridSearchCV(
                        estimator=estimator,
                        param_grid=param_grid,
                        scoring="balanced_accuracy",
                        cv=inner_cv,
                        n_jobs=1,
                    )
                    grid.fit(Xtr_train, y_bal, groups=sub_bal)
                    clf = grid.best_estimator_
                    best_params = grid.best_params_
                else:
                    best_params = {}
                    clf = clone(base_clf)
                    clf.fit(Xtr_train, y_bal)

                # Decision threshold tuning
                train_scores = predict_scores(clf, Xtr_train)
                if tune:
                    threshold_grid = [0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7]
                    best_thresh = 0.5
                    best_train_acc = -1.0
                    for th in threshold_grid:
                        train_preds = (train_scores >= th).astype(int)
                        train_acc = balanced_accuracy_score(y_bal, train_preds)
                        if train_acc > best_train_acc:
                            best_train_acc = train_acc
                            best_thresh = th
                else:
                    best_thresh = 0.5

                test_scores = predict_scores(clf, Xte_test)
                pred = (test_scores >= best_thresh).astype(int)

                bal_acc = balanced_accuracy_score(y_test, pred)
                try:
                    auc = roc_auc_score(y_test, test_scores)
                except Exception:
                    auc = np.nan

                rows.append(
                    {
                        "fold": fold_id,
                        "test_subject": test_subj,
                        "model": model_name,
                        "n_train": int(len(train_idx)),
                        "n_test": int(len(test_idx)),
                        "n_pruned_features": int(len(pruned_features)),
                        "n_selected_features": int(len(selected)),
                        "selection_order": selection_order,
                        "w1_scaled_for_ranking": bool(w1_scale),
                        "balanced_acc": float(bal_acc),
                        "auc": float(auc) if np.isfinite(auc) else np.nan,
                        "prune_threshold": float(prune_info.get("threshold", np.nan)) if prune_info.get("threshold") is not None else np.nan,
                        "n_clusters": int(prune_info.get("n_clusters", 0)),
                        "best_params": json.dumps(best_params),
                        "best_threshold": float(best_thresh),
                    }
                )
            except Exception as e:
                log(f"  [ERROR] Fold {fold_id} subject {test_subj} model {model_name} failed: {e}")
                continue

        # Save fold-level W1 metrics under fold_manifests.
        w1_out = os.path.join(fold_manifests_dir, f"fold_{fold_id:02d}_subject_{test_subj_safe}_w1_metrics.csv")
        w1_metrics.to_csv(w1_out, index=False)

        for f in selected:
            fold_selected_records.append(
                {
                    "fold": fold_id,
                    "test_subject": test_subj,
                    "feature": f,
                }
            )

    summary_columns = [
        "fold",
        "test_subject",
        "model",
        "n_train",
        "n_test",
        "n_pruned_features",
        "n_selected_features",
        "selection_order",
        "w1_scaled_for_ranking",
        "balanced_acc",
        "auc",
        "prune_threshold",
        "n_clusters",
        "best_params",
        "best_threshold",
    ]
    summary_df = pd.DataFrame(rows, columns=summary_columns)
    selected_df = pd.DataFrame(fold_selected_records, columns=["fold", "test_subject", "feature"])
    return summary_df, selected_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Leakage-free LOSO classification for SAM40.")
    parser.add_argument("--features", type=str, default=DEFAULT_FEATURES, help="Input feature table (.parquet/.csv)")
    parser.add_argument("--outdir", type=str, default=DEFAULT_OUTDIR, help="Output directory")
    parser.add_argument(
        "--top-k",
        type=int,
        default=30,
        help="Used only when --no-threshold-rule is set (pure ranking mode) or for fallback capping.",
    )
    parser.add_argument(
        "--min-features-after-pruning",
        type=int,
        default=30,
        help="Minimum number of clusters/features to retain during redundancy pruning",
    )
    parser.add_argument(
        "--max-pairs",
        type=int,
        default=1000,
        help="Optional cap on subject pairs used in W1 drift estimation (0 = use all pairs)",
    )
    parser.add_argument(
        "--no-threshold-rule",
        action="store_true",
        help="Disable J-score / delta_sep threshold selection and use pure top-k ranking",
    )
    parser.add_argument(
        "--pre-w1-top-k",
        type=int,
        default=100,
        help="Cap pre-redundancy W1 candidates (0 keeps all eligible).",
    )
    parser.add_argument(
        "--min-delta-sep-abs",
        type=float,
        default=0.05,
        help="Absolute minimum delta_sep required by threshold-rule feature selection.",
    )
    parser.add_argument(
        "--w1-j-max",
        type=float,
        default=1.0,
        help="Fixed J threshold when --w1-j-threshold-mode=fixed.",
    )
    parser.add_argument(
        "--w1-j-threshold-mode",
        choices=["fixed", "dynamic"],
        default="dynamic",
        help="How J threshold is derived for threshold-rule selection.",
    )
    parser.add_argument(
        "--w1-j-quantile",
        type=float,
        default=0.75,
        help="J quantile used when --w1-j-threshold-mode=dynamic.",
    )
    parser.add_argument(
        "--no-w1-scaling",
        action="store_true",
        help="Disable fold-local StandardScaler before W1 ranking.",
    )
    parser.add_argument(
        "--stability-threshold",
        type=float,
        default=0.70,
        help="Fold-frequency threshold for stable feature reporting (e.g., 0.70 = 70 percent of folds).",
    )
    parser.add_argument(
        "--tune",
        action="store_true",
        default=False,
        help="Tune model hyperparameters, decision thresholds, and feature selection parameters fold-locally",
    )
    args = parser.parse_args()

    out_dir = args.outdir
    if args.tune and args.outdir == DEFAULT_OUTDIR:
        out_dir = os.path.join(DATASET_ROOT, "runs", "loso_leakage_free_tuned", "outputs")

    ensure_dir(out_dir)
    init_file_logger(out_dir)

    log("=" * 60)
    log("SAM40 LEAKAGE-FREE LOSO CLASSIFICATION")
    log("=" * 60)

    df = load_table(args.features)
    if "condition" not in df.columns:
        raise ValueError("Input table must contain a 'condition' column.")
    if "subject" not in df.columns:
        raise ValueError("Input table must contain a 'subject' column.")

    df["condition"] = to_lower_str(df["condition"])

    summary_df, selected_df = run_loso(
        df=df,
        outdir=out_dir,
        top_k=args.top_k,
        min_features_after_pruning=args.min_features_after_pruning,
        max_pairs=None if args.max_pairs <= 0 else args.max_pairs,
        use_threshold_rule=not args.no_threshold_rule,
        min_delta_sep_abs=max(0.0, float(args.min_delta_sep_abs)),
        w1_j_max=float(args.w1_j_max),
        w1_j_threshold_mode=str(args.w1_j_threshold_mode),
        w1_j_quantile=float(args.w1_j_quantile),
        pre_w1_top_k=int(args.pre_w1_top_k),
        w1_scale=not bool(args.no_w1_scaling),
        tune=bool(args.tune),
    )

    timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    summary_path = os.path.join(out_dir, f"loso_summary_leakage_free_{timestamp}.csv")
    selected_path = os.path.join(out_dir, f"selected_features_by_fold_{timestamp}.csv")
    aggregate_path = os.path.join(out_dir, f"loso_aggregate_leakage_free_{timestamp}.csv")
    feature_freq_path = os.path.join(out_dir, f"feature_frequency_leakage_free_{timestamp}.csv")
    stable_tag = int(round(float(args.stability_threshold) * 100.0))
    stable_path = os.path.join(out_dir, f"stable_features_{stable_tag}pct_{timestamp}.csv")
    
    manifest_dir = os.path.join(os.path.dirname(out_dir), "manifests")
    ensure_dir(manifest_dir)
    manifest_path = os.path.join(manifest_dir, f"manifest_{timestamp}.json")

    summary_df.to_csv(summary_path, index=False)
    selected_df.to_csv(selected_path, index=False)

    if not summary_df.empty and not selected_df.empty:
        n_folds_done = max(int(summary_df["fold"].nunique()), 1)
        feature_freq_df = (
            selected_df.groupby("feature", as_index=False)["fold"]
            .nunique()
            .rename(columns={"fold": "n_folds_selected"})
        )
        feature_freq_df["selection_rate"] = feature_freq_df["n_folds_selected"] / float(n_folds_done)
        feature_freq_df = feature_freq_df.sort_values(
            ["selection_rate", "n_folds_selected", "feature"],
            ascending=[False, False, True],
        ).reset_index(drop=True)
    else:
        feature_freq_df = pd.DataFrame(columns=["feature", "n_folds_selected", "selection_rate"])

    stability_threshold = float(np.clip(args.stability_threshold, 0.0, 1.0))
    stable_df = feature_freq_df[feature_freq_df["selection_rate"] >= stability_threshold].copy()

    feature_freq_df.to_csv(feature_freq_path, index=False)
    stable_df.to_csv(stable_path, index=False)

    if summary_df.empty:
        log("No fold/model results collected; writing empty aggregate summary.")
        agg = pd.DataFrame(
            columns=[
                "model",
                "mean_balanced_acc",
                "std_balanced_acc",
                "median_balanced_acc",
                "mean_auc",
                "std_auc",
                "median_auc",
                "mean_n_selected_features",
            ]
        )
    else:
        agg = (
            summary_df.groupby("model", as_index=False)
            .agg(
                mean_balanced_acc=("balanced_acc", "mean"),
                std_balanced_acc=("balanced_acc", "std"),
                median_balanced_acc=("balanced_acc", "median"),
                mean_auc=("auc", "mean"),
                std_auc=("auc", "std"),
                median_auc=("auc", "median"),
                mean_n_selected_features=("n_selected_features", "mean"),
            )
            .sort_values("mean_balanced_acc", ascending=False)
            .reset_index(drop=True)
        )
    agg.to_csv(aggregate_path, index=False)

    # ── Beautiful Publication-Ready Boxplot + Swarmplot ─────────────
    boxplot_path = os.path.join(out_dir, "loso_summary_boxplot.png")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import seaborn as sns
        
        sns.set_theme(style="whitegrid", context="paper")
        fig, ax = plt.subplots(figsize=(6, 4.5), dpi=300)
        
        # Color palette (LDA, LogRegL1, RF, LightGBM)
        colors = ["#2b5c8f", "#d95f02", "#7570b3", "#e7298a"]
        sns.boxplot(
            data=summary_df, 
            x="model", 
            y="balanced_acc", 
            ax=ax, 
            palette=colors, 
            width=0.4, 
            fliersize=0,
            boxprops=dict(alpha=0.85)
        )
        sns.stripplot(
            data=summary_df, 
            x="model", 
            y="balanced_acc", 
            ax=ax, 
            color="black", 
            alpha=0.35, 
            jitter=0.12, 
            size=4
        )
        
        ax.axhline(0.5, ls="--", color="gray", lw=1.2, label="Chance Level (0.50)")
        ax.set_ylim(0.35, 1.05)
        ax.set_ylabel("Balanced Accuracy", fontsize=11, fontweight="bold")
        ax.set_xlabel("Classifier Model", fontsize=11, fontweight="bold")
        ax.set_title("SAM40 Leakage-Free LOSO Classification", fontsize=12, fontweight="bold", pad=12)
        ax.legend(loc="lower left")
        
        plt.tight_layout()
        plt.savefig(boxplot_path, dpi=300)
        plt.close(fig)
        log(f"Saved publication-quality boxplot -> {boxplot_path}")
    except Exception as e:
        log(f"Failed to generate boxplot: {e}")

    manifest = {
        "script": "sam40_loso_leakage_free.py",
        "script_path": os.path.abspath(__file__),
        "created_at_utc": datetime.utcnow().isoformat(),
        "input_features": args.features,
        "outdir": out_dir,
        "top_k": args.top_k,
        "selection_order": "w1_then_redundancy",
        "pre_w1_top_k": int(args.pre_w1_top_k),
        "min_features_after_pruning": args.min_features_after_pruning,
        "max_pairs": args.max_pairs,
        "threshold_rule_enabled": not args.no_threshold_rule,
        "w1_scale_for_ranking": not bool(args.no_w1_scaling),
        "min_delta_sep_abs": max(0.0, float(args.min_delta_sep_abs)),
        "w1_j_max": float(args.w1_j_max),
        "w1_j_threshold_mode": str(args.w1_j_threshold_mode),
        "w1_j_quantile": float(np.clip(args.w1_j_quantile, 0.0, 1.0)),
        "stability_threshold": float(np.clip(args.stability_threshold, 0.0, 1.0)),
        "tune": bool(args.tune),
        "n_folds": int(summary_df["fold"].nunique()) if not summary_df.empty else 0,
        "n_models": int(summary_df["model"].nunique()) if not summary_df.empty else 0,
        "n_stable_features": int(len(stable_df)),
        "summary_path": summary_path,
        "selected_path": selected_path,
        "aggregate_path": aggregate_path,
        "feature_frequency_path": feature_freq_path,
        "stable_features_path": stable_path,
    }
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    log(f"Saved summary: {summary_path}")
    log(f"Saved aggregate: {aggregate_path}")
    log(f"Saved selected features: {selected_path}")
    log(f"Saved feature frequency: {feature_freq_path}")
    log(f"Saved stable features: {stable_path}")
    log(f"Saved manifest: {manifest_path}")

    # Save latest shortcuts in registry/latest
    latest_dir = os.path.join(DATASET_ROOT, "registry", "latest")
    ensure_dir(latest_dir)
    with open(os.path.join(latest_dir, "leakage_free_summary.txt"), "w", encoding="utf-8") as f:
        f.write(os.path.abspath(summary_path))
    with open(os.path.join(latest_dir, "leakage_free_aggregate.txt"), "w", encoding="utf-8") as f:
        f.write(os.path.abspath(aggregate_path))
    with open(os.path.join(latest_dir, "leakage_free_stable_features.txt"), "w", encoding="utf-8") as f:
        f.write(os.path.abspath(stable_path))
    with open(os.path.join(latest_dir, "leakage_free_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    log("Saved registry latest pointers.")
    log("Done.")


if __name__ == "__main__":
    main()

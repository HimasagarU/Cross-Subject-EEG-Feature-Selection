from __future__ import annotations

"""Standard LOSO classification for the STEW workload dataset.

This is a benchmark script for comparing fixed, precomputed feature sets.
It does NOT rerun redundancy pruning / Wasserstein ranking inside folds.
That makes it useful for ablations, but it is not the main leakage-free
end-to-end evaluation.

Feature sets supported:
  - all-features (optional baseline from the full feature table)
  - redundancy-pruned
  - w1
  - hboot-w1
  - w1 union hboot-w1
  - w1 intersection hboot-w1

Protocol (per fold):
  1) Leave one subject out as test.
  2) Per-subject baseline normalization using each subject's own 'lo' epochs
     on TRAIN subjects only; unseen test subject falls back to TRAIN-global
     baseline stats.
  3) No additional feature selection.
  4) Balance training classes by undersampling.
  5) Train a classifier suite and evaluate on the held-out subject.

Outputs:
  - outputs/loso_summary.csv
  - outputs/loso_aggregate.csv
  - outputs/loso_summary_boxplot.png
  - outputs/feature_set_inventory.csv
  - folds/ per-fold feature-set folders with selected feature list, confusion matrix,
    and saved models.
  - zips/ zipped fold directories
"""

import argparse
import glob
import json
import os
import shutil
import time
import traceback
import warnings
from dataclasses import dataclass
from datetime import datetime
from typing import Dict, List, Optional, Sequence, Tuple

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.base import clone
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import AdaBoostClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, roc_auc_score
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from lightgbm import LGBMClassifier

try:
    from xgboost import XGBClassifier  # type: ignore
    HAS_XGB = True
except Exception:
    HAS_XGB = False

warnings.filterwarnings("ignore")

RANDOM_SEED = 42

# ─────────────────────────────────────────────
# Path plumbing (STEW-specific)
# ─────────────────────────────────────────────
_CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
STEW_ROOT = os.path.abspath(os.path.join(_CURRENT_DIR, "..", ".."))

DEFAULT_FEATURES = os.path.join(STEW_ROOT, "runs", "feature_extraction", "outputs", "stew_features_enhanced.parquet")
DEFAULT_OUT_DIR = os.path.join(STEW_ROOT, "runs", "loso_standard")
REDUNDANCY_FEATURES_FILE = os.path.join(STEW_ROOT, "runs", "redundancy", "outputs", "selected_features_redundancy_pruned.csv")
W1_FEATURES_FILE = os.path.join(STEW_ROOT, "runs", "wasserstein", "outputs", "selected_features_w1.csv")
HBOOT_W1_DIR = os.path.join(STEW_ROOT, "runs", "biomarker_validation", "outputs", "w1")

META_COLS = [
    "unique_id", "file", "task", "subject", "condition", "epoch_idx",
    "target", "label", "channel", "rating", "rating_rest", "rating_test",
]

LABEL_MAP = {"lo": 0, "hi": 1}
NEEDS_STANDARD_SCALER = {"LogRegL1", "LDA"}

ALGORITHMS = [
    ("LDA", LinearDiscriminantAnalysis()),
    ("LogRegL1", LogisticRegression(penalty="l1", solver="liblinear", class_weight="balanced", random_state=RANDOM_SEED, max_iter=2000)),
    ("RF", RandomForestClassifier(n_estimators=200, random_state=RANDOM_SEED, n_jobs=1)),
    ("LightGBM", LGBMClassifier(random_state=RANDOM_SEED, verbosity=-1, n_jobs=1)),
]


_log_file = None

def init_file_logger(out_dir: str) -> None:
    global _log_file
    log_dir = os.path.join(out_dir, "logs")
    os.makedirs(log_dir, exist_ok=True)
    _log_file = open(os.path.join(log_dir, "run.log"), "a", encoding="utf-8")

def log(msg: str) -> None:
    formatted = f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(formatted, flush=True)
    if _log_file is not None:
        _log_file.write(formatted + "\n")
        _log_file.flush()


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def load_features(path: str, exclude_subjects: Optional[Sequence[int]] = None) -> pd.DataFrame:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Feature file not found: {path}")
    df = pd.read_parquet(path) if path.lower().endswith(".parquet") else pd.read_csv(path)
    if "condition" not in df.columns or "subject" not in df.columns:
        raise ValueError("Input features must contain 'subject' and 'condition' columns.")
    df = df.copy()
    df["condition"] = df["condition"].astype(str).str.strip().str.lower()
    if "target" not in df.columns:
        df["target"] = (df["condition"] == "hi").astype(int)
    if exclude_subjects:
        df = df[~df["subject"].isin(exclude_subjects)].reset_index(drop=True)
    return df


def load_feature_list_csv(path: str) -> List[str]:
    if not path or not os.path.exists(path):
        return []
    fdf = pd.read_csv(path)
    if fdf.empty:
        return []
    col = "feature" if "feature" in fdf.columns else fdf.columns[0]
    return fdf[col].dropna().astype(str).tolist()


def latest_hboot_file(base_dir: str, method: str, override_path: Optional[str] = None) -> Optional[str]:
    if override_path:
        return override_path if os.path.exists(override_path) else None
    pattern = os.path.join(base_dir, f"final_selected_features_{method}_*.csv")
    matches = glob.glob(pattern)
    if not matches:
        return None
    return max(matches, key=os.path.getmtime)


def safe_dirname(name: str) -> str:
    return name.replace(" ", "_").replace("/", "_")


def load_precomputed_feature_sets(hboot_w1_path: Optional[str] = None) -> Dict[str, List[str]]:
    feature_sets: Dict[str, List[str]] = {}

    candidates = [
        ("redundancy-pruned", REDUNDANCY_FEATURES_FILE),
        ("w1", W1_FEATURES_FILE),
    ]
    for name, path in candidates:
        feats = load_feature_list_csv(path)
        if feats:
            feature_sets[name] = feats
            log(f"Loaded {name}: {len(feats)} features")
        else:
            log(f"WARN: {name} missing/empty at {path}")

    # Load hboot-validated (Hierarchical Bootstrap run on the redundancy-pruned features)
    HBOOT_REDUNDANCY_DIR = os.path.join(STEW_ROOT, "runs", "biomarker_validation", "outputs", "redundancy")
    hboot_file = latest_hboot_file(HBOOT_REDUNDANCY_DIR, "redundancy", hboot_w1_path)
    hboot_feats = load_feature_list_csv(hboot_file) if hboot_file else []
    if hboot_feats:
        feature_sets["hboot-validated"] = hboot_feats
        log(f"Loaded hboot-validated: {len(hboot_feats)} features")
    else:
        log("WARN: hboot-validated missing/empty")

    return feature_sets


def prepare_wide_features(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Convert narrow (epoch × channel) format to wide (one row per epoch)."""
    df = df.copy().reset_index(drop=True)
    df["condition"] = df["condition"].astype(str).str.strip().str.lower()

    if "channel" in df.columns:
        if "unique_id" not in df.columns:
            if "file" not in df.columns or "epoch_idx" not in df.columns:
                raise ValueError("Need unique_id or file+epoch_idx to pivot narrow table.")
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
        return feat_df.reset_index(drop=True), meta_df.reset_index(drop=True)

    meta_df = df[[c for c in META_COLS if c in df.columns]].copy().reset_index(drop=True)
    feat_df = df.select_dtypes(include=[np.number]).copy()
    feat_df = feat_df.drop(columns=[c for c in feat_df.columns if c in META_COLS], errors="ignore")
    return feat_df.reset_index(drop=True), meta_df.reset_index(drop=True)


@dataclass
class BaselineStats:
    mean: pd.Series
    std: pd.Series


class SubjectRobustScaler:
    """Per-subject baseline normalization.

    TRAIN subjects use their own 'lo' baseline when available.
    Unseen subjects fall back to TRAIN-global 'lo' baseline stats.
    """

    def __init__(self):
        self._means: Dict[object, pd.Series] = {}
        self._stds: Dict[object, pd.Series] = {}
        self._glob_mean: Optional[pd.Series] = None
        self._glob_std: Optional[pd.Series] = None
        self.feat_cols: Optional[List[str]] = None

    def fit(self, X_df: pd.DataFrame) -> "SubjectRobustScaler":
        self.feat_cols = [c for c in X_df.columns if c not in ("subject", "condition", "task")]
        baseline_df = X_df[X_df["condition"] == "lo"]
        if baseline_df.empty:
            log("[SCALE-WARN] No 'lo' condition found in training set. Falling back to full training data.")
            baseline_df = X_df

        self._glob_mean = baseline_df[self.feat_cols].mean()
        self._glob_std = baseline_df[self.feat_cols].std(ddof=1).replace(0, 1.0)

        for s in X_df["subject"].unique():
            sub_base = X_df[(X_df["subject"] == s) & (X_df["condition"] == "lo")][self.feat_cols]
            if sub_base.empty:
                sub_base = X_df[X_df["subject"] == s][self.feat_cols]
            self._means[s] = sub_base.mean()
            self._stds[s] = sub_base.std(ddof=1).replace(0, 1.0)
        return self

    def transform(self, X_df: pd.DataFrame) -> pd.DataFrame:
        if self.feat_cols is None or self._glob_mean is None or self._glob_std is None:
            raise RuntimeError("SubjectRobustScaler must be fit before transform.")

        out = X_df.copy().reset_index(drop=True)
        for s in out["subject"].unique():
            mask = out["subject"] == s
            mu = self._means.get(s, self._glob_mean)
            sigma = self._stds.get(s, self._glob_std)
            out.loc[mask, self.feat_cols] = (out.loc[mask, self.feat_cols] - mu) / sigma
        out[self.feat_cols] = out[self.feat_cols].replace([np.inf, -np.inf], np.nan).fillna(0.0)
        return out

    def fit_transform(self, X_df: pd.DataFrame) -> pd.DataFrame:
        return self.fit(X_df).transform(X_df)


def plot_confusion_matrix(cm: np.ndarray, labels: Sequence[str], path: str, title: str) -> None:
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.imshow(cm, cmap=plt.cm.Blues)
    ticks = np.arange(len(labels))
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels(labels, rotation=45)
    ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    thresh = cm.max() / 2 if cm.max() > 0 else 0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, int(cm[i, j]), ha="center", va="center", color="white" if cm[i, j] > thresh else "black")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def predict_scores(model, X: np.ndarray) -> np.ndarray:
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X)
        if proba.ndim == 2 and proba.shape[1] >= 2:
            return proba[:, 1]
    if hasattr(model, "decision_function"):
        return np.asarray(model.decision_function(X), dtype=float)
    return np.asarray(model.predict(X), dtype=float)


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


def is_fold_completed(out_dir: str, fold_i: int, test_subj: int, zip_folds: bool) -> bool:
    folds_dir = os.path.join(out_dir, "folds")
    zips_dir = os.path.join(out_dir, "zips")
    fold_base = os.path.join(folds_dir, f"fold_{fold_i:02d}_subj_{test_subj}")
    marker = os.path.join(fold_base, "fold_complete.json")
    zip_path = os.path.join(zips_dir, f"fold_{fold_i:02d}_subj_{test_subj}.zip")
    if zip_folds and os.path.exists(zip_path):
        return True
    return os.path.exists(marker)


def process_single_fold(
    fold_i: int,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    df: pd.DataFrame,
    out_dir: str,
    feature_sets: Dict[str, List[str]],
    zip_folds: bool = True,
    keep_folds: bool = False,
) -> Tuple[int, List[dict]]:
    summary: List[dict] = []
    t0 = time.time()

    train_df = df.iloc[train_idx].reset_index(drop=True)
    test_df = df.iloc[test_idx].reset_index(drop=True)
    test_subj = int(test_df["subject"].iloc[0])

    folds_dir = os.path.join(out_dir, "folds")
    zips_dir = os.path.join(out_dir, "zips")
    fold_dir = os.path.join(folds_dir, f"fold_{fold_i:02d}_subj_{test_subj}")

    if os.path.isdir(fold_dir):
        shutil.rmtree(fold_dir)
    os.makedirs(fold_dir, exist_ok=True)

    log(f"\n{'='*60}")
    log(f"Fold {fold_i:02d} | test_subject={test_subj} | train_subjects={train_df['subject'].nunique()}")

    train_feat, train_meta = prepare_wide_features(train_df)
    test_feat, test_meta = prepare_wide_features(test_df)
    meta_keep = [c for c in ["subject", "condition", "task"] if c in train_meta.columns]

    train_wide = train_meta[meta_keep].copy()
    for c in train_feat.columns:
        train_wide[c] = train_feat[c].values

    test_wide = test_meta[meta_keep].copy()
    for c in test_feat.columns:
        if c in test_feat.columns:
            test_wide[c] = test_feat[c].values

    for fs_name, preset_feats in feature_sets.items():
        feats = [f for f in preset_feats if f in train_wide.columns and f in test_wide.columns]
        if len(feats) < 3:
            log(f"  [{fs_name}] Too few usable features ({len(feats)}) — skip.")
            continue

        strat_dir = os.path.join(fold_dir, safe_dirname(fs_name))
        os.makedirs(strat_dir, exist_ok=True)
        pd.Series(feats).to_csv(os.path.join(strat_dir, "selected_features.csv"), index=False)

        train_sel = train_wide[meta_keep + feats].copy()
        test_sel = test_wide[meta_keep + feats].copy()

        scaler = SubjectRobustScaler().fit(train_sel)
        train_norm = scaler.transform(train_sel)
        test_norm = scaler.transform(test_sel)

        y_train = train_norm["condition"].map(LABEL_MAP).astype(int).values
        y_test = test_norm["condition"].map(LABEL_MAP).astype(int).values
        X_train = train_norm[feats].to_numpy(dtype=float)
        X_test = test_norm[feats].to_numpy(dtype=float)

        col_mu = np.nanmean(X_train, axis=0)
        col_mu = np.where(np.isnan(col_mu), 0.0, col_mu)
        X_train = np.where(np.isnan(X_train), col_mu[np.newaxis, :], X_train)
        X_test = np.where(np.isnan(X_test), col_mu[np.newaxis, :], X_test)

        if len(np.unique(y_train)) < 2:
            log(f"  [{fs_name}] Single-class train fold — skip.")
            continue

        idx_hi = np.where(y_train == 1)[0]
        idx_lo = np.where(y_train == 0)[0]
        n_min = min(len(idx_hi), len(idx_lo))
        if n_min < 5:
            log(f"  [{fs_name}] Too few balanced samples (n={n_min}) — skip.")
            continue

        rng = np.random.default_rng(RANDOM_SEED + fold_i)
        sel_hi = rng.choice(idx_hi, n_min, replace=False)
        sel_lo = rng.choice(idx_lo, n_min, replace=False)
        sel_idx = np.concatenate([sel_hi, sel_lo])
        rng.shuffle(sel_idx)
        X_train_b = X_train[sel_idx]
        y_train_b = y_train[sel_idx]

        log(f"  [{fs_name}] Balanced train shape: {X_train_b.shape}")

        ss = StandardScaler().fit(X_train_b)

        for model_name, clf in ALGORITHMS:
            try:
                t_m0 = time.time()
                m = clone(clf)
                if model_name in NEEDS_STANDARD_SCALER:
                    Xtr = ss.transform(X_train_b)
                    Xte = ss.transform(X_test)
                else:
                    Xtr = X_train_b
                    Xte = X_test

                m.fit(Xtr, y_train_b)
                y_pred = m.predict(Xte)
                ba = balanced_accuracy_score(y_test, y_pred)

                auc = np.nan
                try:
                    scores = predict_scores(m, Xte)
                    auc = roc_auc_score(y_test, scores)
                except Exception:
                    pass

                cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
                plot_confusion_matrix(cm, ["lo", "hi"], os.path.join(strat_dir, f"cm_{model_name}.png"), f"{fs_name} | {model_name}")
                joblib.dump(m, os.path.join(strat_dir, f"model_{model_name}.joblib"))

                summary.append(
                    {
                        "fold": fold_i,
                        "test_subject": test_subj,
                        "feature_set": fs_name,
                        "n_features": len(feats),
                        "model": model_name,
                        "balanced_acc": round(float(ba), 4),
                        "auc": round(float(auc), 4) if np.isfinite(auc) else np.nan,
                        "n_train": int(len(Xtr)),
                        "n_test": int(len(Xte)),
                    }
                )
                t_m1 = time.time()
                log(f"  [{fs_name}] {model_name:<8} BA={ba:.3f}" + (f" AUC={auc:.3f}" if np.isfinite(auc) else "") + f" ({t_m1 - t_m0:.1f}s)")
            except Exception as e:
                log(f"  [{fs_name}] {model_name} ERROR: {e}")

    elapsed = time.time() - t0
    log(f"Fold {fold_i} done in {elapsed:.1f}s")

    with open(os.path.join(fold_dir, "fold_complete.json"), "w", encoding="utf-8") as fh:
        json.dump({
            "fold": int(fold_i),
            "test_subject": test_subj,
            "n_results": int(len(summary)),
            "results": summary
        }, fh, indent=2)

    if zip_folds:
        ensure_dir(zips_dir)
        zip_base = os.path.join(zips_dir, f"fold_{fold_i:02d}_subj_{test_subj}")
        zip_path = shutil.make_archive(zip_base, "zip", fold_dir)
        log(f"  Zipped -> {zip_path}")
        if not keep_folds:
            shutil.rmtree(fold_dir)

    return fold_i, summary


def train_loso(
    df: pd.DataFrame,
    out_dir: str,
    zip_folds: bool = True,
    keep_folds: bool = False,
    hboot_w1_path: Optional[str] = None,
    include_all_features: bool = False,
    resume: bool = False,
    features_path: str = DEFAULT_FEATURES,
) -> None:
    ensure_dir(out_dir)
    init_file_logger(out_dir)

    feature_sets = load_precomputed_feature_sets(hboot_w1_path=hboot_w1_path)

    if include_all_features:
        feat_df, _ = prepare_wide_features(df)
        all_feats = [c for c in feat_df.columns if c not in ("subject", "condition", "task")]
        all_feats = [c for c in all_feats if not any(k in c.lower() for k in ("riem", "cov", "riem__"))]
        if all_feats:
            feature_sets["all-features"] = all_feats
            log(f"Loaded all-features baseline: {len(all_feats)} features")

    if not feature_sets:
        raise RuntimeError("No feature sets loaded. Check feature CSV paths.")

    outputs_dir = os.path.join(out_dir, "outputs")
    ensure_dir(outputs_dir)

    # Save feature set inventory CSV
    inventory = []
    for fs_name, preset_feats in feature_sets.items():
        inventory.append({"feature_set": fs_name, "count": len(preset_feats)})
    pd.DataFrame(inventory).to_csv(os.path.join(outputs_dir, "feature_set_inventory.csv"), index=False)
    log(f"Saved feature set inventory -> {os.path.join(outputs_dir, 'feature_set_inventory.csv')}")

    log("=" * 60)
    log(f"LOSO subjects: {df['subject'].nunique()} | subjects={sorted(df['subject'].unique())}")
    log(f"hi rows={(df['condition']=='hi').sum()} | lo rows={(df['condition']=='lo').sum()}")
    log("=" * 60)

    logo = LeaveOneGroupOut()
    groups = df["subject"]
    splits = [(fold_i, train_idx, test_idx) for fold_i, (train_idx, test_idx) in enumerate(logo.split(df, groups=groups))]

    if resume:
        pending = []
        skipped = 0
        for fold_i, train_idx, test_idx in splits:
            test_subj = int(df.iloc[test_idx]["subject"].iloc[0])
            if is_fold_completed(out_dir, fold_i, test_subj, zip_folds=zip_folds):
                skipped += 1
                continue
            pending.append((fold_i, train_idx, test_idx))
        splits = pending
        log(f"Resume mode: skipped {skipped} completed folds; pending folds={len(splits)}")

    if not splits:
        log("No pending folds to run.")
        return

    fold_results = []
    for fold_i, train_idx, test_idx in splits:
        test_subj = int(df.iloc[test_idx]["subject"].iloc[0])
        try:
            fold_results.append(
                process_single_fold(
                    fold_i=fold_i,
                    train_idx=train_idx,
                    test_idx=test_idx,
                    df=df,
                    out_dir=out_dir,
                    feature_sets=feature_sets,
                    zip_folds=zip_folds,
                    keep_folds=keep_folds,
                )
            )
        except Exception as e:
            log(f"Fold {fold_i:02d} (subject {test_subj}) FAILED: {e}")
            folds_dir = os.path.join(out_dir, "folds")
            err_dir = os.path.join(folds_dir, f"fold_{fold_i:02d}_subj_{test_subj}")
            os.makedirs(err_dir, exist_ok=True)
            with open(os.path.join(err_dir, "fold_error.json"), "w", encoding="utf-8") as fh:
                json.dump({
                    "fold": int(fold_i),
                    "test_subject": int(test_subj),
                    "error": str(e),
                    "traceback": traceback.format_exc()
                }, fh, indent=2)

    summary: List[dict] = []
    
    # If resuming, load existing results first
    if resume:
        summary_path = os.path.join(outputs_dir, "loso_summary.csv")
        if os.path.exists(summary_path):
            try:
                old_df = pd.read_csv(summary_path)
                # Filter out any folds that we are about to re-run
                current_folds = [f[0] for f in splits]
                old_df = old_df[~old_df["fold"].isin(current_folds)]
                summary.extend(old_df.to_dict(orient="records"))
                log(f"Loaded {len(old_df)} existing results from {summary_path}")
            except Exception as e:
                log(f"Warning: Could not load existing summary for merge: {e}")

    for _, fold_summary in sorted(fold_results, key=lambda x: x[0]):
        summary.extend(fold_summary)

    if not summary:
        log("No results collected.")
        return

    summary_df = pd.DataFrame(summary).sort_values(["fold", "test_subject", "feature_set", "model"]).reset_index(drop=True)
    summary_path = os.path.join(outputs_dir, "loso_summary.csv")
    summary_df.to_csv(summary_path, index=False)
    log(f"Saved master summary -> {summary_path}")

    agg = (
        summary_df.groupby(["feature_set", "model"], as_index=False)["balanced_acc"]
        .agg(mean="mean", std="std", n="count")
        .sort_values("mean", ascending=False)
    )
    agg_path = os.path.join(outputs_dir, "loso_aggregate.csv")
    agg.to_csv(agg_path, index=False)
    log(f"Saved aggregate metrics -> {agg_path}")

    try:
        sns.set_theme(style="whitegrid", context="paper")
        fig, ax = plt.subplots(figsize=(8, 5), dpi=300)
        
        # Cohesive scientific palette matching the 4 selected models (LDA, LogRegL1, RF, LightGBM)
        colors = ["#2b5c8f", "#d95f02", "#7570b3", "#e7298a"]
        sns.boxplot(
            data=summary_df, 
            x="feature_set", 
            y="balanced_acc", 
            hue="model", 
            ax=ax, 
            palette=colors,
            width=0.6,
            fliersize=0,
            boxprops=dict(alpha=0.85)
        )
        # Add slight jittered strip plot overlay for raw fold distributions
        sns.stripplot(
            data=summary_df, 
            x="feature_set", 
            y="balanced_acc", 
            hue="model", 
            ax=ax, 
            palette=colors,
            alpha=0.3, 
            dodge=True, 
            jitter=0.1, 
            size=3,
            legend=False
        )
        
        ax.axhline(0.5, ls="--", color="gray", lw=1.2, label="Chance Level (0.50)")
        ax.set_ylim(0.35, 1.05)
        ax.set_ylabel("Balanced Accuracy", fontsize=11, fontweight="bold")
        ax.set_xlabel("Feature Set", fontsize=11, fontweight="bold")
        ax.set_title("STEW Standard LOSO Classification — Fixed Feature Sets", fontsize=12, fontweight="bold", pad=12)
        ax.legend(title="Classifier Model", bbox_to_anchor=(1.02, 1), loc="upper left", frameon=True)
        
        plt.tight_layout()
        boxplot_path = os.path.join(outputs_dir, "loso_summary_boxplot.png")
        plt.savefig(boxplot_path, dpi=300)
        plt.close(fig)
        log(f"Saved publication-quality boxplot visualization -> {boxplot_path}")
    except Exception as e:
        log(f"Plot error: {e}")

    log(f"Overall mean BA: {summary_df['balanced_acc'].mean():.4f} ± {summary_df['balanced_acc'].std():.4f}")

    # ── Manifest Generation ──────────────────────────────────────────
    manifest = {
        "script": "stew_standard_loso_classification.py",
        "script_path": os.path.abspath(__file__),
        "created_at_utc": datetime.utcnow().isoformat(),
        "inputs": {
            "features_path": features_path,
            "redundancy_features_path": REDUNDANCY_FEATURES_FILE,
            "w1_features_path": W1_FEATURES_FILE,
            "hboot_w1_dir": HBOOT_W1_DIR,
        },
        "outputs": {
            "out_dir": out_dir,
            "outputs_dir": outputs_dir,
            "summary_csv": summary_path,
            "aggregate_csv": agg_path,
            "boxplot_png": os.path.join(outputs_dir, "loso_summary_boxplot.png") if 'boxplot_path' in locals() else None,
            "feature_set_inventory_csv": os.path.join(outputs_dir, "feature_set_inventory.csv"),
        },
        "parameters": {
            "zip_folds": zip_folds,
            "keep_folds": keep_folds,
            "include_all_features": include_all_features,
            "resume": resume,
        },
        "counts": {
            "subject_count": int(df["subject"].nunique()),
            "total_folds": int(df["subject"].nunique()),
            "loaded_feature_sets": {k: len(v) for k, v in feature_sets.items()},
        }
    }

    manifests_dir = os.path.join(out_dir, "manifests")
    ensure_dir(manifests_dir)
    manifest_path = os.path.join(manifests_dir, "manifest_standard_loso.json")
    with open(manifest_path, "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)
    log(f"Saved run manifest -> {manifest_path}")

    # Save a latest shortcut in registry/latest
    latest_manifest = os.path.join(STEW_ROOT, "registry", "latest", "standard_loso_manifest.json")
    ensure_dir(os.path.dirname(latest_manifest))
    with open(latest_manifest, "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)
    log(f"Saved registry latest pointer -> {latest_manifest}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="STEW standard LOSO classification using precomputed feature sets.")
    parser.add_argument("--features", default=DEFAULT_FEATURES, help="Path to stew_features_enhanced.parquet/csv")
    parser.add_argument("--out", default=DEFAULT_OUT_DIR, help="Output directory")
    parser.add_argument("--no-zip", dest="zip_folds", action="store_false", default=True, help="Do not zip fold folders")
    parser.add_argument("--keep-folds", action="store_true", default=False, help="Keep fold folders after zipping")
    parser.add_argument("--hboot-w1-path", default=None, help="Optional explicit path to hboot-w1 CSV")
    parser.add_argument("--resume", action="store_true", default=False, help="Resume from incomplete folds")
    parser.add_argument("--include-all-features", action="store_true", default=False, help="Add full-feature baseline as a benchmark set")
    parser.add_argument("--exclude-subjects", type=str, default="", help="Comma-separated subject IDs to exclude")
    args = parser.parse_args()

    exclude_subjects = []
    if args.exclude_subjects.strip():
        exclude_subjects = [int(x) for x in args.exclude_subjects.split(",") if x.strip()]

    df = load_features(args.features, exclude_subjects=exclude_subjects)
    train_loso(
        df=df,
        out_dir=args.out,
        zip_folds=args.zip_folds,
        keep_folds=args.keep_folds,
        hboot_w1_path=args.hboot_w1_path,
        include_all_features=bool(args.include_all_features),
        resume=bool(args.resume),
        features_path=args.features,
    )

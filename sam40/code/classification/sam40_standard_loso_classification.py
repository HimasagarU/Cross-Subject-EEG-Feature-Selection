"""
sam40_standard_loso_classification.py
============================
Standard LOSO classification on SAM40 using SAM40-native precomputed feature sets.

Feature sets loaded:
- redundancy-pruned (SAM40 stage 3)
- w1 (SAM40 stage 4)
- hboot-w1 (SAM40 stage 5)
- w1 union hboot-w1
- w1 intersection hboot-w1

This script does not run feature selection inside folds.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
os.environ["LOKY_MAX_CPU_COUNT"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import shutil
import time
import warnings
from datetime import datetime

import joblib
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.base import clone
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import AdaBoostClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, roc_auc_score
from sklearn.model_selection import LeaveOneGroupOut, GroupKFold, GridSearchCV
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from lightgbm import LGBMClassifier

matplotlib.use("Agg")
warnings.filterwarnings("ignore")

_CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_ROOT = os.path.abspath(os.path.join(_CURRENT_DIR, "..", ".."))
REPO_ROOT = os.path.abspath(os.path.join(DATASET_ROOT, ".."))

RANDOM_SEED = 42

META_COLS = [
    "unique_id",
    "file",
    "task",
    "subject",
    "condition",
    "target",
    "trial",
    "epoch_idx",
    "channel",
    "rating",
    "rating_rest",
    "rating_test",
]

DEFAULT_FEATURES = os.path.join(DATASET_ROOT, "runs", "feature_extraction", "outputs", "sam40_features_enhanced.parquet")
DEFAULT_OUT_DIR = os.path.join(DATASET_ROOT, "runs", "loso_standard", "outputs")

REDUNDANCY_FEATURES_FILE = os.path.join(DATASET_ROOT, "runs", "redundancy", "outputs", "selected_features_redundancy_pruned.csv")
W1_FEATURES_FILE = os.path.join(DATASET_ROOT, "runs", "wasserstein", "outputs", "selected_features_w1.csv")
HBOOT_W1_DIR = os.path.join(DATASET_ROOT, "runs", "biomarker_validation", "outputs", "w1")

ALGORITHMS = [
    ("LDA", LinearDiscriminantAnalysis()),
    ("LogRegL1", LogisticRegression(penalty="l1", solver="liblinear", class_weight="balanced", random_state=RANDOM_SEED, max_iter=2000)),
    ("RF", RandomForestClassifier(n_estimators=200, random_state=RANDOM_SEED, n_jobs=1)),
    ("LightGBM", LGBMClassifier(random_state=RANDOM_SEED, verbosity=-1, n_jobs=1)),
]

NEEDS_STANDARD_SCALER = {"LogRegL1", "LDA"}
LABEL_MAP = {"hi": 1, "lo": 0}


def log(msg: str) -> None:
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


def resolve_cli_path(path: str | None) -> str | None:
    if path is None:
        return None
    if os.path.isabs(path):
        return path
    return os.path.normpath(os.path.join(REPO_ROOT, path))


def load_features(path: str) -> pd.DataFrame:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Features file not found: {path}")
    df = pd.read_parquet(path) if path.endswith(".parquet") else pd.read_csv(path)
    if "condition" not in df.columns or "subject" not in df.columns:
        raise ValueError("Input features must include condition and subject columns.")
    df = df.copy()
    df["condition"] = df["condition"].astype(str).str.strip().str.lower()
    if "target" not in df.columns:
        df["target"] = (df["condition"] == "hi").astype(int)
    return df


def load_feature_list_csv(path: str) -> list[str]:
    if not path or not os.path.exists(path):
        return []
    fdf = pd.read_csv(path)
    if fdf.empty:
        return []
    col = "feature" if "feature" in fdf.columns else fdf.columns[0]
    return fdf[col].dropna().astype(str).tolist()


def latest_hboot_file(base_dir: str, tag: str, override_path: str | None = None) -> str | None:
    if override_path:
        override_path = resolve_cli_path(override_path)
        return override_path if (override_path and os.path.exists(override_path)) else None
    pattern = os.path.join(base_dir, f"final_selected_features_{tag}_hboot_*.csv")
    matches = glob.glob(pattern)
    if not matches:
        return None
    return max(matches, key=os.path.getmtime)


def safe_set_dirname(set_name: str) -> str:
    return set_name.replace(" ", "_").replace("/", "_")


def load_precomputed_feature_sets(feature_cols: list[str], hboot_w1_path: str | None = None, w1_limit: int = 100) -> dict[str, list[str]]:
    feature_sets: dict[str, list[str]] = {}
    feat_col_set = set(feature_cols)

    # Load redundancy-pruned
    red_feats = load_feature_list_csv(REDUNDANCY_FEATURES_FILE)
    red_valid = [f for f in red_feats if f in feat_col_set]
    if red_valid:
        feature_sets["redundancy-pruned"] = red_valid
        log(f"Loaded set 'redundancy-pruned': {len(red_valid)} features")
    else:
        log(f"WARN: Missing/empty set 'redundancy-pruned' at {REDUNDANCY_FEATURES_FILE}")

    # Load W1 with cap
    w1_path = W1_FEATURES_FILE
    if os.path.exists(w1_path):
        w1_df = pd.read_csv(w1_path)
        col = "feature" if "feature" in w1_df.columns else w1_df.columns[0]
        # Sort by delta_shift (descending) if available, then take top-N
        if "delta_shift" in w1_df.columns:
            w1_df = w1_df.sort_values("delta_shift", ascending=False)
        w1_all = w1_df[col].dropna().astype(str).tolist()
        w1_valid = [f for f in w1_all if f in feat_col_set]
        if w1_limit and len(w1_valid) > w1_limit:
            log(f"W1 has {len(w1_valid)} features, capping to top {w1_limit} by delta_shift")
            w1_valid = w1_valid[:w1_limit]
        if w1_valid:
            feature_sets["w1"] = w1_valid
            log(f"Loaded set 'w1': {len(w1_valid)} features")
        else:
            log(f"WARN: Missing/empty set 'w1' at {w1_path}")
    else:
        log(f"WARN: W1 file not found at {w1_path}")

    # Load hboot-validated (Hierarchical Bootstrap run on the redundancy-pruned features)
    HBOOT_REDUNDANCY_DIR = os.path.join(DATASET_ROOT, "runs", "biomarker_validation", "outputs", "redundancy")
    hboot_file = latest_hboot_file(HBOOT_REDUNDANCY_DIR, "redundancy", hboot_w1_path)
    hboot_feats = load_feature_list_csv(hboot_file) if hboot_file else []
    hboot_valid = [f for f in hboot_feats if f in feat_col_set]
    if hboot_valid:
        feature_sets["hboot-validated"] = hboot_valid
        log(f"Loaded set 'hboot-validated': {len(hboot_valid)} features")
    else:
        log("WARN: Missing/empty set 'hboot-validated'")

    return feature_sets


def prepare_wide_features(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    meta_present = [c for c in META_COLS if c in df.columns and c != "channel"]

    if "channel" in df.columns:
        if "unique_id" not in df.columns:
            df = df.copy()
            if "file" in df.columns and "epoch_idx" in df.columns:
                df["unique_id"] = df["file"].astype(str) + "_" + df["epoch_idx"].astype(str)
                meta_present = list(set(meta_present + ["unique_id"]))
            else:
                raise ValueError("Cannot pivot narrow data without unique_id or file+epoch_idx.")

        num_cols = [c for c in df.select_dtypes(include=[np.number]).columns if c not in META_COLS]
        pv = df.set_index(meta_present + ["channel"])[num_cols].unstack("channel")
        pv.columns = [f"{ch}_{feat}" for feat, ch in pv.columns]
        pv = pv.reset_index()

        meta_df = pv[[c for c in pv.columns if c in META_COLS]].reset_index(drop=True)
        feat_df = pv.drop(columns=[c for c in pv.columns if c in META_COLS], errors="ignore")
        feat_df = feat_df.select_dtypes(include=[np.number]).reset_index(drop=True)
    else:
        meta_df = df[[c for c in df.columns if c in META_COLS]].reset_index(drop=True)
        feat_df = (
            df.drop(columns=[c for c in df.columns if c in META_COLS], errors="ignore")
            .select_dtypes(include=[np.number])
            .reset_index(drop=True)
        )

    keep = [c for c in feat_df.columns if not any(kw in c.lower() for kw in ("riem", "cov", "riem__"))]
    feat_df = feat_df[keep]
    return feat_df.reset_index(drop=True), meta_df.reset_index(drop=True)


class SubjectRobustScaler:
    def __init__(self):
        self._means = {}
        self._stds = {}
        self._glob_mean = None
        self._glob_std = None
        self.feat_cols: list[str] = []

    def fit(self, X_df: pd.DataFrame) -> "SubjectRobustScaler":
        self.feat_cols = [c for c in X_df.columns if c not in META_COLS and c != "target"]

        baseline_df = X_df[X_df["condition"] == "lo"]
        if baseline_df.empty:
            baseline_df = X_df

        self._glob_mean = baseline_df[self.feat_cols].mean()
        self._glob_std = baseline_df[self.feat_cols].std(ddof=1).replace(0, 1.0)

        for subj in X_df["subject"].dropna().unique():
            sub_base = X_df[(X_df["subject"] == subj) & (X_df["condition"] == "lo")][self.feat_cols]
            if sub_base.empty:
                sub_base = X_df[X_df["subject"] == subj][self.feat_cols]
            self._means[subj] = sub_base.mean()
            self._stds[subj] = sub_base.std(ddof=1).replace(0, 1.0)

        return self

    def transform(self, X_df: pd.DataFrame) -> pd.DataFrame:
        out = X_df.copy()
        for subj in out["subject"].dropna().unique():
            mask = out["subject"] == subj
            mu = self._means.get(subj, self._glob_mean)
            sigma = self._stds.get(subj, self._glob_std)
            out.loc[mask, self.feat_cols] = (out.loc[mask, self.feat_cols] - mu) / sigma

        out = out.replace([np.inf, -np.inf], np.nan).fillna(0.0)
        return out


def plot_cm(cm: np.ndarray, labels: list[str], path: str, title: str) -> None:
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


def process_single_fold(
    fold_i: int,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    df: pd.DataFrame,
    out_dir: str,
    feature_sets: dict[str, list[str]],
    zip_folds: bool,
    keep_folds: bool,
    tune: bool = False,
) -> tuple[int, list[dict]]:
    summary: list[dict] = []
    t0 = time.time()

    train_df = df.iloc[train_idx].reset_index(drop=True)
    test_df = df.iloc[test_idx].reset_index(drop=True)
    test_subj = int(test_df["subject"].iloc[0])
    
    # Reroute folds to ../folds/ and zips to ../zips/
    run_root = os.path.dirname(out_dir) # typically sam40/runs/loso_standard
    folds_dir = os.path.join(run_root, "folds")
    zips_dir = os.path.join(run_root, "zips")
    os.makedirs(folds_dir, exist_ok=True)
    os.makedirs(zips_dir, exist_ok=True)
    
    fold_dir = os.path.join(folds_dir, f"fold_{fold_i:02d}_subj_{test_subj}")

    if os.path.isdir(fold_dir):
        shutil.rmtree(fold_dir)
    os.makedirs(fold_dir, exist_ok=True)

    log(f"Fold {fold_i:02d} | test_subject={test_subj} | Tune={tune}")

    # Scale using SubjectRobustScaler
    scaler = SubjectRobustScaler().fit(train_df)
    train_scaled = scaler.transform(train_df)
    test_scaled = scaler.transform(test_df)

    # Balance classes by undersampling train_scaled
    counts = train_scaled["target"].value_counts()
    minority = counts.min()
    rng = np.random.default_rng(RANDOM_SEED + fold_i)
    idx_parts = []
    for cls in sorted(counts.index.tolist()):
        cls_idx = train_scaled[train_scaled["target"] == cls].index.to_numpy()
        if len(cls_idx) > minority:
            cls_idx = rng.choice(cls_idx, size=minority, replace=False)
        idx_parts.append(cls_idx)
    bal_idx = np.concatenate(idx_parts)
    rng.shuffle(bal_idx)
    train_bal = train_scaled.loc[bal_idx].reset_index(drop=True)

    for fs_name, preset_feats in feature_sets.items():
        feats = [f for f in preset_feats if f in train_bal.columns]
        if len(feats) < 3:
            continue

        strat_dir = os.path.join(fold_dir, safe_set_dirname(fs_name))
        os.makedirs(strat_dir, exist_ok=True)
        pd.Series(feats, name="feature").to_csv(os.path.join(strat_dir, "selected_features.csv"), index=False)

        Xtr_bal = train_bal[feats].copy()
        ytr_bal = train_bal["target"].copy()
        sub_bal = train_bal["subject"].copy()

        Xte = test_scaled[feats].copy()
        yte = test_scaled["target"].copy()

        for model_name, base_clf in ALGORITHMS:
            try:
                # 1. Scale standard scaled models
                if model_name in NEEDS_STANDARD_SCALER:
                    std_scaler = StandardScaler()
                    Xtr_train = std_scaler.fit_transform(Xtr_bal)
                    Xte_test = std_scaler.transform(Xte)
                    joblib.dump(std_scaler, os.path.join(strat_dir, f"scaler_{model_name}.joblib"))
                else:
                    Xtr_train = Xtr_bal.to_numpy()
                    Xte_test = Xte.to_numpy()

                # Ensure C-contiguous float64 memory layout to prevent OpenBLAS striding/GEMM segfaults on Windows
                Xtr_train = np.ascontiguousarray(Xtr_train, dtype=float)
                Xte_test = np.ascontiguousarray(Xte_test, dtype=float)

                # 2. Hyperparameter tuning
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
                    grid.fit(Xtr_train, ytr_bal, groups=sub_bal)
                    clf = grid.best_estimator_
                    best_params = grid.best_params_
                else:
                    best_params = {}
                    clf = clone(base_clf)
                    clf.fit(Xtr_train, ytr_bal)

                # 3. Decision threshold tuning
                train_scores = predict_scores(clf, Xtr_train)
                if tune:
                    threshold_grid = [0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7]
                    best_thresh = 0.5
                    best_train_acc = -1.0
                    for th in threshold_grid:
                        train_preds = (train_scores >= th).astype(int)
                        train_acc = balanced_accuracy_score(ytr_bal, train_preds)
                        if train_acc > best_train_acc:
                            best_train_acc = train_acc
                            best_thresh = th
                else:
                    best_thresh = 0.5

                joblib.dump(clf, os.path.join(strat_dir, f"model_{model_name}.joblib"))

                # 4. Evaluate on test fold
                test_scores = predict_scores(clf, Xte_test)
                preds = (test_scores >= best_thresh).astype(int)

                ba = balanced_accuracy_score(yte, preds)
                try:
                    if len(np.unique(yte)) > 1:
                        auc_val = float(roc_auc_score(yte, test_scores))
                    else:
                        auc_val = 0.5
                except Exception:
                    auc_val = 0.5

                cm = confusion_matrix(yte, preds, labels=[0, 1])
                plot_cm(cm, ["lo", "hi"], os.path.join(strat_dir, f"cm_{model_name}.png"), f"{fs_name} | {model_name}")

                summary.append(
                    {
                        "fold": fold_i,
                        "test_subject": test_subj,
                        "feature_set": fs_name,
                        "n_features": len(feats),
                        "model": model_name,
                        "balanced_acc": round(float(ba), 4),
                        "auc": round(float(auc_val), 4),
                        "n_train": int(len(Xtr_train)),
                        "n_test": int(len(Xte_test)),
                        "best_params": json.dumps(best_params),
                        "best_threshold": float(best_thresh),
                    }
                )
            except Exception as exc:
                log(f"[{fs_name}] {model_name} failed: {exc}")

    with open(os.path.join(fold_dir, "fold_complete.json"), "w", encoding="utf-8") as fh:
        json.dump({
            "fold": int(fold_i),
            "test_subject": int(test_subj),
            "n_results": len(summary),
            "results": summary
        }, fh, indent=2)

    if zip_folds:
        zip_target = os.path.join(zips_dir, os.path.basename(fold_dir))
        zip_path = shutil.make_archive(zip_target, "zip", fold_dir)
        log(f"Fold {fold_i:02d} zipped to {zip_path}")
        if not keep_folds:
            shutil.rmtree(fold_dir)

    log(f"Fold {fold_i:02d} done in {time.time() - t0:.1f}s")
    return fold_i, summary


def is_fold_completed(out_dir: str, fold_i: int, test_subj: int, zip_folds: bool) -> bool:
    run_root = os.path.dirname(out_dir)
    folds_dir = os.path.join(run_root, "folds")
    zips_dir = os.path.join(run_root, "zips")
    
    fold_base = os.path.join(folds_dir, f"fold_{fold_i:02d}_subj_{test_subj}")
    marker = os.path.join(fold_base, "fold_complete.json")
    zip_path = os.path.join(zips_dir, f"fold_{fold_i:02d}_subj_{test_subj}.zip")
    
    if zip_folds and os.path.exists(zip_path):
        return True
    return os.path.exists(marker)


def train_loso(
    df: pd.DataFrame,
    out_dir: str,
    zip_folds: bool,
    keep_folds: bool,
    hboot_w1_path: str | None,
    resume: bool = False,
    task_name: str | None = None,
    w1_limit: int = 100,
    tune: bool = False,
) -> pd.DataFrame | None:
    os.makedirs(out_dir, exist_ok=True)

    # Pivot narrow feature table to wide format once at the start of train_loso
    log("Pivoting feature table to wide format...")
    wide_feats, wide_meta = prepare_wide_features(df)
    df = pd.concat([wide_meta, wide_feats], axis=1)

    feature_sets = load_precomputed_feature_sets(list(wide_feats.columns), hboot_w1_path=hboot_w1_path, w1_limit=w1_limit)
    if not feature_sets:
        log("No feature sets available. Run SAM40 redundancy/W1/hboot stages first.")
        return None

    groups = df["subject"].to_numpy()
    logo = LeaveOneGroupOut()
    all_splits = list(logo.split(df, groups=groups))

    if resume:
        pending = []
        skipped = 0
        for fold_i, (train_idx, test_idx) in enumerate(all_splits):
            test_subj = int(df.iloc[test_idx]["subject"].iloc[0])
            if is_fold_completed(out_dir, fold_i, test_subj, zip_folds=zip_folds):
                skipped += 1
                continue
            pending.append((fold_i, (train_idx, test_idx)))
        splits = pending
        log(f"Resume mode: skipped {skipped} completed folds; pending folds={len(splits)}")
    else:
        splits = [(fold_i, (tr, te)) for fold_i, (tr, te) in enumerate(all_splits)]

    fold_results = []
    for fold_i, (train_idx, test_idx) in splits:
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
                tune=tune,
            )
        )

    all_rows: list[dict] = []
    
    
    summary_filename = "sam40_loso_summary.csv" if not task_name else f"sam40_loso_summary_{task_name}.csv"
    
    # If resuming, load existing results first
    if resume:
        summary_path = os.path.join(out_dir, summary_filename)
        if os.path.exists(summary_path):
            try:
                old_df = pd.read_csv(summary_path)
                # Filter out folds we just processed
                processed_folds = [f[0] for f in splits]
                old_df = old_df[~old_df["fold"].isin(processed_folds)]
                all_rows.extend(old_df.to_dict(orient="records"))
                log(f"Merged {len(old_df)} existing results.")
            except Exception as e:
                log(f"Warning: Could not load existing summary: {e}")

    for _, rows in sorted(fold_results, key=lambda x: x[0]):
        all_rows.extend(rows)

    if not all_rows:
        log("No results collected.")
        return None

    summary_df = pd.DataFrame(all_rows).sort_values(["fold", "test_subject", "feature_set", "model"]).reset_index(drop=True)
    summary_path = os.path.join(out_dir, summary_filename)
    summary_df.to_csv(summary_path, index=False)

    agg = (
        summary_df.groupby(["feature_set", "model"])["balanced_acc"]
        .agg(mean="mean", std="std", n="count")
        .reset_index()
    )
    agg_filename = "sam40_loso_aggregate.csv" if not task_name else f"sam40_loso_aggregate_{task_name}.csv"
    agg_path = os.path.join(out_dir, agg_filename)
    agg.to_csv(agg_path, index=False)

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
        ax.set_title(f"SAM40 Standard LOSO Classification — Fixed Feature Sets{f' ({task_name})' if task_name else ''}", fontsize=12, fontweight="bold", pad=12)
        ax.legend(title="Classifier Model", bbox_to_anchor=(1.02, 1), loc="upper left", frameon=True)
        
        plt.tight_layout()
        plot_filename = "sam40_loso_summary_boxplot.png" if not task_name else f"sam40_loso_summary_boxplot_{task_name}.png"
        plt.savefig(os.path.join(out_dir, plot_filename), dpi=300)
        plt.close(fig)
        log(f"Saved publication-quality boxplot visualization -> {os.path.join(out_dir, plot_filename)}")
    except Exception as exc:
        log(f"Plot error: {exc}")

    log(f"Saved summary: {summary_path}")
    log(f"Saved aggregate: {agg_path}")
    return summary_df


def main() -> None:
    parser = argparse.ArgumentParser(description="SAM40 LOSO classification with precomputed feature sets")
    parser.add_argument("--features", default=DEFAULT_FEATURES, help="Path to sam40_features_enhanced.parquet")
    parser.add_argument("--out", default=DEFAULT_OUT_DIR, help="Output directory")
    parser.add_argument("--no-zip", dest="zip_folds", action="store_false", default=True, help="Do not zip fold folders")
    parser.add_argument("--keep-folds", action="store_true", default=False, help="Keep fold folders after zipping")
    parser.add_argument("--hboot-w1-path", default=None, help="Optional explicit path to hboot-w1 feature CSV")
    parser.add_argument("--resume", action="store_true", default=False, help="Resume from previous incomplete run")
    parser.add_argument("--by-task", action="store_true", default=False, help="Run classification per-task and average")
    parser.add_argument("--w1-limit", type=int, default=100, help="Cap W1 feature set to top-N by delta_shift (default: 100)")
    parser.add_argument("--tune", action="store_true", default=False, help="Tune model hyperparameters and decision thresholds fold-locally")
    args = parser.parse_args()

    features_path = resolve_cli_path(args.features)
    out_dir = resolve_cli_path(args.out)
    if args.tune and args.out == DEFAULT_OUT_DIR:
        out_dir = os.path.join(DATASET_ROOT, "runs", "loso_standard_tuned", "outputs")
    hboot_path = resolve_cli_path(args.hboot_w1_path)

    df = load_features(features_path)
    
    if args.by_task:
        hi_tasks = [t for t in df["task"].dropna().unique() if str(t).lower().strip() not in ("relax", "rest")]
        log(f"Detected hi tasks: {hi_tasks}")
        all_task_summaries = []
        for t_name in hi_tasks:
            log(f"--- Running LOSO for task: {t_name} vs relax ---")
            task_df = df[df["task"].str.lower().str.strip().isin([str(t_name).lower(), "relax", "rest"])].reset_index(drop=True)
            task_out_dir = os.path.join(out_dir, f"Task_{t_name}")
            os.makedirs(task_out_dir, exist_ok=True)
            summary_df = train_loso(
                df=task_df,
                out_dir=task_out_dir,
                zip_folds=bool(args.zip_folds),
                keep_folds=bool(args.keep_folds),
                hboot_w1_path=hboot_path,
                resume=bool(args.resume),
                task_name=t_name,
                w1_limit=args.w1_limit,
                tune=bool(args.tune),
            )
            if summary_df is not None and not summary_df.empty:
                summary_df["eval_task"] = t_name
                all_task_summaries.append(summary_df)
                
        if all_task_summaries:
            master_df = pd.concat(all_task_summaries, ignore_index=True)
            # Pool/average results across tasks per subject/model/feature_set
            pooled_agg = (
                master_df.groupby(["feature_set", "model", "test_subject"])
                .agg(balanced_acc=("balanced_acc", "mean"), auc=("auc", "mean"))
                .reset_index()
            )
            pooled_summary_path = os.path.join(out_dir, "sam40_loso_task_averaged_summary.csv")
            pooled_agg.to_csv(pooled_summary_path, index=False)
            
            final_agg = (
                pooled_agg.groupby(["feature_set", "model"])
                .agg(mean=("balanced_acc", "mean"), std=("balanced_acc", "std"), n=("balanced_acc", "count"))
                .reset_index()
            )
            final_agg_path = os.path.join(out_dir, "sam40_loso_task_averaged_aggregate.csv")
            final_agg.to_csv(final_agg_path, index=False)
            
            try:
                sns.set_theme(style="whitegrid", context="paper")
                fig, ax = plt.subplots(figsize=(8, 4))
                sns.boxplot(data=pooled_agg, x="feature_set", y="balanced_acc", hue="model", ax=ax)
                ax.axhline(0.5, ls="--", color="gray", lw=1)
                ax.set_title("SAM40 LOSO Task-Averaged Summary")
                ax.set_ylabel("Balanced Accuracy")
                ax.set_xlabel("Feature Set")
                ax.legend(title="Model", bbox_to_anchor=(1.02, 1), loc="upper left")
                plt.tight_layout()
                plt.savefig(os.path.join(out_dir, "sam40_loso_task_averaged_boxplot.png"), dpi=300)
                plt.close()
            except Exception as exc:
                log(f"Plot error: {exc}")
            log(f"Saved pooled summary to {pooled_summary_path}")
            
    else:
        train_loso(
            df=df,
            out_dir=out_dir,
            zip_folds=bool(args.zip_folds),
            keep_folds=bool(args.keep_folds),
            hboot_w1_path=hboot_path,
            resume=bool(args.resume),
            w1_limit=args.w1_limit,
            tune=bool(args.tune),
        )


if __name__ == "__main__":
    main()

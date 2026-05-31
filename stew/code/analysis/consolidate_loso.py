from __future__ import annotations

import glob
import json
import os
import re
import sys
import tempfile
import zipfile
from typing import Dict, List, Set, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.preprocessing import StandardScaler

# ─────────────────────────────────────────────
# Path plumbing (STEW-specific)
# ─────────────────────────────────────────────
_CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
STEW_ROOT = os.path.abspath(os.path.join(_CURRENT_DIR, "..", ".."))

# Add the classification code directory so we can import the standard LOSO module
sys.path.insert(0, os.path.join(STEW_ROOT, "code", "classification"))
import stew_standard_loso_classification as mod

ZIP_DIR = os.path.join(STEW_ROOT, "runs", "loso_standard", "zips")
FEATURES_PATH = os.path.join(STEW_ROOT, "runs", "feature_extraction", "outputs", "stew_features_enhanced.parquet")
OUT_DIR = os.path.join(STEW_ROOT, "runs", "loso_standard", "outputs")
MODEL_LOOKUP = {name: estimator for name, estimator in mod.ALGORITHMS}


def _load_selected_features(path: str) -> list[str]:
    if not os.path.exists(path):
        return []
    fdf = pd.read_csv(path)
    if fdf.empty:
        return []
    col = "feature" if "feature" in fdf.columns else fdf.columns[0]
    return fdf[col].dropna().astype(str).tolist()


def _inspect_zip_artifacts(zip_path: str) -> Tuple[Set[str], Set[str]]:
    feature_sets: Set[str] = set()
    models: Set[str] = set()
    model_re = re.compile(r"^model_(.+)\.joblib$")

    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.namelist():
            norm = member.replace("\\", "/").strip("/")
            if not norm:
                continue
            parts = norm.split("/")
            # Treat only directory-rooted paths as feature-set artifacts.
            if len(parts) > 1:
                feature_sets.add(parts[0])
            base = os.path.basename(norm)
            mm = model_re.match(base)
            if mm:
                models.add(mm.group(1))
    return feature_sets, models


def _subject_robust_scale_fallback(train_sel: pd.DataFrame, test_sel: pd.DataFrame, feat_cols: List[str]) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Replicate SubjectRobustScaler logic with explicit column alignment.

    This guards against occasional pandas column-alignment KeyErrors on some folds.
    """
    feat_cols = [c for c in feat_cols if c in train_sel.columns and c in test_sel.columns]
    train_out = train_sel.copy().reset_index(drop=True)
    test_out = test_sel.copy().reset_index(drop=True)

    baseline_df = train_out[train_out["condition"] == "lo"]
    if baseline_df.empty:
        baseline_df = train_out

    glob_mean = baseline_df[feat_cols].mean()
    glob_std = baseline_df[feat_cols].std(ddof=1).replace(0, 1.0)

    means: Dict[object, pd.Series] = {}
    stds: Dict[object, pd.Series] = {}
    for subj in train_out["subject"].unique():
        sub_base = train_out[(train_out["subject"] == subj) & (train_out["condition"] == "lo")][feat_cols]
        if sub_base.empty:
            sub_base = train_out[train_out["subject"] == subj][feat_cols]
        means[subj] = sub_base.mean()
        stds[subj] = sub_base.std(ddof=1).replace(0, 1.0)

    for frame in (train_out, test_out):
        for subj in frame["subject"].unique():
            mask = frame["subject"] == subj
            mu = means.get(subj, glob_mean).reindex(feat_cols)
            sigma = stds.get(subj, glob_std).reindex(feat_cols).replace(0, 1.0)
            vals = frame.loc[mask, feat_cols].to_numpy(dtype=float)
            frame.loc[mask, feat_cols] = (vals - mu.to_numpy(dtype=float)) / sigma.to_numpy(dtype=float)
        frame[feat_cols] = frame[feat_cols].replace([np.inf, -np.inf], np.nan).fillna(0.0)

    return train_out, test_out


def _prepare_fold_data(full_df: pd.DataFrame, train_idx, test_idx):
    train_df = full_df.iloc[train_idx].reset_index(drop=True)
    test_df = full_df.iloc[test_idx].reset_index(drop=True)

    train_feat, train_meta = mod.prepare_wide_features(train_df)
    test_feat, test_meta = mod.prepare_wide_features(test_df)

    meta_keep = [c for c in ["subject", "condition", "task"] if c in train_meta.columns]

    train_wide = train_meta[meta_keep].copy()
    for c in train_feat.columns:
        train_wide[c] = train_feat[c].values

    test_wide = test_meta[meta_keep].copy()
    for c in test_feat.columns:
        test_wide[c] = test_feat[c].values

    return train_wide, test_wide, int(test_df["subject"].iloc[0]), meta_keep


def _evaluate_feature_set(
    fold_i: int,
    test_subj: int,
    fs_name: str,
    strat_dir: str,
    train_wide: pd.DataFrame,
    test_wide: pd.DataFrame,
    meta_keep: List[str],
) -> Tuple[List[dict], int, int]:
    rows = []
    fallback_refit_count = 0
    skipped_model_count = 0

    selected_path = os.path.join(strat_dir, "selected_features.csv")
    preset_feats = _load_selected_features(selected_path)
    feats = list(dict.fromkeys([f for f in preset_feats if f in train_wide.columns and f in test_wide.columns]))

    if len(feats) < 3:
        return rows, fallback_refit_count, skipped_model_count

    train_sel = train_wide[meta_keep + feats].copy()
    test_sel = test_wide[meta_keep + feats].copy()

    try:
        scaler = mod.SubjectRobustScaler().fit(train_sel)
        train_norm = scaler.transform(train_sel)
        test_norm = scaler.transform(test_sel)
    except KeyError:
        train_norm, test_norm = _subject_robust_scale_fallback(train_sel, test_sel, feats)

    y_train = train_norm["condition"].map(mod.LABEL_MAP).astype(int).values
    y_test = test_norm["condition"].map(mod.LABEL_MAP).astype(int).values

    X_train = train_norm[feats].to_numpy(dtype=float)
    X_test = test_norm[feats].to_numpy(dtype=float)

    col_mu = np.nanmean(X_train, axis=0)
    col_mu = np.where(np.isnan(col_mu), 0.0, col_mu)

    X_train = np.where(np.isnan(X_train), col_mu[np.newaxis, :], X_train)
    X_test = np.where(np.isnan(X_test), col_mu[np.newaxis, :], X_test)

    if len(np.unique(y_train)) < 2:
        return rows, fallback_refit_count, skipped_model_count

    idx_hi = np.where(y_train == 1)[0]
    idx_lo = np.where(y_train == 0)[0]
    n_min = min(len(idx_hi), len(idx_lo))

    if n_min < 5:
        return rows, fallback_refit_count, skipped_model_count

    rng = np.random.default_rng(mod.RANDOM_SEED + fold_i)
    sel_hi = rng.choice(idx_hi, n_min, replace=False)
    sel_lo = rng.choice(idx_lo, n_min, replace=False)
    sel_idx = np.concatenate([sel_hi, sel_lo])
    rng.shuffle(sel_idx)

    X_train_b = X_train[sel_idx]
    y_train_b = y_train[sel_idx]

    ss = StandardScaler().fit(X_train_b)

    model_files = sorted(glob.glob(os.path.join(strat_dir, "model_*.joblib")))
    for model_path in model_files:
        model_name = os.path.basename(model_path)[len("model_") : -len(".joblib")]
        used_fallback = False
        try:
            model = joblib.load(model_path)
        except Exception as e:
            tmpl = MODEL_LOOKUP.get(model_name)
            if tmpl is None:
                skipped_model_count += 1
                print(
                    f"WARN skip_unloadable_model fold={fold_i} subj={test_subj} fs={fs_name} model={model_name} reason=no_template error={type(e).__name__}",
                    flush=True,
                )
                continue
            model = clone(tmpl)
            used_fallback = True

        if model_name in mod.NEEDS_STANDARD_SCALER:
            Xtr = ss.transform(X_train_b)
            Xte = ss.transform(X_test)
        else:
            Xtr = X_train_b
            Xte = X_test

        if used_fallback:
            try:
                model.fit(Xtr, y_train_b)
                fallback_refit_count += 1
                print(
                    f"WARN refit_fallback fold={fold_i} subj={test_subj} fs={fs_name} model={model_name}",
                    flush=True,
                )
            except Exception as fit_e:
                skipped_model_count += 1
                print(
                    f"WARN skip_refit_failed fold={fold_i} subj={test_subj} fs={fs_name} model={model_name} error={type(fit_e).__name__}",
                    flush=True,
                )
                continue

        y_pred = model.predict(Xte)
        ba = float(balanced_accuracy_score(y_test, y_pred))

        auc = np.nan
        try:
            scores = mod.predict_scores(model, Xte)
            auc = float(roc_auc_score(y_test, scores))
        except Exception:
            pass

        rows.append(
            {
                "fold": int(fold_i),
                "test_subject": int(test_subj),
                "feature_set": str(fs_name),
                "n_features": int(len(feats)),
                "model": str(model_name),
                "balanced_acc": ba,
                "auc": auc,
                "n_train": int(len(Xtr)),
                "n_test": int(len(Xte)),
            }
        )

    return rows, fallback_refit_count, skipped_model_count


def main() -> None:
    print(f"CONFIG zip_dir={ZIP_DIR} features={FEATURES_PATH}", flush=True)

    full_df = mod.load_features(FEATURES_PATH)

    logo = LeaveOneGroupOut()
    groups = full_df["subject"]
    split_map: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
    expected_subject_by_fold: Dict[int, int] = {}
    for fold_i, (train_idx, test_idx) in enumerate(logo.split(full_df, groups=groups)):
        split_map[fold_i] = (train_idx, test_idx)
        expected_subject_by_fold[fold_i] = int(full_df.iloc[test_idx]["subject"].iloc[0])

    zip_re = re.compile(r"^fold_(\d+)_subj_(\d+)\.zip$")
    zip_items: List[Tuple[int, int, str]] = []
    zip_subject_by_fold: Dict[int, int] = {}

    if not os.path.isdir(ZIP_DIR):
        print(f"WARN: ZIP_DIR does not exist: {ZIP_DIR}", flush=True)
        return

    for name in os.listdir(ZIP_DIR):
        m = zip_re.match(name)
        if m:
            fold_i = int(m.group(1))
            zip_subj = int(m.group(2))
            zip_items.append((fold_i, zip_subj, os.path.join(ZIP_DIR, name)))
            zip_subject_by_fold[fold_i] = zip_subj
    zip_items.sort(key=lambda x: x[0])

    expected_folds = set(expected_subject_by_fold.keys())
    zip_folds = set(zip_subject_by_fold.keys())
    missing_folds = sorted(expected_folds - zip_folds)
    extra_folds = sorted(zip_folds - expected_folds)
    subject_mismatches = sorted(
        [f for f in expected_folds & zip_folds if expected_subject_by_fold[f] != zip_subject_by_fold[f]]
    )

    print(
        "COVERAGE "
        f"expected_folds={len(expected_folds)} zip_folds={len(zip_folds)} "
        f"missing={len(missing_folds)} extra={len(extra_folds)} subject_mismatches={len(subject_mismatches)}",
        flush=True,
    )
    if missing_folds:
        print(f"COVERAGE_MISSING folds={json.dumps(missing_folds)}", flush=True)
    if extra_folds:
        print(f"COVERAGE_EXTRA folds={json.dumps(extra_folds)}", flush=True)
    if subject_mismatches:
        mismatch_payload = {
            int(f): {
                "expected_subject": int(expected_subject_by_fold[f]),
                "zip_subject": int(zip_subject_by_fold[f]),
            }
            for f in subject_mismatches
        }
        print(f"COVERAGE_MISMATCH {json.dumps(mismatch_payload, sort_keys=True)}", flush=True)

    zip_feature_sets: Set[str] = set()
    zip_models: Set[str] = set()
    for _, _, zip_path in zip_items:
        fs, models = _inspect_zip_artifacts(zip_path)
        zip_feature_sets |= fs
        zip_models |= models

    print(
        "ZIP_CONTENTS "
        f"feature_sets={json.dumps(sorted(zip_feature_sets))} "
        f"models={json.dumps(sorted(zip_models))}",
        flush=True,
    )

    all_rows = []
    total_fallback_refits = 0
    total_skipped_models = 0
    eval_items = [item for item in zip_items if item[0] in split_map]
    total_eval = len(eval_items)
    print(f"EVAL_START folds={total_eval}", flush=True)

    for idx, (fold_i, zip_subj, zip_path) in enumerate(eval_items, start=1):
        print(f"PROGRESS fold_index={idx}/{total_eval} fold={fold_i} zip_subject={zip_subj}", flush=True)

        train_idx, test_idx = split_map[fold_i]
        train_wide, test_wide, test_subj, meta_keep = _prepare_fold_data(full_df, train_idx, test_idx)

        with tempfile.TemporaryDirectory() as tmp_dir:
            with zipfile.ZipFile(zip_path, "r") as zf:
                zf.extractall(tmp_dir)

            for fs_name in sorted(os.listdir(tmp_dir)):
                fs_dir = os.path.join(tmp_dir, fs_name)
                if not os.path.isdir(fs_dir):
                    continue
                part_rows, n_fallback, n_skipped = _evaluate_feature_set(
                    fold_i,
                    test_subj,
                    fs_name,
                    fs_dir,
                    train_wide,
                    test_wide,
                    meta_keep,
                )
                all_rows.extend(part_rows)
                total_fallback_refits += int(n_fallback)
                total_skipped_models += int(n_skipped)

    if not all_rows:
        raise RuntimeError("No consolidated rows were produced from zip artifacts.")

    os.makedirs(OUT_DIR, exist_ok=True)

    summary = pd.DataFrame(all_rows)
    summary = summary[
        ["fold", "test_subject", "feature_set", "n_features", "model", "balanced_acc", "auc", "n_train", "n_test"]
    ]
    summary = summary.sort_values(["fold", "test_subject", "feature_set", "model"]).reset_index(drop=True)

    agg = (
        summary.groupby(["feature_set", "model"], as_index=False)
        .agg(
            mean=("balanced_acc", "mean"),
            std=("balanced_acc", "std"),
            n=("balanced_acc", "size"),
            mean_auc=("auc", "mean"),
            std_auc=("auc", "std"),
        )
        .sort_values(["feature_set", "mean"], ascending=[True, False])
        .reset_index(drop=True)
    )

    out_summary = os.path.join(OUT_DIR, "loso_summary_consolidated_from_zips.csv")
    out_agg = os.path.join(OUT_DIR, "loso_aggregate_consolidated_from_zips.csv")

    summary.to_csv(out_summary, index=False)
    agg.to_csv(out_agg, index=False)

    print(f"ZIP_COUNT={len(zip_items)}", flush=True)
    print(f"MODEL_RECOVERY fallback_refits={total_fallback_refits} skipped_models={total_skipped_models}", flush=True)
    print(
        "SHAPE rows={} folds={} subjects={} feature_sets={} models={}".format(
            len(summary),
            int(summary["fold"].nunique()),
            int(summary["test_subject"].nunique()),
            int(summary["feature_set"].nunique()),
            int(summary["model"].nunique()),
        ),
        flush=True,
    )

    best_model_by_fs = agg.sort_values(["feature_set", "mean"], ascending=[True, False]).groupby("feature_set", as_index=False).head(1)
    for _, row in best_model_by_fs.sort_values("feature_set").iterrows():
        print(
            "BEST_MODEL_FS "
            f"feature_set={row['feature_set']} model={row['model']} mean_ba={float(row['mean']):.6f} "
            f"mean_auc={float(row['mean_auc']):.6f}",
            flush=True,
        )

    fs_mean = summary.groupby("feature_set", as_index=False)["balanced_acc"].mean().rename(columns={"balanced_acc": "mean_ba"})
    fs_mean = fs_mean.sort_values("mean_ba", ascending=False).reset_index(drop=True)
    best_fs_mean = float(fs_mean["mean_ba"].max())
    fs_mean["delta_vs_best"] = fs_mean["mean_ba"] - best_fs_mean
    for _, row in fs_mean.iterrows():
        print(
            "FS_MEAN "
            f"feature_set={row['feature_set']} mean_ba={float(row['mean_ba']):.6f} delta_vs_best={float(row['delta_vs_best']):.6f}",
            flush=True,
        )

    if set(["redundancy-pruned", "w1"]).issubset(set(fs_mean["feature_set"])):
        rp = float(fs_mean.loc[fs_mean["feature_set"] == "redundancy-pruned", "mean_ba"].iloc[0])
        w1 = float(fs_mean.loc[fs_mean["feature_set"] == "w1", "mean_ba"].iloc[0])
        print(f"FS_DELTA redundancy-pruned_minus_w1={rp - w1:.6f}", flush=True)

    best = summary.loc[summary["balanced_acc"].idxmax()]
    worst = summary.loc[summary["balanced_acc"].idxmin()]
    print(
        "OVERALL_BEST fold={} subj={} feature_set={} model={} ba={:.6f} auc={:.6f}".format(
            int(best["fold"]),
            int(best["test_subject"]),
            best["feature_set"],
            best["model"],
            float(best["balanced_acc"]),
            float(best["auc"]) if np.isfinite(best["auc"]) else np.nan,
        ),
        flush=True,
    )
    print(
        "OVERALL_WORST fold={} subj={} feature_set={} model={} ba={:.6f} auc={:.6f}".format(
            int(worst["fold"]),
            int(worst["test_subject"]),
            worst["feature_set"],
            worst["model"],
            float(worst["balanced_acc"]),
            float(worst["auc"]) if np.isfinite(worst["auc"]) else np.nan,
        ),
        flush=True,
    )

    subj_mean = summary.groupby("test_subject", as_index=False)["balanced_acc"].mean().rename(columns={"balanced_acc": "mean_ba"})
    easiest = subj_mean.sort_values(["mean_ba", "test_subject"], ascending=[False, True]).head(5)
    hardest = subj_mean.sort_values(["mean_ba", "test_subject"], ascending=[True, True]).head(5)

    for _, row in easiest.iterrows():
        print(f"SUBJECT_EASY subject={int(row['test_subject'])} mean_ba={float(row['mean_ba']):.6f}", flush=True)
    for _, row in hardest.iterrows():
        print(f"SUBJECT_HARD subject={int(row['test_subject'])} mean_ba={float(row['mean_ba']):.6f}", flush=True)

    existing = os.path.join(OUT_DIR, "loso_summary.csv")
    if os.path.exists(existing):
        old = pd.read_csv(existing)
        keys = ["fold", "test_subject", "feature_set", "model"]
        merged = old.merge(summary, on=keys, how="inner", suffixes=("_old", "_new"))
        if len(merged) > 0:
            ba_diff = float((merged["balanced_acc_old"] - merged["balanced_acc_new"]).abs().max())
            auc_diff = float((merged["auc_old"] - merged["auc_new"]).abs().max())
            print(
                f"OVERLAP rows={len(merged)} max_abs_ba_diff={ba_diff:.10f} max_abs_auc_diff={auc_diff:.10f}",
                flush=True,
            )
        else:
            print("OVERLAP rows=0", flush=True)
    else:
        print("OVERLAP rows=0 reason=missing_existing_summary", flush=True)

    print(f"WROTE summary={out_summary}", flush=True)
    print(f"WROTE aggregate={out_agg}", flush=True)


if __name__ == "__main__":
    main()

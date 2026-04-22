"""
sam40_hboot_validation.py
=========================
Biomarker statistical validation for SAM40 (W1-first, no SWD dependency).

Pipeline:
1. Load SAM40 feature table.
2. Load SAM40 candidate set (default: W1 selected features, fallback available).
3. Repeated LOSO with subject bootstrap resampling.
4. Per-fold feature testing via hierarchical bootstrap (or Wilcoxon fallback).
5. Task-aware Stouffer combination across SAM40 stress tasks.
6. BH-FDR + robustness threshold + effect-size gate.

Outputs (per candidate set):
- loso_summary_{candidate}_{method}_{timestamp}.csv
- loso_fold_results_{candidate}_{method}_{timestamp}.csv
- final_selected_features_{candidate}_{method}_{timestamp}.csv
- fdr_only_features_{candidate}_{method}_{timestamp}.csv
- fdr_survival_features_{candidate}_{method}_{timestamp}.csv
- fdr_effect_features_{candidate}_{method}_{timestamp}.csv
- manifest_{candidate}_{method}_{timestamp}.json
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import zlib
from datetime import datetime
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from tqdm import tqdm

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from stew_biomarker_stat_validation import (
    benjamini_hochberg_qvalues,
    compute_pvalue,
    filter_subjects_by_epoch_count,
    normalize_split,
    stouffer_combine,
)

RANDOM_SEED = 42
FDR_Q = 0.05
LOSO_RESAMPLES = 20
MIN_SUBJECTS_FOR_LOSO = 5
MIN_EFFECT_SIZE = 0.0
NORMALIZATION_METHOD = "zscore"
ROBUSTNESS_THRESHOLD = 0.75
STATS_METHODS = ["hboot"]
N_BOOT_FINAL = 200
N_BOOT_SMOKE = 50

COND_HI = "hi"
COND_LO = "lo"

INPUT_PATH = os.path.join(ROOT_DIR, "Features_SAM40", "sam40_features_enhanced.parquet")
OUTPUT_DIR = os.path.join(ROOT_DIR, "Features_SAM40", "Biomarker", "Validation")
WASSERSTEIN_DIR = os.path.join(ROOT_DIR, "Features_SAM40", "Wasserstein")
REDUNDANCY_DIR = os.path.join(ROOT_DIR, "Features_SAM40", "Redundancy")

CANDIDATE_PATHS = [
    os.path.join(WASSERSTEIN_DIR, "selected_features_w1.csv"),
    os.path.join(REDUNDANCY_DIR, "selected_features_redundancy_pruned.csv"),
]

CANDIDATE_SOURCE_PATHS = {
    "w1": os.path.join(WASSERSTEIN_DIR, "selected_features_w1.csv"),
    "redundancy": os.path.join(REDUNDANCY_DIR, "selected_features_redundancy_pruned.csv"),
}

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")
log = logging.getLogger(__name__)


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def resolve_cli_path(path: str) -> str:
    if os.path.isabs(path):
        return path
    return os.path.normpath(os.path.join(ROOT_DIR, path))


def load_data(input_path: str = INPUT_PATH) -> pd.DataFrame:
    if not os.path.exists(input_path):
        raise FileNotFoundError(f"Input not found: {input_path}")
    df = pd.read_parquet(input_path) if input_path.endswith(".parquet") else pd.read_csv(input_path)

    if "condition" not in df.columns or "subject" not in df.columns:
        raise ValueError("Input must contain 'condition' and 'subject' columns.")

    df = df.copy()
    df["condition"] = df["condition"].astype(str).str.strip().str.lower()
    if "task" in df.columns:
        df["task"] = df["task"].astype(str).str.strip().str.lower()

    log.info("Loaded %d rows x %d cols from %s", len(df), df.shape[1], input_path)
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
    mode = str(mode).strip().lower()

    if mode == "first":
        for path in CANDIDATE_PATHS:
            feats = _load_candidates_from_path(path, df)
            if feats:
                tag = "w1" if path == CANDIDATE_SOURCE_PATHS["w1"] else "redundancy"
                log.info("Loaded %d candidates from %s", len(feats), path)
                return [(tag, feats, path)]
        raise FileNotFoundError("No candidate feature list found. Run SAM40 W1 or redundancy stage first.")

    if mode == "all":
        out: List[Tuple[str, List[str], str]] = []
        for tag in ["w1", "redundancy"]:
            path = CANDIDATE_SOURCE_PATHS[tag]
            feats = _load_candidates_from_path(path, df)
            if feats:
                out.append((tag, feats, path))
                log.info("Loaded %d candidates from %s", len(feats), path)
        if not out:
            raise FileNotFoundError("No candidate feature list found. Run SAM40 W1 or redundancy stage first.")
        return out

    if mode in CANDIDATE_SOURCE_PATHS:
        path = CANDIDATE_SOURCE_PATHS[mode]
        feats = _load_candidates_from_path(path, df)
        if not feats:
            raise FileNotFoundError(f"Candidate list empty or missing for mode='{mode}': {path}")
        log.info("Loaded %d candidates from %s", len(feats), path)
        return [(mode, feats, path)]

    raise ValueError("Invalid candidate mode. Use: w1, redundancy, first, all")


def stable_mod_hash(text: str, mod: int) -> int:
    return int(zlib.crc32(text.encode("utf-8")) % mod)


def discover_stress_tasks(df: pd.DataFrame) -> List[str]:
    if "task" not in df.columns:
        return ["sam40"]
    tasks = sorted(
        df.loc[df["condition"] == COND_HI, "task"].dropna().astype(str).str.lower().unique().tolist()
    )
    return tasks if tasks else ["sam40"]


def process_loso_fold(
    resample_idx: int,
    fold_idx: int,
    test_subject,
    df_train_norm: pd.DataFrame,
    candidates: List[str],
    stress_tasks: List[str],
    method: str,
    n_boot: int,
    fast_boot: bool,
) -> Tuple[Dict[str, Tuple[float, float, bool | None]], List[Dict]]:
    fold_feature_results: Dict[str, Tuple[float, float, bool | None]] = {}
    fold_records: List[Dict] = []

    has_task = "task" in df_train_norm.columns
    df_lo_pool = df_train_norm[df_train_norm["condition"] == COND_LO]

    for feat in tqdm(candidates, desc=f"Fold {fold_idx} (excl. subj {test_subject})", leave=False):
        per_task_p = []
        per_task_effect = []
        valid_for_feat = True

        for task in stress_tasks:
            if has_task:
                df_task_hi = df_train_norm[
                    (df_train_norm["task"] == task) & (df_train_norm["condition"] == COND_HI)
                ]
            else:
                df_task_hi = df_train_norm[df_train_norm["condition"] == COND_HI]

            train_subjects = sorted(df_task_hi["subject"].dropna().unique().tolist())
            if len(train_subjects) < 3:
                valid_for_feat = False
                break

            task_rng = np.random.default_rng(
                RANDOM_SEED + resample_idx * 10000 + fold_idx * 100 + stable_mod_hash(str(task), 97)
            )

            eff, p, _ = compute_pvalue(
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

            per_task_p.append(float(p))
            per_task_effect.append(float(eff))

        if (not valid_for_feat) or (len(per_task_p) == 0):
            fold_feature_results[feat] = (np.nan, np.nan, None)
            continue

        p_comb = stouffer_combine(per_task_p)
        effect_mean = float(np.nanmean(per_task_effect))
        passed = np.isfinite(p_comb) and p_comb < 0.05 and abs(effect_mean) >= MIN_EFFECT_SIZE

        fold_feature_results[feat] = (
            float(p_comb) if np.isfinite(p_comb) else 1.0,
            effect_mean,
            bool(passed),
        )

        fold_records.append(
            {
                "resample_idx": resample_idx,
                "fold_idx": fold_idx,
                "test_subject": test_subject,
                "feature": feat,
                "p_comb": float(p_comb) if np.isfinite(p_comb) else np.nan,
                "effect_mean": effect_mean,
                "passed": bool(passed),
            }
        )

    for feat in candidates:
        if feat not in fold_feature_results:
            fold_feature_results[feat] = (np.nan, np.nan, None)

    return fold_feature_results, fold_records


def run_validation(
    df_all: pd.DataFrame,
    candidates: List[str],
    output_dir: str,
    method: str,
    n_boot: int,
    loso_resamples: int,
    fast_boot: bool,
    candidate_tag: str,
    candidate_source: str,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    ensure_dir(output_dir)

    df = df_all.copy()
    candidates = [c for c in candidates if c in df.columns]
    if not candidates:
        raise ValueError("No candidate features found in the dataframe columns.")

    stress_tasks = discover_stress_tasks(df)
    log.info("Stress tasks used for Stouffer combine: %s", stress_tasks)

    K, valid_subjects, dropped_subjects = filter_subjects_by_epoch_count(df)
    log.info("Epoch threshold K=%d | valid=%d | dropped=%d", K, len(valid_subjects), len(dropped_subjects))
    if dropped_subjects:
        log.warning("Dropped subjects (insufficient epochs): %s", dropped_subjects)

    if len(valid_subjects) < MIN_SUBJECTS_FOR_LOSO:
        raise ValueError(
            f"Only {len(valid_subjects)} subjects pass epoch filter (need >= {MIN_SUBJECTS_FOR_LOSO})."
        )

    feature_fold_pass = {f: [] for f in candidates}
    feature_fold_pvals = {f: [] for f in candidates}
    feature_fold_effect = {f: [] for f in candidates}
    fold_records: List[Dict] = []

    n_resamples = max(1, int(loso_resamples))
    log.info(
        "Method=%s | n_boot=%d | loso_resamples=%d | fast_boot=%s",
        method,
        n_boot,
        n_resamples,
        fast_boot,
    )

    for r_idx in range(n_resamples):
        resample_rng = np.random.default_rng(RANDOM_SEED + r_idx)
        if n_resamples > 1:
            current_subjects = list(
                resample_rng.choice(valid_subjects, size=len(valid_subjects), replace=True)
            )
        else:
            current_subjects = list(valid_subjects)

        log.info("Resample %d/%d subjects=%d", r_idx + 1, n_resamples, len(current_subjects))

        for fold_idx, test_subject in enumerate(current_subjects):
            train_subjects_dedup = sorted({s for s in current_subjects if s != test_subject})
            if not train_subjects_dedup:
                continue

            df_train_raw = df[df["subject"].isin(train_subjects_dedup)].copy()
            df_test_raw = df[df["subject"] == test_subject].copy()
            df_train_norm, _ = normalize_split(df_train_raw, df_test_raw, candidates, NORMALIZATION_METHOD)

            fold_feature_results, fold_records_local = process_loso_fold(
                resample_idx=r_idx,
                fold_idx=fold_idx,
                test_subject=test_subject,
                df_train_norm=df_train_norm,
                candidates=candidates,
                stress_tasks=stress_tasks,
                method=method,
                n_boot=n_boot,
                fast_boot=fast_boot,
            )

            for feat in candidates:
                p_val, eff_val, passed = fold_feature_results[feat]
                feature_fold_pvals[feat].append(p_val)
                feature_fold_effect[feat].append(eff_val)
                if passed is not None:
                    feature_fold_pass[feat].append(bool(passed))

            if fold_records_local:
                fold_records.extend(
                    sorted(
                        fold_records_local,
                        key=lambda r: (r["resample_idx"], r["fold_idx"], r["feature"]),
                    )
                )

    records = []
    for feat in candidates:
        pvals_f = [p for p in feature_fold_pvals[feat] if np.isfinite(p)]
        median_p = float(np.median(pvals_f)) if pvals_f else 1.0
        surv = float(np.mean(feature_fold_pass[feat])) if feature_fold_pass[feat] else 0.0
        mean_g = float(np.nanmean(feature_fold_effect[feat])) if feature_fold_effect[feat] else 0.0
        records.append(
            {
                "feature": feat,
                "median_p_value": median_p,
                "survival_rate": surv,
                "hedges_g": mean_g,
                "n_folds_tested": len(feature_fold_pvals[feat]),
            }
        )

    results_df = pd.DataFrame(records).sort_values("median_p_value").reset_index(drop=True)
    if results_df.empty:
        return results_df, pd.DataFrame(fold_records)

    results_df["q_value"] = benjamini_hochberg_qvalues(results_df["median_p_value"].values)
    results_df["fdr_significant"] = results_df["q_value"] <= FDR_Q
    results_df["effect_size_pass"] = results_df["hedges_g"].abs() >= MIN_EFFECT_SIZE
    results_df["final_selected"] = (
        results_df["fdr_significant"]
        & (results_df["survival_rate"] >= ROBUSTNESS_THRESHOLD)
        & results_df["effect_size_pass"]
    )

    ts = datetime.now().strftime("%Y%m%dT%H%M%S")
    paths = {
        "summary": os.path.join(output_dir, f"loso_summary_{candidate_tag}_{method}_{ts}.csv"),
        "fold_results": os.path.join(output_dir, f"loso_fold_results_{candidate_tag}_{method}_{ts}.csv"),
        "final": os.path.join(output_dir, f"final_selected_features_{candidate_tag}_{method}_{ts}.csv"),
        "fdr_only": os.path.join(output_dir, f"fdr_only_features_{candidate_tag}_{method}_{ts}.csv"),
        "fdr_survival": os.path.join(output_dir, f"fdr_survival_features_{candidate_tag}_{method}_{ts}.csv"),
        "fdr_effect": os.path.join(output_dir, f"fdr_effect_features_{candidate_tag}_{method}_{ts}.csv"),
        "manifest": os.path.join(output_dir, f"manifest_{candidate_tag}_{method}_{ts}.json"),
    }

    results_df.to_csv(paths["summary"], index=False)
    pd.DataFrame(fold_records).to_csv(paths["fold_results"], index=False)

    def save_feat_list(feat_list: List[str], path: str) -> None:
        pd.DataFrame({"feature": feat_list}).to_csv(path, index=False)

    final_feats = results_df[results_df["final_selected"]]["feature"].tolist()
    fdr_only_f = results_df[results_df["fdr_significant"]]["feature"].tolist()
    fdr_surv_f = results_df[
        results_df["fdr_significant"] & (results_df["survival_rate"] >= ROBUSTNESS_THRESHOLD)
    ]["feature"].tolist()
    fdr_effect_f = results_df[
        results_df["fdr_significant"] & results_df["effect_size_pass"]
    ]["feature"].tolist()

    save_feat_list(final_feats, paths["final"])
    save_feat_list(fdr_only_f, paths["fdr_only"])
    save_feat_list(fdr_surv_f, paths["fdr_survival"])
    save_feat_list(fdr_effect_f, paths["fdr_effect"])

    manifest = {
        "created_at_utc": datetime.utcnow().isoformat(),
        "dataset": "SAM40",
        "candidate_tag": candidate_tag,
        "candidate_source": candidate_source,
        "conditions": {"hi": COND_HI, "lo": COND_LO},
        "stress_tasks": stress_tasks,
        "stats_method": method,
        "n_bootstrap": n_boot,
        "loso_resamples": n_resamples,
        "fast_boot": bool(fast_boot),
        "normalization": NORMALIZATION_METHOD,
        "fdr_q": FDR_Q,
        "robustness_threshold": ROBUSTNESS_THRESHOLD,
        "min_effect_size": MIN_EFFECT_SIZE,
        "n_candidates": len(candidates),
        "n_valid_subjects": len(valid_subjects),
        "epoch_threshold_K": int(K),
        "n_final_selected": len(final_feats),
        "output_files": {k: os.path.basename(v) for k, v in paths.items()},
    }
    with open(paths["manifest"], "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)

    log.info("[%s|%s] Final selected: %d", method, candidate_tag, len(final_feats))
    log.info("Saved outputs under: %s", output_dir)

    return results_df, pd.DataFrame(fold_records)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="SAM40 biomarker statistical validation (LOSO hboot)")
    parser.add_argument("--input", default=INPUT_PATH, help="Path to sam40_features_enhanced.parquet")
    parser.add_argument("--output-dir", default=OUTPUT_DIR, help="Output directory")
    parser.add_argument("--methods", default=",".join(STATS_METHODS), help="Comma-separated methods: hboot,wilcoxon")
    parser.add_argument("--n-boot", type=int, default=N_BOOT_FINAL, help="Bootstrap resamples per fold")
    parser.add_argument("--loso-resamples", type=int, default=LOSO_RESAMPLES, help="Subject bootstrap resamples")
    parser.add_argument("--candidate-mode", default="w1", help="Candidate source mode: w1 | redundancy | first | all")
    parser.add_argument("--fast-boot", action="store_true", help="Use vectorized bootstrap")
    parser.add_argument("--smoke", action="store_true", help=f"Smoke mode: n_boot={N_BOOT_SMOKE}, resamples=2")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    n_boot = N_BOOT_SMOKE if args.smoke else int(args.n_boot)
    loso_resamples = 2 if args.smoke else int(args.loso_resamples)
    methods = [m.strip() for m in str(args.methods).split(",") if m.strip()]

    log.info("=" * 60)
    log.info("SAM40 BIOMARKER STATISTICAL VALIDATION")
    log.info("=" * 60)

    input_path = resolve_cli_path(args.input)
    output_dir = resolve_cli_path(args.output_dir)

    df = load_data(input_path)
    candidate_sets = load_candidate_sets(df, mode=args.candidate_mode)

    for cand_tag, candidates, cand_source in candidate_sets:
        run_output_dir = os.path.join(output_dir, cand_tag)
        ensure_dir(run_output_dir)
        log.info("Candidate set=%s | source=%s | n=%d", cand_tag, cand_source, len(candidates))

        for method in methods:
            results_df, _ = run_validation(
                df_all=df,
                candidates=candidates,
                output_dir=run_output_dir,
                method=method,
                n_boot=n_boot,
                loso_resamples=loso_resamples,
                fast_boot=bool(args.fast_boot),
                candidate_tag=cand_tag,
                candidate_source=cand_source,
            )
            if results_df.empty:
                log.warning("No results produced for method=%s candidate=%s", method, cand_tag)

    log.info("All methods complete.")


if __name__ == "__main__":
    main()

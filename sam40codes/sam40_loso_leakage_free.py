from __future__ import annotations

"""Leakage-free LOSO classification for SAM40.

This script reuses the fold-local leakage-safe selection/training logic from
stew_loso_leakage_free.py, but applies SAM40 defaults and output locations.

Pipeline per fold:
1) Train-only baseline normalization.
2) Train-only W1 ranking on all usable features.
3) Fold-local redundancy pruning on W1 preselected pool.
4) Final train-only W1 ranking/selection.
5) Train-only balancing.
6) Model training and held-out subject evaluation.
"""

import argparse
import json
import os
import sys
from datetime import datetime

import numpy as np
import pandas as pd

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import stew_loso_leakage_free as stew_loso

DEFAULT_FEATURES = os.path.join("Features_SAM40", "sam40_features_enhanced.parquet")
DEFAULT_OUTDIR = os.path.join("Features_SAM40", "Biomarker", "Classifier_Training", "LeakageFreeLOSO")


def resolve_cli_path(path: str) -> str:
    if os.path.isabs(path):
        return path
    return os.path.normpath(os.path.join(ROOT_DIR, path))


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
        default=0,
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
        help="Fold-frequency threshold for stable feature reporting.",
    )
    args = parser.parse_args()

    features_path = resolve_cli_path(args.features)
    outdir = resolve_cli_path(args.outdir)

    stew_loso.ensure_dir(outdir)

    df = stew_loso.load_table(features_path)
    if "condition" not in df.columns:
        raise ValueError("Input table must contain a 'condition' column.")
    if "subject" not in df.columns:
        raise ValueError("Input table must contain a 'subject' column.")

    df["condition"] = stew_loso.to_lower_str(df["condition"])

    summary_df, selected_df = stew_loso.run_loso(
        df=df,
        outdir=outdir,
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
    )

    timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    summary_path = os.path.join(outdir, f"sam40_loso_summary_leakage_free_{timestamp}.csv")
    selected_path = os.path.join(outdir, f"sam40_selected_features_by_fold_{timestamp}.csv")
    aggregate_path = os.path.join(outdir, f"sam40_loso_aggregate_leakage_free_{timestamp}.csv")
    feature_freq_path = os.path.join(outdir, f"sam40_feature_frequency_leakage_free_{timestamp}.csv")
    stable_tag = int(round(float(args.stability_threshold) * 100.0))
    stable_path = os.path.join(outdir, f"sam40_stable_features_{stable_tag}pct_{timestamp}.csv")
    manifest_path = os.path.join(outdir, f"sam40_manifest_{timestamp}.json")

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
        stew_loso.log("No fold/model results collected; writing empty aggregate summary.")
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

    manifest = {
        "created_at_utc": datetime.utcnow().isoformat(),
        "dataset": "sam40",
        "input_features": features_path,
        "outdir": outdir,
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
        "n_folds": int(summary_df["fold"].nunique()),
        "n_models": int(summary_df["model"].nunique()),
        "n_stable_features": int(len(stable_df)),
        "summary_path": summary_path,
        "selected_path": selected_path,
        "aggregate_path": aggregate_path,
        "feature_frequency_path": feature_freq_path,
        "stable_features_path": stable_path,
    }
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    stew_loso.log(f"Saved summary: {summary_path}")
    stew_loso.log(f"Saved aggregate: {aggregate_path}")
    stew_loso.log(f"Saved selected features: {selected_path}")
    stew_loso.log(f"Saved feature frequency: {feature_freq_path}")
    stew_loso.log(f"Saved stable features: {stable_path}")
    stew_loso.log(f"Saved manifest: {manifest_path}")
    stew_loso.log("Done.")


if __name__ == "__main__":
    main()

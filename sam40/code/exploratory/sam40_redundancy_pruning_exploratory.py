"""
SAM40 exploratory feature redundancy pruning.

This script adapts the legacy exploratory redundancy-pruning workflow for the
SAM40 dataset feature table produced by sam40_feature_extraction.py.

Method:
1) Convert to wide format (samples x features) if needed.
2) Optional W1 preselection filter (from Wasserstein stage) to enforce W1-first flow.
3) Subject-wise baseline normalization using condition == 'lo'.
4) Spearman correlation -> distance (1 - |rho|).
5) Hierarchical clustering (average linkage).
6) Medoid feature selection per cluster.

Outputs are exploratory artifacts for biomarker/discovery analysis.
Do not use global selected-features CSV directly for leakage-safe CV training.
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import subprocess
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.cluster.hierarchy as sch
from scipy.spatial.distance import squareform



_CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_ROOT = os.path.abspath(os.path.join(_CURRENT_DIR, '..', '..'))

DEFAULT_INPUT = os.path.join(DATASET_ROOT, 'runs', 'feature_extraction', 'outputs', 'sam40_features_enhanced.parquet')
DEFAULT_OUTPUT_DIR = os.path.join(DATASET_ROOT, 'runs', 'redundancy', 'outputs')
DEFAULT_W1_CANDIDATE_LIST = os.path.join(DATASET_ROOT, 'runs', 'wasserstein', 'outputs', 'preselected_features_w1_for_redundancy.csv')

MIN_FEATURES_AFTER_PRUNING = 30
PRUNING_THRESH_RANGE = (0.05, 0.30)
PRUNING_THRESH_STEP = 0.01
PRUNING_STRATEGY = "fixed"  # choices: adaptive, fixed
FIXED_PRUNING_THRESHOLD = 0.40
RANDOM_SEED = 42

EXCLUDE_SUBJECTS: List[int] = []

METADATA_COLS = [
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


def load_features(filepath: str) -> pd.DataFrame:
    print(f"Loading features from {filepath} ...")
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Input features file not found: {filepath}")

    if filepath.endswith(".parquet"):
        df = pd.read_parquet(filepath)
    else:
        df = pd.read_csv(filepath)

    if "subject" in df.columns and EXCLUDE_SUBJECTS:
        n_before = len(df)
        df = df[~df["subject"].isin(EXCLUDE_SUBJECTS)].copy()
        print(f"Excluded subjects {EXCLUDE_SUBJECTS}: {n_before} -> {len(df)} rows")

    print(f"Loaded data shape: {df.shape}")
    return df


def load_candidate_feature_list(filepath: str) -> List[str]:
    if not os.path.exists(filepath):
        raise FileNotFoundError(
            f"W1 candidate list not found: {filepath}. "
            "Run sam40_cross_subject_wasserstein_exploratory.py first."
        )

    df = pd.read_csv(filepath)
    if df.empty:
        return []

    col = "feature" if "feature" in df.columns else df.columns[0]
    return [f for f in df[col].dropna().astype(str).tolist() if f and f.strip()]


def prepare_wide_features(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Return (features_df, metadata_df) with samples x feature-columns."""
    print("Preparing data (samples x features) ...")

    if "channel" in df.columns:
        print("Detected narrow format. Pivoting to wide format ...")

        index_cols = [c for c in df.columns if c in METADATA_COLS and c != "channel"]
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        value_cols = [c for c in numeric_cols if c not in METADATA_COLS]

        if not value_cols:
            raise ValueError("No numeric feature columns found for pivot.")

        if "unique_id" not in df.columns:
            if "file" not in df.columns or "epoch_idx" not in df.columns:
                raise ValueError("Cannot create unique_id: missing file and/or epoch_idx.")
            df = df.copy()
            df["unique_id"] = df["file"].astype(str) + "_" + df["epoch_idx"].astype(str)
            index_cols = ["unique_id"] + [c for c in index_cols if c != "unique_id"]

        pv = df.set_index(index_cols + ["channel"])[value_cols]
        pv = pv.unstack(level="channel")

        # Flatten (feature, channel) -> channel_feature
        pv.columns = [f"{ch}_{feat}" for feat, ch in pv.columns]
        pv = pv.reset_index()

        meta_df = pv[[c for c in pv.columns if c in METADATA_COLS]].copy()
        feature_df = pv.select_dtypes(include=[np.number]).copy()
        feature_df = feature_df.drop(columns=[c for c in feature_df.columns if c in METADATA_COLS], errors="ignore")

        print(f"Pivoted to {feature_df.shape[1]} numeric features")
        return feature_df, meta_df

    print("Detected wide format.")
    meta_df = df[[c for c in df.columns if c in METADATA_COLS]].copy()
    feature_df = df.select_dtypes(include=[np.number]).copy()
    feature_df = feature_df.drop(columns=[c for c in feature_df.columns if c in METADATA_COLS], errors="ignore")
    print(f"Found {feature_df.shape[1]} numeric features")
    return feature_df, meta_df


def baseline_normalize_sam40(df_features: pd.DataFrame, meta_df: pd.DataFrame) -> pd.DataFrame:
    """
    Subject-wise baseline normalization for SAM40.

    SAM40 mapping:
    - lo: baseline-like condition
    - hi: higher workload condition
    """
    if "subject" not in meta_df.columns:
        print("Warning: 'subject' missing. Returning unnormalized features.")
        return df_features

    if "condition" not in meta_df.columns:
        print("Warning: 'condition' missing. Falling back to per-subject z-score.")
        return subjectwise_zscore(df_features, meta_df)

    # Ensure float dtype before normalized assignments to avoid pandas dtype warnings.
    df_features = df_features.reset_index(drop=True).astype(np.float64, copy=False)
    meta_df = meta_df.reset_index(drop=True)

    df_norm = df_features.copy()

    print("Applying subject-wise baseline normalization using condition='lo' ...")
    for subj in meta_df["subject"].dropna().unique():
        subj_mask = meta_df["subject"] == subj
        idx = meta_df.index[subj_mask]
        if len(idx) < 2:
            continue

        baseline_mask = subj_mask & (meta_df["condition"].astype(str).str.lower() == "lo")

        if baseline_mask.any():
            baseline_idx = meta_df.index[baseline_mask]
            baseline_data = df_features.loc[baseline_idx]
            mu = baseline_data.mean()
            sigma = baseline_data.std().replace(0.0, 1.0)
            df_norm.loc[idx] = (df_features.loc[idx] - mu) / sigma
        else:
            print(f"  Warning: no 'lo' rows for subject {subj}. Using subject z-score fallback.")
            subset = df_features.loc[idx]
            mu = subset.mean()
            sigma = subset.std().replace(0.0, 1.0)
            df_norm.loc[idx] = (subset - mu) / sigma

    return df_norm


def subjectwise_zscore(df_features: pd.DataFrame, meta_df: pd.DataFrame) -> pd.DataFrame:
    # Ensure float dtype before normalized assignments to avoid pandas dtype warnings.
    df_features = df_features.reset_index(drop=True).astype(np.float64, copy=False)
    meta_df = meta_df.reset_index(drop=True)

    if "subject" not in meta_df.columns:
        return df_features

    df_norm = df_features.copy()
    for subj in meta_df["subject"].dropna().unique():
        mask = meta_df["subject"] == subj
        idx = meta_df.index[mask]
        if len(idx) < 2:
            continue
        subset = df_features.loc[idx]
        mu = subset.mean()
        sigma = subset.std().replace(0.0, 1.0)
        df_norm.loc[idx] = (subset - mu) / sigma

    return df_norm


def compute_correlation_distance(df_features: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    print("Computing Spearman correlation matrix ...")
    corr_matrix = df_features.corr(method="spearman")

    dist_matrix = 1 - np.abs(corr_matrix)
    dist_matrix = np.clip(dist_matrix, 0, 2)
    np.fill_diagonal(dist_matrix.values, 0.0)

    if dist_matrix.isnull().values.any():
        print("Warning: NaNs in distance matrix. Filling with 1.0")
        dist_matrix = dist_matrix.fillna(1.0)

    return corr_matrix, dist_matrix


def perform_clustering(dist_matrix: pd.DataFrame) -> np.ndarray:
    print("Performing hierarchical clustering (average linkage) ...")
    dist_array = dist_matrix.values.astype(np.float64)
    dist_array = 0.5 * (dist_array + dist_array.T)
    np.fill_diagonal(dist_array, 0.0)
    condensed_dist = squareform(dist_array, checks=False)
    return sch.linkage(condensed_dist, method="average")


def find_optimal_threshold(
    linkage_matrix: np.ndarray,
    min_features: int,
    strategy: str,
    fixed_threshold: float,
) -> float:
    if strategy == "fixed":
        print(
            f"Using fixed threshold: {fixed_threshold:.2f} "
            f"(equivalent to |Spearman rho| > {1 - fixed_threshold:.2f})"
        )
        return fixed_threshold

    print(f"Finding adaptive threshold (strict mode, min_features={min_features}) ...")

    thresholds = np.arange(PRUNING_THRESH_RANGE[0], PRUNING_THRESH_RANGE[1], PRUNING_THRESH_STEP)
    feasible: List[Tuple[float, int]] = []

    for t in thresholds:
        clusters = sch.fcluster(linkage_matrix, t, criterion="distance")
        n_clusters = len(np.unique(clusters))
        if n_clusters >= min_features:
            feasible.append((float(t), int(n_clusters)))

    if feasible:
        # Strongest pruning that still satisfies the minimum retained-feature constraint.
        best_t, best_n_clusters = feasible[-1]
        print(
            f"  Selected threshold {best_t:.2f} -> {best_n_clusters} clusters "
            f"(highest threshold satisfying >= {min_features})"
        )
    else:
        best_t = float(FIXED_PRUNING_THRESHOLD)
        clusters = sch.fcluster(linkage_matrix, best_t, criterion="distance")
        print(
            "  Warning: Could not reach requested minimum clusters. "
            f"Using t={best_t:.2f} -> {len(np.unique(clusters))} clusters"
        )

    return best_t


def select_medoids(
    df_features: pd.DataFrame,
    clusters: np.ndarray,
    corr_matrix: pd.DataFrame,
) -> Tuple[List[str], List[Dict[str, object]]]:
    print("Selecting cluster medoids ...")
    features = df_features.columns.values
    unique_clusters = np.unique(clusters)

    dist_vals = 1 - np.abs(corr_matrix.values)

    selected_features: List[str] = []
    cluster_info: List[Dict[str, object]] = []

    for clust_id in unique_clusters:
        indices = np.where(clusters == clust_id)[0]

        if len(indices) == 1:
            medoid_idx = indices[0]
            avg_dist = 0.0
        else:
            sub_dist = dist_vals[np.ix_(indices, indices)]
            sum_dists = np.sum(sub_dist, axis=1)
            medoid_local_idx = np.argmin(sum_dists)
            medoid_idx = indices[medoid_local_idx]
            avg_dist = float(np.mean(sub_dist[medoid_local_idx, :]))

        selected_features.append(str(features[medoid_idx]))
        cluster_info.append(
            {
                "cluster": int(clust_id),
                "medoid": str(features[medoid_idx]),
                "size": int(len(indices)),
                "members": [str(features[i]) for i in indices],
                "distance_mean": avg_dist,
            }
        )

    return selected_features, cluster_info


def plot_dendrogram(linkage_matrix: np.ndarray, threshold: float, out_path: str):
    print("Plotting dendrogram ...")
    plt.figure(figsize=(15, 8))
    sch.dendrogram(
        linkage_matrix,
        truncate_mode="lastp",
        p=50,
        show_leaf_counts=True,
        leaf_rotation=90.0,
        leaf_font_size=10.0,
        color_threshold=threshold,
    )
    plt.axhline(y=threshold, color="r", linestyle="--", label=f"Threshold: {threshold:.2f}")
    plt.title("Hierarchical Clustering Dendrogram (Top 50 Clusters)")
    plt.xlabel("Cluster Size / Feature")
    plt.ylabel("Distance (1 - |Spearman|)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


def format_pruning_cluster(cluster_id: int, medoid: str, size: int, members: List[str], distance_mean: float) -> Dict[str, object]:
    return {
        "cluster_id": int(cluster_id),
        "medoid_feature": medoid,
        "size": int(size),
        "member_count": int(len(members)),
        "member_features_json": json.dumps(members),
        "cluster_distance_mean": float(distance_mean),
        "created_at": datetime.datetime.utcnow().isoformat(),
    }


def get_git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return "unknown"


def run(args: argparse.Namespace):
    import sys
    class Tee:
        def __init__(self, filename):
            self.file = open(filename, 'w', encoding='utf-8')
            self.stdout = sys.stdout
        def write(self, message):
            self.file.write(message)
            self.stdout.write(message)
        def flush(self):
            self.file.flush()
            self.stdout.flush()

    log_dir = os.path.join(os.path.dirname(args.output_dir), "logs")
    os.makedirs(log_dir, exist_ok=True)
    sys.stdout = Tee(os.path.join(log_dir, "redundancy.log"))
    np.random.seed(RANDOM_SEED)

    os.makedirs(args.output_dir, exist_ok=True)

    df = load_features(args.input)
    df_wide, meta_df = prepare_wide_features(df)

    if df_wide.empty:
        raise RuntimeError("No features available after wide-format preparation.")

    if df_wide.isnull().values.any():
        print("Warning: NaNs found. Filling with column means and dropping residual-NaN columns.")
        df_wide = df_wide.fillna(df_wide.mean())
        df_wide = df_wide.dropna(axis=1)

    all_cols = df_wide.columns
    riem_cols = [c for c in all_cols if c.startswith("RIEM__")]
    if riem_cols:
        print(f"Excluding {len(riem_cols)} RIEM__ features for discovery pruning.")
    cols_to_keep = [c for c in all_cols if not c.startswith("RIEM__")]
    df_wide = df_wide[cols_to_keep]

    candidate_source = str(getattr(args, "candidate_source", "w1")).strip().lower()
    candidate_list_path = str(getattr(args, "candidate_list", DEFAULT_W1_CANDIDATE_LIST))
    candidate_count_requested = 0
    candidate_count_available = 0
    candidate_missing_examples: List[str] = []

    if candidate_source == "w1":
        candidate_features = load_candidate_feature_list(candidate_list_path)
        candidate_count_requested = len(candidate_features)
        available_candidates = [f for f in candidate_features if f in df_wide.columns]
        candidate_count_available = len(available_candidates)
        candidate_missing_examples = [f for f in candidate_features if f not in df_wide.columns][:50]

        if not available_candidates:
            raise RuntimeError(
                "No overlap between W1 preselected features and available input features. "
                "Run W1 stage first and verify feature naming consistency."
            )

        print(
            f"Applying W1-first candidate filter: "
            f"requested={candidate_count_requested}, available={candidate_count_available}"
        )
        if candidate_missing_examples:
            print(f"  Missing candidate examples (first 20): {candidate_missing_examples[:20]}")

        df_wide = df_wide[available_candidates].copy()
    elif candidate_source != "none":
        raise ValueError("candidate_source must be one of: w1, none")

    df_wide = baseline_normalize_sam40(df_wide, meta_df)

    variances = df_wide.var()
    constant_feats = variances[variances < 1e-12].index.tolist()
    if constant_feats:
        print(f"Dropping {len(constant_feats)} constant features")
        df_wide = df_wide.drop(columns=constant_feats)

    corr_matrix, dist_matrix = compute_correlation_distance(df_wide)
    linkage_matrix = perform_clustering(dist_matrix)

    threshold = find_optimal_threshold(
        linkage_matrix=linkage_matrix,
        min_features=args.min_features_after_pruning,
        strategy=args.strategy,
        fixed_threshold=args.fixed_threshold,
    )

    print(f"Forming clusters with threshold={threshold:.3f} ...")
    clusters = sch.fcluster(linkage_matrix, threshold, criterion="distance")

    selected_features, cluster_info = select_medoids(df_wide, clusters, corr_matrix)

    n_total = len(df_wide.columns)
    n_selected = len(selected_features)
    reduction = (1 - n_selected / n_total) * 100 if n_total else 0.0

    print("=" * 60)
    print(f"Original Features: {n_total}")
    print(f"Selected Features: {n_selected}")
    print(f"Reduction: {reduction:.2f}%")
    print(f"Threshold Used: {threshold:.3f}")
    print("=" * 60)

    dendro_path = os.path.join(args.output_dir, "feature_dendrogram.png")
    plot_dendrogram(linkage_matrix, threshold, dendro_path)

    selected_path = os.path.join(args.output_dir, "selected_features_redundancy_pruned.csv")
    pd.Series(selected_features, name="feature").to_csv(selected_path, index=False)

    cluster_map_path = os.path.join(args.output_dir, "cluster_mapping.csv")
    pd.DataFrame({"feature": df_wide.columns, "cluster": clusters}).to_csv(cluster_map_path, index=False)

    cluster_rows = [
        format_pruning_cluster(
            cluster_id=info["cluster"],
            medoid=info["medoid"],
            size=info["size"],
            members=info["members"],
            distance_mean=info["distance_mean"],
        )
        for info in cluster_info
    ]
    cluster_info_path = os.path.join(args.output_dir, "pruning_cluster_info.csv")
    pd.DataFrame(cluster_rows).to_csv(cluster_info_path, index=False)

    summary = {
        "created_at": datetime.datetime.utcnow().isoformat(),
        "input_file": args.input,
        "output_dir": args.output_dir,
        "candidate_source": candidate_source,
        "candidate_list": candidate_list_path if candidate_source == "w1" else None,
        "candidate_count_requested": int(candidate_count_requested),
        "candidate_count_available": int(candidate_count_available),
        "candidate_missing_examples_first_50": candidate_missing_examples,
        "original_count": int(n_total),
        "selected_count": int(n_selected),
        "reduction_pct": float(round(reduction, 2)),
        "threshold": float(threshold),
        "strategy": args.strategy,
        "n_clusters": int(len(np.unique(clusters))),
        "cluster_sizes": {
            int(k): int(v)
            for k, v in zip(*np.unique(clusters, return_counts=True))
        },
        "sam40_baseline_condition": "lo",
    }
    summary_path = os.path.join(args.output_dir, "pruning_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # Correlation and distance matrices are NOT saved to disk.
    # They can be very large (e.g. 500×500 → 2 MB each) and are not consumed
    # by any downstream script. Re-run this script to regenerate if needed.

    manifest = {
        "created_at": datetime.datetime.utcnow().isoformat(),
        "git_commit": get_git_commit(),
        "method": "hierarchical_clustering_medoids",
        "n_original_features": int(n_total),
        "n_selected_features": int(n_selected),
        "threshold": float(threshold),
        "config": {
            "min_features_after_pruning": args.min_features_after_pruning,
            "pruning_thresh_range": PRUNING_THRESH_RANGE,
            "pruning_thresh_step": PRUNING_THRESH_STEP,
            "strategy": args.strategy,
            "fixed_threshold": args.fixed_threshold,
            "candidate_source": candidate_source,
            "candidate_list": candidate_list_path if candidate_source == "w1" else None,
            "random_seed": RANDOM_SEED,
            "exclude_subjects": EXCLUDE_SUBJECTS,
        },
        "intended_use": "BIOMARKER_DISCOVERY_ONLY",
        "do_not_use_for_classification": True,
        "riemannian_features_excluded": True,
        "sam40_mapping": {
            "baseline_condition": "lo",
            "task_condition": "hi",
        },
    }
    manifest_path = os.path.join(args.output_dir, "manifest_pruning.json")
    # Copy manifest to manifests/
    manifests_folder = os.path.join(os.path.dirname(args.output_dir), "manifests")
    os.makedirs(manifests_folder, exist_ok=True)
    with open(os.path.join(manifests_folder, "manifest_pruning.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    
    # Save a latest shortcut in registry/latest
    latest_manifest = os.path.join(DATASET_ROOT, "registry", "latest", "redundancy_manifest.json")
    os.makedirs(os.path.dirname(latest_manifest), exist_ok=True)
    with open(latest_manifest, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    # Save latest redundancy selection pointer in registry/latest
    latest_feature_path = os.path.join(DATASET_ROOT, "registry", "latest", "redundancy_selected_features.txt")
    with open(latest_feature_path, "w", encoding="utf-8") as rf:
        rf.write(os.path.abspath(selected_path))
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print("Saved outputs:")
    print(f"  - {selected_path}")
    print(f"  - {cluster_map_path}")
    print(f"  - {cluster_info_path}")
    print(f"  - {summary_path}")
    print(f"  - {dendro_path}")

    print(f"  - {manifest_path}")



def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="SAM40 exploratory redundancy pruning")
    parser.add_argument("--input", default=DEFAULT_INPUT, help="Input feature table (.parquet or .csv)")
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR, help="Directory for pruning outputs")
    parser.add_argument(
        "--candidate-source",
        choices=["w1", "none"],
        default="w1",
        help="Use W1 preselected candidate list before redundancy pruning (recommended: w1).",
    )
    parser.add_argument(
        "--candidate-list",
        default=DEFAULT_W1_CANDIDATE_LIST,
        help="CSV feature list from W1 stage (used when --candidate-source w1).",
    )
    parser.add_argument(
        "--strategy",
        default=PRUNING_STRATEGY,
        choices=["adaptive", "fixed"],
        help="Threshold search strategy",
    )
    parser.add_argument(
        "--min-features-after-pruning",
        type=int,
        default=MIN_FEATURES_AFTER_PRUNING,
        help="Minimum number of clusters/features to retain in adaptive strategy",
    )
    parser.add_argument(
        "--fixed-threshold",
        type=float,
        default=FIXED_PRUNING_THRESHOLD,
        help="Distance threshold used when strategy=fixed",
    )
    return parser


if __name__ == "__main__":
    parser = build_arg_parser()
    run(parser.parse_args())

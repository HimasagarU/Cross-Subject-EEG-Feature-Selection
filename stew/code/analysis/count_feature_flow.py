"""STEW-specific feature flow counter.

Counts features at each pipeline stage for the STEW dataset only.
The original mixed-dataset version in tools/ is left untouched.
"""

import glob
import os

import pandas as pd

# ─────────────────────────────────────────────
# Path plumbing (STEW-specific)
# ─────────────────────────────────────────────
_CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
STEW_ROOT = os.path.abspath(os.path.join(_CURRENT_DIR, "..", ".."))

FEATURES_PATH = os.path.join(
    STEW_ROOT, "runs", "feature_extraction", "outputs", "stew_features_enhanced.parquet"
)
W1_PATH = os.path.join(
    STEW_ROOT, "runs", "wasserstein", "outputs", "selected_features_w1.csv"
)
REDUNDANCY_PATH = os.path.join(
    STEW_ROOT, "runs", "redundancy", "outputs", "selected_features_redundancy_pruned.csv"
)
HBOOT_PATTERN = os.path.join(
    STEW_ROOT, "runs", "biomarker_validation", "outputs", "redundancy",
    "final_selected_features_redundancy_hboot_*.csv"
)

META_COLS = [
    "unique_id", "file", "task", "subject", "condition", "epoch_idx",
    "target", "label", "channel", "rating", "rating_rest", "rating_test",
]


def count_features_csv(path):
    if not os.path.exists(path):
        return 0
    df = pd.read_csv(path)
    if "feature" in df.columns:
        return len(df["feature"].dropna().unique())
    return len(df)


def get_flow():
    results = {}

    if os.path.exists(FEATURES_PATH):
        df = pd.read_parquet(FEATURES_PATH)
        feat_cols = [c for c in df.columns if c not in META_COLS]
        channels = df["channel"].nunique() if "channel" in df.columns else 1
        results["STEW_Raw_Narrow"] = len(feat_cols)
        results["STEW_Channels"] = channels
        results["STEW_Wide_Total"] = len(feat_cols) * channels

    results["STEW_W1"] = count_features_csv(W1_PATH)
    results["STEW_Redundancy"] = count_features_csv(REDUNDANCY_PATH)

    hboot_files = glob.glob(HBOOT_PATTERN)
    if hboot_files:
        results["STEW_HBoot"] = count_features_csv(
            max(hboot_files, key=os.path.getmtime)
        )

    for k, v in results.items():
        print(f"{k}: {v}")


if __name__ == "__main__":
    get_flow()

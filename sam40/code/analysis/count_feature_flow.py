import pandas as pd
import os
import glob

_CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_ROOT = os.path.abspath(os.path.join(_CURRENT_DIR, "..", ".."))

def count_features_csv(path):
    if not os.path.exists(path): return 0
    df = pd.read_csv(path)
    # Check if 'feature' column exists, else it might be just a list of features or use headers
    if 'feature' in df.columns: return len(df['feature'].dropna().unique())
    # If no header, count lines (excluding header if any)
    return len(df)

def get_flow():
    results = {}
    
    # SAM40
    sam_raw_path = os.path.join(DATASET_ROOT, "runs", "feature_extraction", "outputs", "sam40_features_enhanced.parquet")
    if os.path.exists(sam_raw_path):
        df = pd.read_parquet(sam_raw_path)
        meta = ["unique_id", "file", "task", "subject", "condition", "epoch_idx", "target", "label", "channel", "rating", "rating_rest", "rating_test"]
        feat_cols = [c for c in df.columns if c not in meta]
        channels = df['channel'].nunique() if 'channel' in df.columns else 1
        results['SAM40_Raw_Narrow'] = len(feat_cols)
        results['SAM40_Channels'] = channels
        results['SAM40_Wide_Total'] = len(feat_cols) * channels

    results['SAM40_W1'] = count_features_csv(os.path.join(DATASET_ROOT, "runs", "wasserstein", "outputs", "selected_features_w1.csv"))
    results['SAM40_Redundancy'] = count_features_csv(os.path.join(DATASET_ROOT, "runs", "redundancy", "outputs", "selected_features_redundancy_pruned.csv"))

    hboot_pattern = os.path.join(DATASET_ROOT, "runs", "biomarker_validation", "outputs", "w1", "final_selected_features_w1_hboot_*.csv")
    hboot_files = glob.glob(hboot_pattern)
    if hboot_files:
        results['SAM40_HBoot'] = count_features_csv(max(hboot_files, key=os.path.getmtime))

    for k, v in results.items():
        print(f"{k}: {v}")

if __name__ == "__main__":
    get_flow()

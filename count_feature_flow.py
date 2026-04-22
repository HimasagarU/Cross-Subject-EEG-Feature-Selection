import pandas as pd
import os
import glob

def count_features_csv(path):
    if not os.path.exists(path): return 0
    df = pd.read_csv(path)
    # Check if 'feature' column exists, else it might be just a list of features or use headers
    if 'feature' in df.columns: return len(df['feature'].dropna().unique())
    # If no header, count lines (excluding header if any)
    return len(df)

def get_flow():
    results = {}
    
    # STEW
    stew_raw_path = 'Features/stew_features_enhanced.parquet'
    if os.path.exists(stew_raw_path):
        df = pd.read_parquet(stew_raw_path)
        meta = ["unique_id", "file", "task", "subject", "condition", "epoch_idx", "target", "label", "channel", "rating", "rating_rest", "rating_test"]
        feat_cols = [c for c in df.columns if c not in meta]
        channels = df['channel'].nunique() if 'channel' in df.columns else 1
        results['STEW_Raw_Narrow'] = len(feat_cols)
        results['STEW_Channels'] = channels
        results['STEW_Wide_Total'] = len(feat_cols) * channels
    
    results['STEW_W1'] = count_features_csv('Features/Wasserstein/selected_features_w1.csv')
    results['STEW_Redundancy'] = count_features_csv('Features/Redundancy/selected_features_redundancy_pruned.csv')
    
    hboot_pattern = 'Features/Biomarker/Validation/redundancy/final_selected_features_redundancy_hboot_*.csv'
    hboot_files = glob.glob(hboot_pattern)
    if hboot_files:
        results['STEW_HBoot'] = count_features_csv(max(hboot_files, key=os.path.getmtime))
    
    # SAM40
    sam_raw_path = 'Features_SAM40/sam40_features_enhanced.parquet'
    if os.path.exists(sam_raw_path):
        df = pd.read_parquet(sam_raw_path)
        meta = ["unique_id", "file", "task", "subject", "condition", "epoch_idx", "target", "label", "channel", "rating", "rating_rest", "rating_test"]
        feat_cols = [c for c in df.columns if c not in meta]
        channels = df['channel'].nunique() if 'channel' in df.columns else 1
        results['SAM40_Raw_Narrow'] = len(feat_cols)
        results['SAM40_Channels'] = channels
        results['SAM40_Wide_Total'] = len(feat_cols) * channels

    results['SAM40_W1'] = count_features_csv('Features_SAM40/Wasserstein/selected_features_w1.csv')
    results['SAM40_Redundancy'] = count_features_csv('Features_SAM40/Redundancy/selected_features_redundancy_pruned.csv')

    for k, v in results.items():
        print(f"{k}: {v}")

if __name__ == "__main__":
    get_flow()

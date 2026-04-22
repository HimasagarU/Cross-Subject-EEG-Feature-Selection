"""
compare_stew_sam40.py
=====================
Cross-Dataset Analysis Script

Compares the final hboot validated features from STEW against the
features that survived the SAM40 validation pipeline.
Generates the paper's main result metrics on dataset-invariant biomarkers.

Usage:
  python compare_stew_sam40.py
"""

import glob
import os
import pandas as pd

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def from_root(*parts):
    return os.path.join(ROOT_DIR, *parts)

def get_latest_features(directory, pattern):
    matches = glob.glob(os.path.join(directory, pattern))
    if not matches:
        return set()
    latest_path = max(matches, key=os.path.getmtime)
    df = pd.read_csv(latest_path)
    col = "feature" if "feature" in df.columns else df.columns[0]
    return set(df[col].dropna().astype(str).tolist()), latest_path

def main():
    print("=" * 60)
    print(" CROSS-DATASET BIOMARKER SURVIVAL ANALYSIS")
    print(" STEW -> SAM40")
    print("=" * 60)

    # Output directory
    out_dir = from_root("Features_SAM40")
    os.makedirs(out_dir, exist_ok=True)
    report_file = os.path.join(out_dir, "cross_dataset_analysis.csv")

    # 1. Load STEW hboot-w1 features
    stew_hboot_dir = from_root("Features", "Biomarker", "Validation", "w1")
    stew_features, stew_path = get_latest_features(
        stew_hboot_dir, 
        "final_selected_features_w1_hboot_*.csv"
    )
    
    if not stew_features:
        print("Error: Could not find STEW hboot validation features.")
        return

    # 2. Load SAM40 hboot-w1 survived features
    sam40_hboot_dir = from_root("Features_SAM40", "Biomarker", "Validation")
    sam40_features, sam40_path = get_latest_features(
        sam40_hboot_dir,
        "sam40_hboot_w1_final_selected_features_*.csv"
    )

    if not sam40_features:
        # Before we actually run sam40_hboot_validation, we might not have this file.
        # So we can't do the full report yet.
        print(f"SAM40 validation results not yet available in {sam40_hboot_dir}.")
        print("Run sam40_hboot_validation.py first to generate the survival comparison.")
        return

    # 3. Intersection / Survival Stats
    intersection = stew_features & sam40_features
    
    print(f"Sources:")
    print(f"  STEW:  {os.path.basename(stew_path)}")
    print(f"  SAM40: {os.path.basename(sam40_path)}\n")

    print(f"Metrics:")
    print(f"  STEW baseline biomarkers (W1 + hboot) : {len(stew_features)}")
    print(f"  SAM40 validated (survived) features   : {len(sam40_features)}")
    print(f"  Dataset-invariant intersection        : {len(intersection)}")
    
    survival_rate = len(sam40_features) / len(stew_features) * 100
    print(f"  Overall Validation Survival Rate      : {survival_rate:.1f}%\n")

    print(f"Dataset-Invariant Biomarkers:")
    for f in sorted(intersection):
        print(f"  ★ {f}")

    # 4. Save to CSV
    report_df = pd.DataFrame({"dataset_invariant_feature": sorted(intersection)})
    report_df.to_csv(report_file, index=False)
    print(f"\nSaved intersection features to {report_file}")
    
    # 5. Missing / Failed to transfer
    failed = stew_features - sam40_features
    if failed:
        print(f"\nFeatures that failed to validate on SAM40 (n={len(failed)}):")
        for f in sorted(failed):
            print(f"  - {f}")

if __name__ == "__main__":
    main()

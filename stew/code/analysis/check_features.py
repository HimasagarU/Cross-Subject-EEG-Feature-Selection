"""STEW-specific feature quality check.

Analyzes the STEW feature parquet for NaNs, infinities, extreme values,
and constant columns.  The original mixed-dataset version in tools/ is
left untouched.
"""

import os
import numpy as np
import pandas as pd

# ─────────────────────────────────────────────
# Path plumbing (STEW-specific)
# ─────────────────────────────────────────────
_CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
STEW_ROOT = os.path.abspath(os.path.join(_CURRENT_DIR, "..", ".."))

STEW_FEATURES_PATH = os.path.join(
    STEW_ROOT, "runs", "feature_extraction", "outputs", "stew_features_enhanced.parquet"
)


def analyze_dataframe(name, path):
    print(f"=== Analyzing {name} ===")
    try:
        df = pd.read_parquet(path)
    except Exception as e:
        print(f"Error reading file: {e}")
        return
    
    print(f"Shape: {df.shape}")
    
    # Separate numeric and non-numeric columns
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    non_numeric_cols = df.select_dtypes(exclude=[np.number]).columns
    
    print(f"Numeric columns: {len(numeric_cols)}, Non-numeric: {len(non_numeric_cols)}")
    
    # 1. Check NaNs
    nans = df.isna().sum()
    cols_with_nans = nans[nans > 0]
    if not cols_with_nans.empty:
        print(f"\n--- Columns with NaNs ({len(cols_with_nans)}) ---")
        # only print top 20
        print(cols_with_nans.head(20))
        if len(cols_with_nans) > 20: print("...")
    else:
        print("\n--- No NaNs found ---")
        
    # 2. Check Infinities (only in numeric columns)
    if len(numeric_cols) > 0:
        is_inf = np.isinf(df[numeric_cols]).sum()
        cols_with_infs = is_inf[is_inf > 0]
        if not cols_with_infs.empty:
            print(f"\n--- Columns with Infinities ({len(cols_with_infs)}) ---")
            print(cols_with_infs.head(20))
            if len(cols_with_infs) > 20: print("...")
        else:
            print("\n--- No Infinities found ---")
            
        # 3. Check very high values
        max_vals = df[numeric_cols].replace([np.inf, -np.inf], np.nan).max()
        high_val_cols = max_vals[max_vals > 1e6]  # threshold for very high
        if not high_val_cols.empty:
            print(f"\n--- Columns with very high values (> 1e6) ({len(high_val_cols)}) ---")
            print(high_val_cols.head(20))
            if len(high_val_cols) > 20: print("...")
        else:
            print("\n--- No very high values (> 1e6) found ---")
            
        # Check for very low / extreme negative values
        min_vals = df[numeric_cols].replace([np.inf, -np.inf], np.nan).min()
        low_val_cols = min_vals[min_vals < -1e6]
        if not low_val_cols.empty:
            print(f"\n--- Columns with very low values (< -1e6) ({len(low_val_cols)}) ---")
            print(low_val_cols.head(20))
            if len(low_val_cols) > 20: print("...")
            
        # 4. Check no change (constant features)
        std_vals = df[numeric_cols].replace([np.inf, -np.inf], np.nan).std()
        const_cols = std_vals[std_vals == 0]
        if not const_cols.empty:
            print(f"\n--- Constant numeric columns (std == 0) ({len(const_cols)}) ---")
            print(const_cols.head(20))
            if len(const_cols) > 20: print("...")
        else:
            print("\n--- No constant numeric columns found ---")

        min_vals_check = df[numeric_cols].replace([np.inf, -np.inf], np.nan).min()
        const_cols_minmax = min_vals_check[min_vals_check == max_vals]
        diff_cols = set(const_cols_minmax.index) - set(const_cols.index)
        if diff_cols:
            print(f"\n--- Constant numeric columns (min == max) not caught by std ({len(diff_cols)}) ---")
            print(list(diff_cols)[:20])

    print("\n\n")


if __name__ == "__main__":
    analyze_dataframe("stew_features_enhanced.parquet", STEW_FEATURES_PATH)

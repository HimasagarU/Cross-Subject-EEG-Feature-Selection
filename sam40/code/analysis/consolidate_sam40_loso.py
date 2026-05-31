import os
import pandas as pd
import numpy as np
import joblib
import json
import zipfile
import shutil
import glob
from tqdm import tqdm
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.preprocessing import StandardScaler
import sys

_CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_ROOT = os.path.abspath(os.path.join(_CURRENT_DIR, "..", ".."))

CLASS_DIR = os.path.join(DATASET_ROOT, "code", "classification")
if CLASS_DIR not in sys.path:
    sys.path.insert(0, CLASS_DIR)

import sam40_standard_loso_classification as main_script

def consolidate():
    out_dir = os.path.join(DATASET_ROOT, "runs", "loso_standard", "outputs")
    zips_dir = os.path.join(DATASET_ROOT, "runs", "loso_standard", "zips")
    folds_dir = os.path.join(DATASET_ROOT, "runs", "loso_standard", "folds")
    features_path = os.path.join(DATASET_ROOT, "runs", "feature_extraction", "outputs", "sam40_features_enhanced.parquet")
    
    # 1. Load current summary
    summary_path = os.path.join(out_dir, "sam40_loso_summary.csv")
    if os.path.exists(summary_path):
        current_df = pd.read_csv(summary_path)
        existing_folds = set(current_df["fold"].unique())
        print(f"Current summary has {len(existing_folds)} folds: {sorted(list(existing_folds))}")
    else:
        current_df = pd.DataFrame()
        existing_folds = set()
        print("No existing summary found.")

    # 2. Identify missing folds
    df = main_script.load_features(features_path)
    logo = LeaveOneGroupOut()
    groups = df["subject"]
    all_splits = list(logo.split(df, groups=groups))
    
    missing_fold_indices = [i for i in range(len(all_splits)) if i not in existing_folds]
    if not missing_fold_indices:
        print("All folds are already in the summary.")
        return

    print(f"Missing folds to recover: {missing_fold_indices}")
    
    # 3. Load feature sets
    feat_df, _ = main_script.prepare_wide_features(df)
    feature_sets = main_script.load_precomputed_feature_sets(list(feat_df.columns), hboot_w1_path=None)
    
    recovered_rows = []
    
    temp_dir = os.path.join(out_dir, "temp_extract")
    os.makedirs(temp_dir, exist_ok=True)

    for fold_i in tqdm(missing_fold_indices, desc="Recovering folds"):
        train_idx, test_idx = all_splits[fold_i]
        test_df = df.iloc[test_idx]
        test_subj = int(test_df["subject"].iloc[0])
        
        fold_base = os.path.join(folds_dir, f"fold_{fold_i:02d}_subj_{test_subj}")
        zip_path = os.path.join(zips_dir, f"fold_{fold_i:02d}_subj_{test_subj}.zip")
        
        fold_temp = os.path.join(temp_dir, f"fold_{fold_i}")
        if os.path.exists(fold_temp): shutil.rmtree(fold_temp)

        if os.path.exists(zip_path):
            with zipfile.ZipFile(zip_path, 'r') as zip_ref:
                zip_ref.extractall(fold_temp)
        elif os.path.exists(fold_base):
            shutil.copytree(fold_base, fold_temp)
        else:
            print(f"Warning: Zip for fold {fold_i} (subj {test_subj}) not found at {zip_path}")
            continue
            
        # Prepare data (mirroring main script logic)
        train_df = df.iloc[train_idx].reset_index(drop=True)
        test_df = df.iloc[test_idx].reset_index(drop=True)
        
        train_feat, train_meta = main_script.prepare_wide_features(train_df)
        test_feat, test_meta = main_script.prepare_wide_features(test_df)
        
        meta_keep = [c for c in ["subject", "condition", "task", "trial"] if c in train_meta.columns]
        train_wide = train_meta[meta_keep].copy()
        test_wide = test_meta[meta_keep].copy()

        for c in train_feat.columns: train_wide[c] = train_feat[c].values
        for c in test_feat.columns: test_wide[c] = test_feat[c].values

        for fs_name, preset_feats in feature_sets.items():
            feats = [f for f in preset_feats if f in train_wide.columns and f in test_wide.columns]
            if len(feats) < 3: continue
            
            strat_dir = os.path.join(fold_temp, main_script.safe_set_dirname(fs_name))
            if not os.path.exists(strat_dir): continue
            
            train_sel = train_wide[meta_keep + feats].copy()
            test_sel = test_wide[meta_keep + feats].copy()
            
            scaler = main_script.SubjectRobustScaler().fit(train_sel)
            # train_norm = scaler.transform(train_sel)
            test_norm = scaler.transform(test_sel)
            
            y_test = test_norm["condition"].map(main_script.LABEL_MAP).astype(int).values
            X_test = np.nan_to_num(test_norm[feats].to_numpy(dtype=float))
            
            for model_name, _ in main_script.ALGORITHMS:
                model_path = os.path.join(strat_dir, f"model_{model_name}.joblib")
                if not os.path.exists(model_path): continue
                
                try:
                    m = joblib.load(model_path)
                    Xte = X_test
                    
                    y_pred = m.predict(Xte)
                    ba = balanced_accuracy_score(y_test, y_pred)
                    
                    auc = np.nan
                    if np.unique(y_test).size == 2 and hasattr(m, "predict_proba"):
                        try:
                            auc = float(roc_auc_score(y_test, m.predict_proba(Xte)[:, 1]))
                        except: pass
                    
                    recovered_rows.append({
                        "fold": fold_i,
                        "test_subject": test_subj,
                        "feature_set": fs_name,
                        "n_features": len(feats),
                        "model": model_name,
                        "balanced_acc": round(float(ba), 4),
                        "auc": round(float(auc), 4) if np.isfinite(auc) else np.nan,
                        "n_train": 0,
                        "n_test": int(len(Xte)),
                    })
                except Exception as e:
                    print(f"Error on fold {fold_i} model {model_name}: {e}")

        shutil.rmtree(fold_temp)

    if recovered_rows:
        new_df = pd.DataFrame(recovered_rows)
        combined_df = pd.concat([current_df, new_df], ignore_index=True)
        combined_df = combined_df.sort_values(["fold", "test_subject", "feature_set", "model"]).reset_index(drop=True)
        
        final_summary_path = os.path.join(out_dir, "sam40_loso_summary.csv")
        combined_df.to_csv(final_summary_path, index=False)
        print(f"Saved consolidated summary to {final_summary_path} ({len(combined_df)} rows)")
        
        # 4. Re-calculate aggregate
        agg = (
            combined_df.groupby(["feature_set", "model"], as_index=False)["balanced_acc"]
            .agg(mean="mean", std="std", n="count")
            .sort_values("mean", ascending=False)
        )
        agg.to_csv(os.path.join(out_dir, "sam40_loso_aggregate.csv"), index=False)
        
        # 5. Re-generate plot
        try:
            import seaborn as sns
            import matplotlib.pyplot as plt
            sns.set_theme(style="whitegrid", context="paper")
            fig, ax = plt.subplots(figsize=(8, 4))
            sns.boxplot(data=combined_df, x="feature_set", y="balanced_acc", hue="model", ax=ax)
            ax.axhline(0.5, ls="--", color="gray", lw=1)
            ax.set_ylabel("Balanced Accuracy")
            ax.set_xlabel("Feature Set")
            ax.set_title("SAM40 LOSO — Fixed Feature Sets (Consolidated)")
            ax.legend(title="Model", bbox_to_anchor=(1.02, 1), loc="upper left")
            plt.tight_layout()
            plt.savefig(os.path.join(out_dir, "sam40_loso_summary_boxplot.png"), dpi=300)
            plt.close(fig)
            print("Updated plot saved.")
        except Exception as e:
            print(f"Plot error: {e}")
    else:
        print("No new rows recovered.")

    shutil.rmtree(temp_dir)

if __name__ == "__main__":
    consolidate()

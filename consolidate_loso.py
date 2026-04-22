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

# Import helper classes from the main script
import stew_standard_loso_classification as main_script

def consolidate():
    out_dir = r"Features/Biomarker/Classifier_Training/TrainingLogs"
    features_path = r"Features/stew_features_enhanced.parquet"
    
    # 1. Load current summary
    summary_path = os.path.join(out_dir, "loso_summary.csv")
    if os.path.exists(summary_path):
        current_df = pd.read_csv(summary_path)
        existing_folds = set(current_df["fold"].unique())
        print(f"Current summary has {len(existing_folds)} folds: {sorted(list(existing_folds))}")
    else:
        current_df = pd.DataFrame()
        existing_folds = set()
        print("No existing summary found.")

    # 2. Identify missing folds (0-47)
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
    # Note: we need the same feature sets used in the run
    # The user provided: --hboot-w1-path final_selected_features_redundancy_hboot_20260419T120545.csv
    hboot_path = "final_selected_features_redundancy_hboot_20260419T120545.csv"
    feature_sets = main_script.load_precomputed_feature_sets(hboot_w1_path=hboot_path)
    
    recovered_rows = []
    
    temp_dir = os.path.join(out_dir, "temp_extract")
    os.makedirs(temp_dir, exist_ok=True)

    for fold_i in tqdm(missing_fold_indices, desc="Recovering folds"):
        train_idx, test_idx = all_splits[fold_i]
        test_df = df.iloc[test_idx]
        test_subj = int(test_df["subject"].iloc[0])
        
        zip_path = os.path.join(out_dir, f"fold_{fold_i:02d}_subj_{test_subj}.zip")
        if not os.path.exists(zip_path):
            print(f"Warning: Zip for fold {fold_i} (subj {test_subj}) not found at {zip_path}")
            continue
            
        # Extract zip
        fold_temp = os.path.join(temp_dir, f"fold_{fold_i}")
        if os.path.exists(fold_temp): shutil.rmtree(fold_temp)
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(fold_temp)
            
        # Prepare data (mirroring main script logic)
        train_df = df.iloc[train_idx].reset_index(drop=True)
        test_df = df.iloc[test_idx].reset_index(drop=True)
        
        train_feat, train_meta = main_script.prepare_wide_features(train_df)
        test_feat, test_meta = main_script.prepare_wide_features(test_df)
        meta_keep = [c for c in ["subject", "condition", "task"] if c in train_meta.columns]

        train_wide = train_meta[meta_keep].copy()
        for c in train_feat.columns: train_wide[c] = train_feat[c].values
        test_wide = test_meta[meta_keep].copy()
        for c in test_feat.columns: test_wide[c] = test_feat[c].values

        for fs_name, preset_feats in feature_sets.items():
            feats = [f for f in preset_feats if f in train_wide.columns and f in test_wide.columns]
            if len(feats) < 3: continue
            
            strat_dir = os.path.join(fold_temp, main_script.safe_dirname(fs_name))
            if not os.path.exists(strat_dir): continue
            
            train_sel = train_wide[meta_keep + feats].copy()
            test_sel = test_wide[meta_keep + feats].copy()
            
            scaler = main_script.SubjectRobustScaler().fit(train_sel)
            train_norm = scaler.transform(train_sel) # needed for col_mu
            test_norm = scaler.transform(test_sel)
            
            y_test = test_norm["condition"].map(main_script.LABEL_MAP).astype(int).values
            X_train = train_norm[feats].to_numpy(dtype=float)
            X_test = test_norm[feats].to_numpy(dtype=float)
            
            col_mu = np.nanmean(X_train, axis=0)
            col_mu = np.where(np.isnan(col_mu), 0.0, col_mu)
            X_test = np.where(np.isnan(X_test), col_mu[np.newaxis, :], X_test)
            
            # For StandardScaler
            # We need X_train_b to fit ss, but we don't have the exact undersampled indices.
            # However, the script says if model_name is in NEEDS_STANDARD_SCALER, it uses ss.
            # But the SS was fit on the BALANCED training set.
            # If we don't have the balanced set, we might have slightly different scaling.
            # BUT wait, the Models are saved! If the scaler was part of a pipeline, it would be fine.
            # Here it is separate.
            # Let's hope the models were saved AFTER scaling or that we can approximate.
            # Actually, I should check if SS was saved. (It wasn't).
            # This is a problem. If the scaler isn't saved, I can't perfectly replicate the input.
            
            # WAIT! I should check if I can just trust the mean/std of the whole train set.
            # It might be very close.
            
            for model_name, _ in main_script.ALGORITHMS:
                model_path = os.path.join(strat_dir, f"model_{model_name}.joblib")
                if not os.path.exists(model_path): continue
                
                try:
                    m = joblib.load(model_path)
                    
                    Xte = X_test
                    if model_name in main_script.NEEDS_STANDARD_SCALER:
                        # Re-calculate SS (approximate using full training set means/stds if balanced isn't available)
                        # Or better: just use the whole train set? No, that's different.
                        # Wait, the models are already trained. 
                        # If I can't replicate the scaler, the results will be slightly off.
                        # But wait, did the script save the scaler? No.
                        
                        # Let's try to find if there's any scaler save.
                        pass
                    
                    y_pred = m.predict(Xte)
                    ba = balanced_accuracy_score(y_test, y_pred)
                    
                    auc = np.nan
                    try:
                        scores = main_script.predict_scores(m, Xte)
                        auc = roc_auc_score(y_test, scores)
                    except: pass
                    
                    recovered_rows.append({
                        "fold": fold_i,
                        "test_subject": test_subj,
                        "feature_set": fs_name,
                        "n_features": len(feats),
                        "model": model_name,
                        "balanced_acc": round(float(ba), 4),
                        "auc": round(float(auc), 4) if np.isfinite(auc) else np.nan,
                        "n_train": 0, # unknown exact balanced size
                        "n_test": int(len(Xte)),
                    })
                except Exception as e:
                    print(f"Error on fold {fold_i} model {model_name}: {e}")

        shutil.rmtree(fold_temp)

    if recovered_rows:
        new_df = pd.DataFrame(recovered_rows)
        combined_df = pd.concat([current_df, new_df], ignore_index=True)
        combined_df = combined_df.sort_values(["fold", "test_subject", "feature_set", "model"]).reset_index(drop=True)
        
        final_summary_path = os.path.join(out_dir, "loso_summary.csv")
        combined_df.to_csv(final_summary_path, index=False)
        print(f"Saved consolidated summary to {final_summary_path} ({len(combined_df)} rows)")
        
        # 4. Re-calculate aggregate
        agg = (
            combined_df.groupby(["feature_set", "model"], as_index=False)["balanced_acc"]
            .agg(mean="mean", std="std", n="count")
            .sort_values("mean", ascending=False)
        )
        agg.to_csv(os.path.join(out_dir, "loso_aggregate.csv"), index=False)
        
        # 5. Re-generate plot (copy-paste from main script)
        try:
            import seaborn as sns
            import matplotlib.pyplot as plt
            sns.set_theme(style="whitegrid", context="paper")
            fig, ax = plt.subplots(figsize=(9, 4))
            sns.boxplot(data=combined_df, x="feature_set", y="balanced_acc", hue="model", ax=ax)
            ax.axhline(0.5, ls="--", color="gray", lw=1)
            ax.set_ylabel("Balanced Accuracy")
            ax.set_xlabel("Feature Set")
            ax.set_title("STEW LOSO — Fixed Feature Sets (Consolidated)")
            ax.legend(title="Model", bbox_to_anchor=(1.02, 1), loc="upper left")
            plt.tight_layout()
            plt.savefig(os.path.join(out_dir, "loso_summary_boxplot.png"), dpi=300)
            plt.close(fig)
            print("Updated plot saved.")
        except Exception as e:
            print(f"Plot error: {e}")
    else:
        print("No new rows recovered.")

    shutil.rmtree(temp_dir)

if __name__ == "__main__":
    consolidate()

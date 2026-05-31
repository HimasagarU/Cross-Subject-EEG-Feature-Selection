Here is the full, detailed implementation plan.

***

# SAM40 Validation Implementation Plan
**Goal:** Transfer SAM40 `hboot-w1` features → LOSO classify + hboot validate on SAM40

***

## Step 0 — Understand the Raw Data Layout

```
SAM40/
├── filtered_data/
│   ├── Relax_sub_1_trial1.mat
│   ├── Relax_sub_1_trial2.mat
│   ├── Relax_sub_1_trial3.mat
│   ├── Stroop_sub_1_trial1.mat ...
│   ├── Arithmetic_sub_1_trial1.mat ...
│   ├── Mirror_image_sub_1_trial1.mat ...
│   └── ... × 40 subjects × 4 tasks × 3 trials = 480 .mat files
├── scales.xls          ← subjective stress ratings 1–10 per task per trial
└── Coordinates.locs    ← electrode positions
```

Each `.mat` file = one 25-second trial. The active implementation now applies the same
staged SAM40 preprocessing flow (PreICA -> ICA -> AutoReject) for consistency.

**Label mapping for your pipeline:**
```python
CONDITION_MAP = {
    "relax":      "lo",   # baseline
    "stroop":     "hi",
    "arithmetic": "hi",
    "mirror":     "hi",
}
TASK_MAP = {
    "relax":      "relax",
    "stroop":     "stroop",
    "arithmetic": "arithmetic",
    "mirror":     "mirror",
}
```

***

## Step 1 — Write `sam40_preprocessing.py`

Use the same staged flow as SAM40 preprocessing, with SAM40-specific Stage0 input parsing.

```python
# KEY DIFFERENCES FROM sam40_preprocessing.py:
# 1. Stage0 reads SAM40 .mat matrices and writes *_raw.fif
# 2. Stage1/2/3 reuse the SAM40 processing logic (PreICA, ICA, AutoReject)
# 3. File naming keeps SAM40 task/trial tokens for downstream parsing
# 4. Label = condition derived from filename
# 5. task column = stroop / arithmetic / mirror / relax

def parse_filename(fname):
    # e.g. "sub12_stroop_2.set" → subject=12, task="stroop", trial=2
    parts = Path(fname).stem.split("_")
    subject = int(parts[0].replace("sub",""))
    task    = parts [mne](https://mne.tools/stable/auto_tutorials/io/20_reading_eeg_data.html)          # relax / stroop / arithmetic / mirror
    trial   = int(parts [github](https://github.com/mne-tools/mne-python/issues/2672))
    condition = "lo" if task == "relax" else "hi"
    return subject, task, trial, condition

def load_and_epoch_file(set_path, epoch_len_sec=5.0):
    raw = mne.io.read_raw_eeglab(set_path, preload=True, verbose=False)
    # Apply notch at 50 Hz (same as SAM40 — India = 50 Hz grid)
    raw.notch_filter(50.0, verbose=False)
    # Bandpass 1–45 Hz
    raw.filter(1.0, 45.0, verbose=False)
    # Re-reference to average
    raw.set_eeg_reference("average", projection=False, verbose=False)
    # Sub-epoch: 25s → 5× 5s non-overlapping
    sfreq   = raw.info["sfreq"]          # 128 Hz
    n_samps = int(epoch_len_sec * sfreq) # 640 samples
    data    = raw.get_data()             # (32, n_times)
    n_epochs = data.shape [mne](https://mne.tools/stable/auto_tutorials/io/20_reading_eeg_data.html) // n_samps
    epochs  = [data[:, i*n_samps:(i+1)*n_samps] for i in range(n_epochs)]
    return epochs  # list of (32, 640) arrays
```

**Output:** Save per-subject `.fif` epochs files, structured same as SAM40 preprocessed output.

***

## Step 2 — Write `sam40_feature_extraction.py`

**Reuse `sam40_feature_extraction.py` entirely** — call `process_file_optimized()` on SAM40 epochs. The only change is the region grouping for 32 channels.

```python
# SAM40 has 32 channels vs SAM40's 14
# Update REGION_GROUPS for new channels:
SAM40_REGION_GROUPS = {
    "frontal":       ["Fp1","Fp2","F7","F8","F3","F4","FZ"],
    "frontocentral": ["FC1","FC2","FC5","FC6","FT9","FT10"],
    "central":       ["CZ","C3","C4"],
    "temporal":      ["T7","T8"],
    "parietal":      ["P3","P4","P7","P8","PZ","CP1","CP2","CP5","CP6"],
    "occipital":     ["O1","O2","OZ","PO9","PO10"],
}

# IMPORTANT: After extraction, identify which feature columns
# exist in BOTH SAM40 and SAM40 feature tables
# Format: {feature}_{channel}
# SAM40 channels: AF3,AF4,F7,F8,F3,F4,FC5,FC6,T7,T8,P7,P8,O1,O2
# SAM40 channels: 32 channels — superset of SAM40 channels mostly
# Shared channels: F7,F8,F3,F4,FC5,FC6,T7,T8,P7,P8,O1,O2
#                  (AF3,AF4 may differ — check SAM40 montage)
```

**Output:** `sam40_features_enhanced.parquet` — same schema as SAM40 parquet, with `task` column populated.

***

## Step 3 — Channel Compatibility Check (Critical)

Before doing anything else, run this after both feature tables exist:

```python
import pandas as pd

sam40_feats  = pd.read_csv("Features/Wasserstein/selected_features_w1.csv")["feature"].tolist()
sam40_df    = pd.read_parquet("Raw_SAM40/sam40_features_enhanced.parquet")
sam40_cols  = sam40_df.columns.tolist()

# Check which SAM40 hboot-w1 features exist in SAM40
hboot_feats = pd.read_csv(
    "Features/Biomarker/Validation/w1/final_selected_features_w1_hboot.csv"
)["feature"].tolist()

transferable = [f for f in hboot_feats if f in sam40_cols]
missing      = [f for f in hboot_feats if f not in sam40_cols]

print(f"SAM40 hboot-w1 features : {len(hboot_feats)}")
print(f"Transferable to SAM40  : {len(transferable)}")
print(f"Missing (channel gap)  : {len(missing)}")
print(f"Missing features       : {missing[:10]}")
```

**Decision rule:**
- If `transferable ≥ 10` → proceed with transfer features
- If `transferable < 10` → fall back to feature-name-only match (drop channel suffix, match by feature type), or report as a limitation

***

## Step 4 — Write `sam40_loso_classification.py`

**Reuse `sam40_standard_loso_classification.py` almost entirely.** Key differences:

```python
# CHANGE 1: Feature sets — only transferable SAM40 features
# No redundancy-pruned set for SAM40 (that's SAM40-specific)
# No w1 set for SAM40 (W1 ranking was done on SAM40)
# Feature sets:
FEATURE_SETS_SAM40 = {
    "sam40-hboot-w1":          transferable_hboot_feats,   # PRIMARY
    "sam40-w1":                transferable_w1_feats,       # comparison
    "sam40-redundancy-pruned": transferable_redundancy_feats, # baseline
}

# CHANGE 2: SubjectRobustScaler — fit on "relax" (lo) epochs
# Same fix as SAM40 — fit scaler using condition=="lo" only
sub_base = X_df[(X_df["subject"] == s) & (X_df["condition"] == "lo")][self.feat_cols]

# CHANGE 3: Multi-task — run LOSO on pooled (all tasks vs relax)
# Keep "task" column in metadata for Stouffer use in hboot
# For classification: condition = hi/lo regardless of task
# For hboot: task = stroop / arithmetic / mirror (3 separate tasks)

# CHANGE 4: Epoch counts per subject will differ — 
# relax: 3 trials × 5 sub-epochs = 15 lo epochs per subject
# each task: 3 trials × 5 sub-epochs = 15 hi epochs per subject × 3 tasks = 45 hi total
# → undersample hi to match lo count (15) in each fold for balance
```

**Output:** `sam40_loso_summary.csv`, `sam40_loso_aggregate.csv`, `sam40_loso_boxplot.png`

***

## Step 5 — Write `sam40_hboot_validation.py`

**Reuse `sam40_biomarker_stat_validation.py` almost entirely.** Key differences:

```python
# CHANGE 1: Candidate features = SAM40 transferable features (not re-discovered)
# Pass them directly via --candidate-mode with a custom path

# CHANGE 2: Tasks = ["stroop", "arithmetic", "mirror"]
# Stouffer combination now combines 3 p-values per feature per fold
# Feature passes only if significant across ALL 3 tasks
# This is where Stouffer combination is genuinely meaningful

# CHANGE 3: Baseline condition = "relax" (not "lo" string — update COND_LO)
COND_HI = "hi"
COND_LO = "lo"   # already mapped in preprocessing — no change needed

# CHANGE 4: Output dir = Raw_SAM40/Biomarker/Validation/
# So SAM40 and SAM40 validation outputs stay separate

# CHANGE 5: Report survival rate of SAM40 features on SAM40
# This is the KEY metric for the paper:
# "X of Y SAM40-discovered biomarkers survive hboot on SAM40"
```

**Output:** `sam40_final_selected_features_w1_hboot.csv` — the features that survive on SAM40.

***

## Step 6 — Cross-Dataset Analysis Script

Write a short `compare_sam40_sam40.py` that produces your paper's main result table:

```python
import pandas as pd

sam40_hboot = set(pd.read_csv("sam40_final_features.csv")["feature"])
sam40_hboot = set(pd.read_csv("sam40_final_features.csv")["feature"])

intersection = sam40_hboot & sam40_hboot
union        = sam40_hboot | sam40_hboot

print(f"SAM40 hboot-w1 features     : {len(sam40_hboot)}")
print(f"SAM40 survived features    : {len(sam40_hboot)}")
print(f"Common to both datasets    : {len(intersection)}")
print(f"Transfer survival rate     : {len(sam40_hboot)/len(sam40_hboot)*100:.1f}%")
print(f"\nIntersection features:")
for f in sorted(intersection):
    print(f"  {f}")
```

**Output:** `cross_dataset_analysis.csv` — the intersection features are your **dataset-invariant biomarkers** — the strongest claim in your paper.

***

## Full Execution Order

```
SAM40 (already done)                SAM40 (new)
──────────────────                 ─────────────────────────────────────
1. sam40_preprocessing.py      
2. sam40_feature_extraction.py 
3. sam40_redundancy_pruning.py 
4. sam40_wasserstein.py        
5. sam40_hboot_validation.py   
   → hboot-w1 feature list ──────► 
                                   6.  sam40_preprocessing.py
                                   7.  sam40_feature_extraction.py
                                   8.  [channel_compatibility_check.py]
                                   9.  sam40_loso_classification.py
                                   10. sam40_hboot_validation.py
                                   11. compare_sam40_sam40.py
                                       → paper result table
```

***

## New Files to Create (Summary)

| File | Based on | Changes |
|---|---|---|
| `sam40_preprocessing.py` | `sam40_preprocessing.py` | `.mat` Stage0 reader + full Stage1/2/3 (PreICA, ICA, AutoReject), SAM40 filename/task parsing |
| `sam40_feature_extraction.py` | `sam40_feature_extraction.py` | 32-channel region map, same feature functions |
| `sam40_loso_classification.py` | `sam40_standard_loso_classification.py` | Transfer feature sets only, multi-task epoch balancing |
| `sam40_hboot_validation.py` | `sam40_biomarker_stat_validation.py` | 3-task Stouffer, transfer features as candidates |
| `compare_sam40_sam40.py` | New | Intersection/survival analysis, paper table generator |

***

## Key Numbers for the Paper

After running everything, your paper reports:

| Metric | Where it comes from |
|---|---|
| SAM40 LOSO BA (mean ± std) | `sam40_loso_aggregate.csv` |
| SAM40 LOSO BA (mean ± std) | `sam40_loso_aggregate.csv` |
| SAM40 hboot features | `sam40_final_selected_features.csv` → count |
| SAM40 hboot survival rate | `sam40_final_features` / `sam40_hboot_features` × 100% |
| Cross-dataset intersection | `compare_sam40_sam40.py` output |
| Feature types in intersection | Manual inspection → e.g. "alpha band power, frontal theta" |
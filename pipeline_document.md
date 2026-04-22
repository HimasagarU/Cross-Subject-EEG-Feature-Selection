# STEW EEG Workload Detection — Full Pipeline Design Document

## Overview

This document describes the complete end-to-end pipeline for cross-subject mental workload detection using the STEW (Simultaneous Task EEG Workload) dataset. The pipeline proceeds through six sequential stages: preprocessing, feature extraction, redundancy pruning, Wasserstein-based feature ranking, statistical biomarker validation, and LOSO classification. The central research goal is to identify EEG features that robustly discriminate high (hi) vs. low (lo) mental workload **across subjects** — features that are generalizable, not subject-specific noise.

***

## Stage 1 — Preprocessing (`stew_preprocessing.py`)

### What it does

The raw STEW dataset consists of `.txt` matrix files (14-channel EMOTIV EPOC EEG, 128 Hz) and a `ratings.txt` file with self-reported workload ratings. Preprocessing converts these into clean, epoched MNE `.fif` files ready for feature extraction.

### Stages

| Sub-stage | Operations |
|-----------|-----------|
| Stage 0 | Load `.txt` → convert to µV → save as raw `.fif` |
| Stage 1 | DC removal, bad channel detection, notch filter (50/60 Hz), band-pass (1–45 Hz), CAR (Common Average Reference) |
| Stage 2 | ICA fitting (infomax), optional ICLabel artifact rejection (eye, muscle, heart, line noise components) |
| Stage 3 | Apply ICA, interpolate bad channels, 5-second non-overlapping epochs, AutoReject for epoch quality control |

### Outputs

- `Preprocessed/FinalData/subXXhi-final-epo.fif` and `subXXlo-final-epo.fif`
- QC manifests and SNR logs per file

### Labels

- `hi` = 1 (high workload, simultaneous task condition)
- `lo` = 0 (low workload, resting/baseline condition)
- Self-ratings from `ratings.txt` are preserved as metadata but are NOT used as training labels

### Design Rationale

Using 5-second non-overlapping epochs balances temporal resolution and stationarity. ICA + ICLabel removes physiological artifacts in an automated, reproducible way. AutoReject handles remaining epoch-level artifacts without manual thresholding.

***

## Stage 2 — Feature Extraction (`stew_feature_extraction.py`)

### What it does

For each 5-second epoch and each of the 14 EEG channels, a comprehensive set of time-domain, frequency-domain, and complexity features is computed. Additionally, spatial features (cross-channel band power, hemispheric asymmetry, frontal-parietal ratios) are computed per epoch and merged.

### Feature Categories

| Category | Features |
|----------|---------|
| **Statistical / Temporal** | RMS, skewness, kurtosis, line length, zero-crossing rate, Hjorth parameters (activity, mobility, complexity) |
| **Spectral** | Absolute/relative band power (δ, θ, α, β, γ), spectral entropy, spectral slope, spectral centroid, SEF95, median frequency, peak alpha frequency, Rényi entropy, Tsallis entropy |
| **Band Ratios** | θ/β, θ/α, γ/α, engagement index (β/(θ+α)), relaxation index (θ/δ), fatigue index ((θ+α)/β), sleepiness index (δ/θ) |
| **Complexity / Nonlinear** | Higuchi FD, Katz FD, Petrosian FD, LZC, permutation entropy, sample entropy |
| **TKEO** | TKEO mean (broadband), TKEO-θ, TKEO-α, TKEO-β |
| **Spatial** | Frontal θ/β means, frontal-parietal α ratio, left-right hemispheric asymmetry (log-ratio) in θ, α, β |

### Output

- `Features/stew_features_enhanced.parquet` — narrow format: one row per (epoch × channel), metadata columns included
- The table is later pivoted to wide format (one row per epoch) in downstream scripts

### Design Rationale

Rich feature sets avoid premature commitment to specific biomarkers. Redundancy is handled in the next stage rather than at extraction time. Spatial features capture cross-channel interactions (e.g., frontal-parietal asymmetry) that per-channel features miss. Riemannian features are extracted optionally but are excluded from the Wasserstein pipeline by default due to their very different scale and distributional properties.

***

## Stage 3 — Redundancy Pruning (`stew_redundancy_pruning_exploratory.py`)

### What it does

Reduces the feature set from hundreds of correlated features to a compact, non-redundant set using unsupervised hierarchical clustering on Spearman correlation distance.

### Method

1. Pivot to wide format (epochs × features)
2. Subject-wise baseline normalization: z-score each subject's features using their own `lo` (baseline) epochs — this removes between-subject scale differences without leaking condition information
3. Compute pairwise Spearman correlation → distance matrix: $$d_{ij} = 1 - |\rho_{ij}|$$
4. Hierarchical clustering (average linkage)
5. Adaptive threshold search: find the largest threshold $$t \in [0.05, 0.30]$$ such that the number of clusters ≥ `MIN_FEATURES_AFTER_PRUNING` (default 30) — i.e., use the maximum pruning level that still retains at least 30 features
6. Select one medoid per cluster (the feature with minimum average distance to all cluster members)

### Design Rationale

The max-0.30 threshold cap is deliberate: it ensures features that share ≥70% of their variance (|ρ| ≥ 0.70) are grouped together, but does not over-cluster. Medoid selection preserves the most representative (central) feature in each redundancy group. Adaptive threshold finds the strongest feasible pruning — not the weakest.

### Output

- `Features/Redundancy/selected_features_redundancy_pruned.csv` — the baseline feature set for all downstream steps
- `pruning_cluster_info.csv`, dendrogram plot, correlation/distance matrices

### Role in Pipeline

The redundancy-pruned set is the **baseline feature set** for classification. All Wasserstein and statistical steps operate on this set as input.

***

## Stage 4 — Wasserstein Feature Ranking (`stew_cross_subject_wasserstein_exploratory.py`)

### Goal

Rank the redundancy-pruned features by how well they separate hi vs. lo **AND** how stable they are across subjects. Features that separate conditions but are highly subject-variable are less useful for cross-subject generalization.

### Core Metric: J Score

For each feature $$f$$:

$$ \delta_{\text{shift}}(f) = \frac{1}{2} \left[ \overline{W_1^{\text{hi-hi pairs}}}(f) + \overline{W_1^{\text{lo-lo pairs}}}(f) \right] $$

$$ \delta_{\text{sep}}(f) = \frac{1}{|S|} \sum_{s \in S} W_1\bigl(F^{\text{hi}}_s, F^{\text{lo}}_s\bigr) $$

$$ J(f) = \frac{\delta_{\text{shift}}(f)}{\delta_{\text{sep}}(f) + \varepsilon} $$

- **δ_shift**: how much the feature drifts across subjects within the same condition (hi-hi pairs AND lo-lo pairs) — measures subject noise
- **δ_sep**: paired within-subject distance between hi and lo epochs, averaged over subjects — measures condition discriminability without confounding with subject effects
- **J < 1**: class separation exceeds subject drift → feature is a generalizable discriminator

All features are **z-score normalized** before computing distances so different feature types (power in µV² vs. entropy in nats) are on comparable scales.

### W1 (1D, per-feature)

Computes J for each feature independently using the 1D Wasserstein distance (earth mover's distance between two 1D distributions). Fast and interpretable per feature.

### SWD (Multivariate, per-region and per-feature)

Sliced Wasserstein Distance operates on groups of features jointly (per brain region: frontal, frontocentral, temporal, parietal, occipital). It projects the multivariate distributions onto random directions and averages 1D Wasserstein distances. In the fixed pipeline, **SWD is also computed per-feature** (as 1D SWD = W1 on z-scored data), giving each feature its own independent score rather than inheriting a region-level score.

### Is SWD Useful?

SWD at the region level captures correlations between features within a region — it answers: "does this brain region, as a whole, generalize well across subjects?" This is complementary to per-feature W1 because:
- A feature might score well individually but its neighbors in the same region may be noisy (W1 misses this)
- SWD region scores can be used to down-weight features from poorly generalizing brain regions
- However, **for feature selection in classification**, per-feature W1 is more directly actionable

The SWD region output is most useful as a **diagnostic/interpretability tool** to understand which brain regions are stable across subjects. For feature selection going into classification, the per-feature W1 ranking is the primary selection criterion.

### Selection Rule

Features are retained if:
- `delta_sep ≥ max(q25, 0.5 × median(delta_sep))` — both relative (top 75%) and absolute floor
- `J < 1.0` — condition separation exceeds subject drift

### Outputs

- `selected_features_w1.csv` — W1-selected features
- `selected_features_swd.csv` — SWD-selected features (per-feature, not region-inherited)
- `w1_full_metrics.csv`, `swd_feature_metrics.csv`, `swd_region_metrics.csv`

***

## Stage 5 — Statistical Biomarker Validation (`stew_biomarker_stat_validation.py`)

### Goal

Statistically validate whether the Wasserstein-selected features are genuinely significant (not just ranked high by noise), using a leakage-safe LOSO design with hierarchical bootstrap and BH-FDR correction.

### Method

For each candidate feature, across all LOSO folds:

1. **Leave one subject out** as test (never used in the statistical test)
2. On training subjects, run **hierarchical bootstrap (hboot)**:
   - Level 1: resample subjects with replacement
   - Level 2: resample epochs within each resampled subject
   - Compute Hedges' g (effect size) on each bootstrap sample
   - p-value derived from the null distribution (bootstrap distribution shifted to zero)
3. Combine across tasks using **Stouffer's Z method** (in STEW there is only one task `stew`, so this reduces to identity — Stouffer is there for compatibility with multi-task datasets)
4. Aggregate across LOSO folds: compute median p-value and **survival rate** (fraction of folds where the feature passes p < 0.05)
5. Apply **BH-FDR correction** (q < 0.05) on median p-values
6. Final selection requires: FDR significant AND survival rate ≥ 0.75 AND |Hedges' g| ≥ MIN_EFFECT_SIZE

### Key Design Decisions

- **hboot only** (not Wilcoxon) for both W1 and SWD selected features — Wilcoxon is a fallback within the code but the primary test is hboot
- **LOSO resampling** (repeated random resamples of the subject-LOSO loop) provides more stable estimates than a single LOSO pass, especially when subject count is small (STEW has ~48 subjects)
- **Robustness threshold** of 0.75 means a feature must pass in 75% of LOSO folds — not just on average but consistently across subjects

### Outputs

- `final_selected_features_{tag}_{method}_{ts}.csv` — features passing all three criteria
- `fdr_only_features_...csv`, `fdr_survival_features_...csv`, `fdr_effect_features_...csv` — intermediate filtered sets
- `loso_summary_...csv`, `loso_fold_results_...csv` — full fold-level results for inspection
- Run separately for W1-selected and SWD-selected input feature lists

***

## Stage 6 — LOSO Classification (`stew_standard_loso_classification.py`)

### Goal

Compare all feature set candidates head-to-head in a proper LOSO cross-validation using four classifiers (SVM-RBF, Random Forest, LDA, KNN).

### Feature Sets Tested

| Set Name | Description |
|----------|-------------|
| `redundancy-pruned` | Baseline: all medoid features from Stage 3 |
| `w1` | Wasserstein W1-selected features (Stage 4 output) |
| `swd` | Wasserstein SWD-selected features (Stage 4 output) |
| `hboot-w1` | W1 features that also pass hboot statistical validation (Stage 5 output) |
| `hboot-swd` | SWD features that also pass hboot statistical validation (Stage 5 output) |
| `hboot-w1 union hboot-swd` | Union of validated W1 and SWD sets |
| `hboot-w1 intersection hboot-swd` | Intersection of validated W1 and SWD sets |

### Protocol per Fold

1. Leave one subject out as test
2. On training set:
   - Per-subject z-score normalization using lo epochs as baseline
   - **No additional feature selection** — the precomputed feature sets are used directly
3. Balance classes (undersample majority)
4. Standardize (StandardScaler fit on balanced train, apply to test)
5. Train each of 4 classifiers (SVM, RF, LDA, KNN)
6. Evaluate on held-out subject: balanced accuracy, AUC, confusion matrix
7. Save fold artifacts (models, confusion matrices, selected feature lists)

### Key Design Decision: No In-Fold Wasserstein

The classification script does **not** re-run Wasserstein ranking inside each fold. The precomputed global feature sets (from Stages 4 and 5) are used directly. This is intentional:
- The Wasserstein and statistical steps are **exploratory/global** and are marked as such in the code warnings
- A proper leakage-safe pipeline would re-run feature selection within each fold — this is acknowledged in the code comments
- The current design is valid for **comparative benchmarking** of feature sets, not for production deployment

### Outputs

- `loso_summary.csv` — per-fold, per-feature-set, per-model balanced accuracy and AUC
- `loso_aggregate.csv` — mean/std across folds, grouped by feature set and model
- `loso_summary_boxplot.png` — visualization of results

***

## Cross-Dataset Validation Plan

### Motivation

STEW is a single dataset with a specific population and recording setup. Validating selected biomarkers on other datasets establishes that the features capture a generalizable cognitive phenomenon, not STEW-specific artifacts.

### Target Datasets

| Dataset | EEG Channels | Task | Labels |
|---------|-------------|------|--------|
| STEW | 14 (EMOTIV EPOC) | Simultaneous tasks | hi/lo (binary) |
| DEAP | 32 channels | Video watching | Arousal/Valence (continuous → binary thresholded) |
| SEED-IV | 62 channels | Film clips | 4 emotions → binary (high/low arousal) |
| PhysioNet EEG Motor | 64 channels | Motor imagery + rest | Active/rest → proxy workload |

### Validation Strategy

1. **Feature overlap check**: check which of the STEW-selected features (by name) exist in the external dataset's feature table after the same extraction pipeline
2. **Transfer test**: train on all STEW subjects using selected features, test on external dataset subjects — zero-shot cross-dataset transfer performance
3. **Within-dataset LOSO**: run the same pipeline from scratch on the external dataset and compare which features are selected — overlap of top-ranked features is evidence of generalizability
4. **Effect size comparison**: compute Hedges' g for selected features in external datasets — consistent large effect sizes across datasets confirm biomarker status

### Expected Challenge

Channel mismatches between datasets (14 vs 32 vs 62 channels) mean that channel-specific features (e.g., `T7_spec_entropy`) may not directly transfer. **Spatial/regional features and band-ratio features are more likely to generalize** since they summarize regions rather than specific channels. This is one reason spatial feature computation is included in Stage 2.

***

## Application Context

### Primary Application: Passive Mental Workload Monitoring

The pipeline is designed for **passive, real-time workload estimation** — detecting cognitive overload without requiring user input. Applications include:

- **Adaptive UX**: interfaces that reduce information density when workload is detected as high
- **Operator safety**: alerting systems for pilots, drivers, surgeons approaching cognitive limits
- **Learning analytics**: detecting when students are overloaded during e-learning sessions
- **Neurofeedback**: real-time feedback loops that train users to regulate their own workload

### Why Cross-Subject Generalization Matters

An EEG-based workload detector that works only for the subjects it was trained on has limited real-world utility — it would require per-user calibration (expensive, impractical). The J-score ranking and LOSO evaluation are explicitly designed to select features and evaluate models that work on **unseen subjects**, which is the deployment-relevant evaluation.

***

## Pros and Cons of the Pipeline

### Pros

- **Biologically grounded features**: all features have EEG neuroscience rationale (α suppression, frontal θ increase, engagement index, etc.)
- **No data leakage in classification**: LOSO ensures the test subject is never seen during training; normalization is fit only on training data
- **Redundancy control before Wasserstein**: pruning first reduces the multiple-comparisons burden in the Wasserstein step
- **Dual validation**: Wasserstein ranking + statistical hboot validation provides two independent lines of evidence before classification
- **Comprehensive feature set comparison**: 7 feature sets × 4 classifiers × N folds gives a thorough comparative picture
- **Exploratory annotations**: all global steps are clearly marked as exploratory, preventing accidental misuse

### Cons / Limitations

- **Global Wasserstein is not fold-local**: the Wasserstein ranking uses all subjects, so selected features have mild information about all test subjects — acknowledged as exploratory only, not leakage-safe for publication claims
- **STEW has only one task label** (`stew`): Stouffer combination across tasks is a no-op, reducing the "task-invariant" claim; cross-dataset validation partially addresses this
- **Small subject count** (~48 subjects): LOSO estimates are noisy; repeated resampling in the statistical stage partially compensates
- **Channel mismatch limits transfer**: EMOTIV EPOC's 14 channels don't overlap perfectly with research-grade 64-channel systems
- **SWD region score is an aggregate**: a region can have a low J because one bad feature drags it down; per-feature W1 is a cleaner signal for individual feature selection

***

## Pipeline Data Flow Summary

```
Raw .txt EEG files (STEW Dataset/)
        │
        ▼ stew_preprocessing.py
Preprocessed/FinalData/subXXhi-final-epo.fif
Preprocessed/FinalData/subXXlo-final-epo.fif
        │
        ▼ stew_feature_extraction.py
Features/stew_features_enhanced.parquet
(narrow: epochs × channels, ~100+ features per channel)
        │
        ▼ stew_redundancy_pruning_exploratory.py
Features/Redundancy/selected_features_redundancy_pruned.csv
(baseline set, 30+ medoid features, non-redundant)
        │
        ▼ stew_cross_subject_wasserstein_exploratory.py
Features/Wasserstein/selected_features_w1.csv
Features/Wasserstein/selected_features_swd.csv
(features with J < 1 and delta_sep above threshold)
        │
        ▼ stew_biomarker_stat_validation.py (run on w1 set AND swd set)
Features/Biomarker/Validation/w1/final_selected_features_w1_hboot_*.csv
Features/Biomarker/Validation/swd/final_selected_features_swd_hboot_*.csv
(statistically validated, FDR-corrected, robust across LOSO folds)
        │
        ▼ stew_standard_loso_classification.py
Features/Biomarker/ClassifierTraining/TrainingLogs/loso_summary.csv
(all 7 feature sets × 4 classifiers × N folds compared)
```
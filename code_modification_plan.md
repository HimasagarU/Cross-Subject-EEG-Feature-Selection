# STEW Pipeline — Code Modification Plan

## Overview

This document audits each script in the STEW pipeline and specifies exactly what needs to be changed, removed, or fixed. Changes are grouped by script and categorized as **Bug Fix**, **Design Fix**, **Cleanup**, or **Structural**.

***

## Script 1 — `stew_preprocessing.py`

### Status: Mostly correct, minor cleanup needed

#### Issues Found

| # | Category | Location | Issue | Fix |
|---|----------|----------|-------|-----|
| P1 | Cleanup | `COARSE_REJECT_THRESHOLD_V = None` | Coarse reject is disabled by default with a comment about "minimal STEW preprocessing" but the code path is still present and tested. If it is never used, it adds dead code complexity. | Either set a sensible default (e.g., 200e-6) or remove the coarse reject block and the `COARSE_REJECT_THRESHOLD_V` constant entirely. |
| P2 | Cleanup | `ENABLE_BAD_CHANNEL_DETECTION = False` | Bad channel detection is hard-disabled. The EMOTIV EPOC headset with a rigid cap rarely has bad channels, but the detection code is present and adds noise. | Keep the constant but add a docstring explaining why it is disabled for STEW. |
| P3 | Design Fix | `run_session_qc()` function | QC is defined as a function that runs independently but is called after Stage 3 only if explicitly invoked — it is not called in `main()`. | Add a call to `run_session_qc()` inside `main()` after Stage 3 completes, so QC output is always generated in the standard run. |
| P4 | Cleanup | `NOTCH_FREQS = (50, 60)` | Both 50 Hz and 60 Hz notch filters are applied regardless of recording location. STEW is a Singapore dataset — 50 Hz is the local power line frequency; 60 Hz is irrelevant. | Set `NOTCH_FREQS = (50,)` for STEW. Add a comment explaining the choice. |
| P5 | Bug Fix | `calculate_notch_residual_db` called as both `notch_residual` and `robust_snr` | `calculate_robust_snr_db` is a wrapper that calls `calculate_notch_residual_db` and is documented as an SNR function, but `calculate_notch_residual_db` already returns a notch SNR. The naming is misleading and both are saved to the QC CSV under different names. | Consolidate to one function named `calculate_notch_snr_db`. Remove `calculate_robust_snr_db`. Update all callsites. |

#### No Structural Changes Needed

The 4-stage flow (Stage 0-3) is correct and well-designed. AutoReject + ICA pipeline is appropriate for STEW.

***

## Script 2 — `stew_feature_extraction.py`

### Status: Correct, but has one important design issue and cleanup needed

#### Issues Found

| # | Category | Location | Issue | Fix |
|---|----------|----------|-------|-----|
| F1 | Design Fix | `ENABLE_RIEMANN_FEATURES = False` | Riemannian features are disabled at extraction time but the constant exists, implying they might be enabled. However, **all downstream scripts explicitly strip RIEM__ columns**. This double-handling is confusing. | Remove the Riemannian feature code entirely from extraction, or keep it disabled and add a comment: "RIEM features are excluded in all downstream steps; do not enable without updating wasserstein, pruning, and classification scripts." |
| F2 | Cleanup | `compute_baseline_stats_from_df()` | Computes baseline statistics and saves to `stew_baseline_stats.json` but this file is never consumed by any downstream script. | Remove `compute_baseline_stats_from_df()` and the `baseline_stats` save block in `main()`. |
| F3 | Bug Fix | `compute_spatial_features()` asymmetry calculation | The log-ratio asymmetry formula `log(right) - log(left)` is computed but if either power is ≤ 0 (which can happen after normalization or in low-SNR epochs), the result is `nan` and no fallback is applied. | Add explicit `if left_power > 0 and right_power > 0` guards (already partially present) and standardize to return 0.0 (symmetric) rather than NaN as the fallback, with a comment explaining the choice. |
| F4 | Design Fix | `compute_features_for_epoch()` — `sample_entropy` implementation | Sample entropy is O(n²) per epoch and is computed in pure Python. For 640 samples per epoch × 14 channels × ~6000 epochs, this is extremely slow without Numba. | Ensure Numba is a hard requirement for production runs, or replace `sample_entropy` with a scipy/antropy implementation that is vectorized. Add a warning if Numba is not available and `sample_entropy` falls back to the slow path. |
| F5 | Cleanup | `rows` and `epoch_spatial_rows` in `process_file_optimized()` | Both lists are built and returned as separate DataFrames which are then concatenated separately in `main()`. The spatial features are merged after concatenation via a join. This is fragile — if `unique_id` construction differs between the two DataFrames, the join silently produces NaN rows. | Merge spatial features into the main DataFrame **inside** `process_file_optimized()` before returning, so a single DataFrame per file is returned and no external join is needed. |

***

## Script 3 — `stew_redundancy_pruning_exploratory.py`

### Status: Mostly correct after recent fix; one issue remains

#### Previously Fixed (in `stew_standard_loso_classification.py`)

The classification script has its own redundancy pruning function `redundancy_prune()` that uses `find_threshold()` which was fixed to select the **strongest feasible threshold** (largest t ≥ MIN_FEATURES_PRUNED) rather than the weakest. This fix should also be verified in the standalone exploratory script.

#### Issues Found

| # | Category | Location | Issue | Fix |
|---|----------|----------|-------|-----|
| R1 | Bug Fix | `find_optimal_threshold()` in the exploratory script | The exploratory script iterates thresholds and breaks at the first feasible t — i.e., the **weakest** pruning (smallest t satisfying the min-features constraint). The classification script was already fixed to use the **strongest** (largest) feasible t. | Fix to match: iterate all thresholds, record all feasible ones, and return the last (largest) feasible t. Pattern: `best_t = t` inside loop, no `break`. |
| R2 | Design Fix | `PRUNING_THRESH_RANGE = (0.05, 0.30)` | The max cap of 0.30 is correct and intentional (features with |ρ| ≥ 0.70 are grouped). But the step size `PRUNING_THRESH_STEP = 0.01` combined with the range means 25 threshold values are tested. For very large feature matrices, this is 25 full hierarchical clusterings — potentially slow. | Add a note in the docstring. Optionally add a `--fast` flag that uses step 0.05. |
| R3 | Cleanup | `get_git_commit()` | Calls `git rev-parse HEAD` via subprocess. This will fail silently in environments without git or without a git repository. | Wrap in `try/except` (already done) — keep as-is but ensure the manifest records `"unknown"` cleanly without printing a warning to stdout. |
| R4 | Cleanup | Numpy save of correlation/distance matrices | `np.save(corr_matrix.npy)` and `np.save(dist_matrix.npy)` save dense matrices that can be very large (e.g., 500×500 features → 2MB each). They are not consumed by any downstream script. | Remove these saves or make them optional with a `--save-matrices` flag. |

***

## Script 4 — `stew_cross_subject_wasserstein_exploratory.py`

### Status: All critical bugs fixed in the updated version (see separate fix document)

For completeness, the fixes applied to this script are summarized:

| # | Fix Applied | Description |
|---|-------------|-------------|
| F1 | `delta_shift` symmetry | Now averages hi-hi AND lo-lo pair drifts |
| F2 | Paired `delta_sep` | Now per-subject paired W1(hi, lo), not global pooled |
| F3 | Z-score normalization | Applied before all W1/SWD computations |
| F4 | Absolute `delta_sep` floor | `max(q25, 0.5 × median)` instead of just q25 |
| F5 | True per-feature SWD | Each feature gets its own 1D score, not region-inherited |
| F6 | Lo-lo pairs | Separate eligible lo subject pool and lo-lo pairs |
| F7 | Region seeds | Deterministic hash-based seeds instead of magic offsets |

#### Remaining Design Question: Is SWD Necessary?

The per-feature SWD after fix F5 is mathematically identical to W1 (since 1D SWD = 1D W1 on z-scored data). The only distinct SWD output is the **region-level multivariate SWD** (`swd_region_metrics.csv`).

**Recommendation**: Keep both. W1 is the primary per-feature ranking. SWD region metrics are a diagnostic output showing which brain regions generalize across subjects — this is scientifically valuable even if it does not directly select features for classification.

***

## Script 5 — `stew_biomarker_stat_validation.py`

### Status: Largely correct; several issues found

#### Issues Found

| # | Category | Location | Issue | Fix |
|---|----------|----------|-------|-----|
| B1 | Design Fix | `STATS_METHODS = ["hboot", "wilcoxon"]` | Per your specification, **only hboot** should be used for both W1 and SWD inputs. Wilcoxon is currently run separately, doubling compute time and producing redundant outputs. | Change `STATS_METHODS = ["hboot"]` as the default. Keep Wilcoxon available as a `--methods wilcoxon` CLI option for comparison only. |
| B2 | Design Fix | `POOL_RELAXED = False` | The `lo` pool is restricted to training subjects only when `POOL_RELAXED=False`. This is correct (no test subject data used). No change needed — **document this explicitly** in the docstring as an intentional anti-leakage design decision. |
| B3 | Bug Fix | `get_subject_diffs()` — explicit condition filters | The function receives `dfhi_pool` and `dflo_pool` as pre-filtered DataFrames but then applies `dfhi_pool[condition == COND_HI]` again internally. This double-filtering is redundant and will return an empty DataFrame if the caller already filtered out the opposite condition. | Remove the internal condition re-filter. Trust the caller to pass correctly filtered pools, which all callers already do. |
| B4 | Design Fix | `LOSO_RESAMPLES = 20` | With 48 subjects, 20 bootstrap resamples of the subject pool gives a reasonable estimate. However, the total computation is `20 resamples × 48 folds × n_features × n_boot`. For n_features ≈ 100 and n_boot = 200, this is ~192 million bootstrap iterations. | Add a `--smoke` mode that sets `n_resamples=2, n_boot=50` for pipeline testing. This already exists but is not the default CLI entry. Add a note in the docstring. Also add a `--fast-boot` flag (already exists) to the example CLI in the docstring. |
| B5 | Cleanup | Output file naming | Output files include a timestamp (`ts = datetime.now().strftime(...)`) which means every run produces different filenames. The classification script finds them using `glob` with `latest_hboot_file()`, which picks the most recently modified file. This is fragile if two runs produce files in the same minute. | Change the timestamp format to include seconds: `strftime("%Y%m%dT%H%M%S")`. Alternatively, add a `--run-id` CLI argument that overrides the timestamp for reproducible naming. |
| B6 | Cleanup | `CANDIDATE_SOURCE_PATHS` vs `CANDIDATE_PATHS` | Two separate constants store almost the same information with different structures. | Consolidate into a single `OrderedDict` with tag → path mapping. |
| B7 | Design Fix | Stouffer combination across tasks | For STEW, `tasks = ["stew"]` (single task), so Stouffer is identity. The task loop runs once and Stouffer is called with a single p-value. | No functional change needed, but add a comment: `# STEW has one task; Stouffer combination is identity here. Multi-task datasets benefit from this step.` |

***

## Script 6 — `stew_standard_loso_classification.py`

### Status: Has significant structural issues — needs the most work

#### Issues Found

| # | Category | Location | Issue | Fix |
|---|----------|----------|-------|-----|
| C1 | **Structural** | `redundancy_prune()` inside classification fold | The classification script re-runs redundancy pruning **inside each fold** as part of the fold protocol, but this pruned set is then replaced by the precomputed feature sets loaded from CSVs. The in-fold pruning result (`pruned_features.csv`) is saved to disk but **not used** — the precomputed `REDUNDANCY_FEATURES_FILE` is used instead. | Remove the in-fold `redundancy_prune()` call entirely. The classification script should use only precomputed feature sets from CSV files. Redundancy pruning is an exploratory/global step handled by Script 3. |
| C2 | **Structural** | `wasserstein_rank()` inside classification fold | Similarly, the classification script re-runs Wasserstein ranking inside each fold (from scratch, with bootstrap), but this ranking result is also **not used** in the precomputed feature set evaluation path. The function `compute_wasserstein_metrics()` and `wasserstein_rank()` are present but their outputs are ignored when `feature_sets` is populated from precomputed CSVs. | Remove `compute_wasserstein_metrics()`, `wasserstein_rank()`, and `bootstrap_w1()` from the classification script entirely. These belong only in Script 4. The classification script should have zero feature selection logic. |
| C3 | **Structural** | `SubjectRobustScaler` vs `StandardScaler` — both used | The script uses `SubjectRobustScaler` for per-subject z-score normalization of the wide training matrix, then applies `StandardScaler` again before each classifier. This means features are normalized **twice**: once per-subject (SubjectRobustScaler) and once globally (StandardScaler). | Apply only one normalization. Use `SubjectRobustScaler` for the per-subject baseline normalization (fit on train, apply to test). Then apply `StandardScaler` only if a classifier requires it (SVM, LDA). Not all classifiers need it (RF, KNN can handle un-standardized data when per-subject z-scoring has already been done). |
| C4 | Design Fix | Feature set naming: `w1 union swd` vs `hboot-w1 union hboot-swd` | Per the pipeline specification, the union and intersection sets should be computed from the **hboot-validated** lists (`hboot-w1` and `hboot-swd`), not the raw W1/SWD lists. The code currently computes union/intersection of `hboot-w1` and `hboot-swd`, which is correct — but the set name in outputs says `hboot-w1 union hboot-swd`. | Keep the union/intersection of hboot sets. Optionally also add union/intersection of raw `w1` and `swd` sets as additional comparisons. Update `load_precomputed_feature_sets()` to produce both variants. |
| C5 | Bug Fix | `process_single_fold()` — in-fold pruning runs even when precomputed sets are used | Even though the result is unused, `redundancy_prune()` is called for every fold, consuming significant compute time (Spearman correlation matrix, hierarchical clustering). With 48 subjects this runs 48 times unnecessarily. | Once C1 is fixed (remove `redundancy_prune()` call), this issue is resolved automatically. |
| C6 | Design Fix | Class balancing — undersample only | The script undersamples the majority class to balance classes. With small subject data this can discard a lot of epochs. | Keep undersampling as default (safest for SVM/LDA). But add a note: RF and KNN can also use `class_weight='balanced'` or sample weights instead of undersampling. |
| C7 | Cleanup | `WASS_*` constants at top of file | `WASS_MIN_EPOCHS`, `WASS_N_BOOTSTRAP`, `WASS_EPSILON`, `WASS_SENSITIVITY_QUANTILE`, `WASS_CONVERGENCE_THRESHOLD` are all defined at module level, but once C2 is applied (Wasserstein logic removed), these become dead constants. | Remove all `WASS_*` constants once Wasserstein logic is removed from this file. |
| C8 | Cleanup | `PRUNING_THRESH_RANGE`, `PRUNING_THRESH_STEP`, `MIN_FEATURES_PRUNED` | Same as C7 — these are pruning constants that become dead code after C1 is applied. | Remove after C1 is applied. |
| C9 | Cleanup | Plotting uses `PLOT_LOCK` threading lock | A threading lock is used for matplotlib figures because the script can run folds in parallel threads. However, MNE/matplotlib are not thread-safe and the lock approach can still produce race conditions. | Keep the `--n-jobs=1` default and discourage threading for fold evaluation. Use `ProcessPoolExecutor` instead of `ThreadPoolExecutor` for true parallelism (matches the approach in Script 5). |

***

## Execution Order (Correct Pipeline Sequence)

```
python stew_preprocessing.py \
    --dataset-folder "STEW Dataset/" \
    --output-folder Preprocessed/

python stew_feature_extraction.py \
    --final-data-folder Preprocessed/FinalData/ \
    --out-file Features/stew_features_enhanced.parquet

python stew_redundancy_pruning_exploratory.py \
    --input Features/stew_features_enhanced.parquet \
    --output-dir Features/Redundancy/

python stew_cross_subject_wasserstein_exploratory.py \
    --input Features/stew_features_enhanced.parquet \
    --pruned-list Features/Redundancy/selected_features_redundancy_pruned.csv \
    --output-dir Features/Wasserstein/

# Run stat validation on W1-selected features
python stew_biomarker_stat_validation.py \
    --input Features/stew_features_enhanced.parquet \
    --candidate-mode w1 \
    --methods hboot \
    --output-dir Features/Biomarker/Validation/w1/

# Run stat validation on SWD-selected features
python stew_biomarker_stat_validation.py \
    --input Features/stew_features_enhanced.parquet \
    --candidate-mode swd \
    --methods hboot \
    --output-dir Features/Biomarker/Validation/swd/

# Classification — pass hboot result paths explicitly
python stew_standard_loso_classification.py \
    --features Features/stew_features_enhanced.parquet \
    --hboot-w1-path Features/Biomarker/Validation/w1/final_selected_features_w1_hboot_*.csv \
    --hboot-swd-path Features/Biomarker/Validation/swd/final_selected_features_swd_hboot_*.csv \
    --out Features/Biomarker/ClassifierTraining/TrainingLogs/
```

***

## Summary of Changes by Priority

### Priority 1 — Must Fix Before Any Results Are Trusted

| Script | Issue | Change |
|--------|-------|--------|
| `classification.py` | C1 | Remove in-fold `redundancy_prune()` — result is unused, wastes compute |
| `classification.py` | C2 | Remove `wasserstein_rank()`, `compute_wasserstein_metrics()`, `bootstrap_w1()` — unused in precomputed path |
| `classification.py` | C3 | Remove double normalization — use SubjectRobustScaler once, StandardScaler only for SVM/LDA |
| `stat_validation.py` | B3 | Remove double condition filter in `get_subject_diffs()` |

### Priority 2 — Design Correctness

| Script | Issue | Change |
|--------|-------|--------|
| `stat_validation.py` | B1 | Default to `STATS_METHODS = ["hboot"]` only |
| `classification.py` | C4 | Confirm union/intersection are of hboot sets, add raw w1∪swd and w1∩swd as additional sets |
| `redundancy_pruning.py` | R1 | Fix `find_optimal_threshold()` to use strongest (largest) feasible threshold |
| `feature_extraction.py` | F5 | Merge spatial features inside `process_file_optimized()` |

### Priority 3 — Cleanup

| Script | Issue | Change |
|--------|-------|--------|
| `preprocessing.py` | P4 | Use only 50 Hz notch for STEW |
| `preprocessing.py` | P3 | Call `run_session_qc()` in `main()` |
| `feature_extraction.py` | F2 | Remove unused `compute_baseline_stats_from_df()` |
| `classification.py` | C7, C8 | Remove dead `WASS_*` and `PRUNING_*` constants |
| `stat_validation.py` | B5 | Add seconds to timestamp format |
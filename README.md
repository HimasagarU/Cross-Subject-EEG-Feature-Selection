# STEW and SAM40 EEG Pipelines

This repository contains fully decoupled, end-to-end preprocessing, feature extraction, and machine learning classification pipelines for two distinct EEG datasets: **STEW** and **SAM40**.

Both datasets have been organized into identical subtrees for consistency, but they operate completely independently.

## Repository Structure

```text
repo_root/
├── stew/                   # 100% self-contained STEW pipeline
│   ├── raw/                # Raw txt files (STEW Dataset)
│   ├── code/               # Pipeline scripts (preprocessing, features, exploratory, classification, analysis)
│   ├── runs/               # Generated artifacts (FIFs, Parquets, CSVs, Models)
│   └── registry/           # JSON manifests tracking pipeline runs
├── sam40/                  # 100% self-contained SAM40 pipeline
│   ├── raw/                # Raw mat files (Raw_SAM40)
│   ├── code/               # Pipeline scripts
│   ├── runs/               # Generated artifacts
│   └── registry/           # Manifests
├── requirements.txt        # Python package dependencies
├── .gitignore
└── README.md
```

## Setup & Installation

It is highly recommended to use a virtual environment.

```bash
# 1. Create a virtual environment
python -m venv venv

# 2. Activate it
# On Windows:
venv\Scripts\activate
# On Linux/Mac:
source venv/bin/activate

# 3. Install requirements
pip install -r requirements.txt
```

---

## Pipeline Execution

Both STEW and SAM40 share an identical 7-stage pipeline. The pipelines must be run in sequential order, as each stage consumes the outputs of the previous stage. 

**Note:** All commands must be run from the **root directory of the repository**.

### 1. Preprocessing
**What it does:** Converts raw data (txt or mat) to MNE `.fif` format, applies DC removal, bandpass filtering, notch filtering, common average reference (CAR), ICA (with optional ICLabel), epoching (5 seconds), and AutoReject.
- **STEW Command:** `python stew/code/preprocessing/stew_preprocessing.py`
- **SAM40 Command:** `python sam40/code/preprocessing/sam40_preprocessing.py`

### 2. Feature Extraction
**What it does:** Reads the final preprocessed epochs and calculates time, frequency, and spatial domain features (e.g., bandpowers, spectral entropy, asymmetry). Saves a master `.parquet` feature table.
- **STEW Command:** `python stew/code/features/stew_feature_extraction.py`
- **SAM40 Command:** `python sam40/code/features/sam40_feature_extraction.py`

### 3. Wasserstein Ranking (Exploratory)
**What it does:** Computes the Wasserstein-1 (W1) distance (or Sliced Wasserstein Distance for regions) between high and low conditions to rank features by their cross-subject condition separation capability. It outputs a preselected candidate list (`preselected_features_w1_for_redundancy.csv`).
- **STEW Command:** `python stew/code/exploratory/stew_cross_subject_wasserstein_exploratory.py`
- **SAM40 Command:** `python sam40/code/exploratory/sam40_cross_subject_wasserstein_exploratory.py`

### 4. Redundancy Pruning (Exploratory)
**What it does:** Consumes the preselected features from the Wasserstein stage and uses hierarchical clustering on the Spearman correlation matrix to remove highly redundant/collinear features, producing a pruned baseline feature set.
- **STEW Command:** `python stew/code/exploratory/stew_redundancy_pruning_exploratory.py`
- **SAM40 Command:** `python sam40/code/exploratory/sam40_redundancy_pruning_exploratory.py`

### 5. Biomarker Validation (Exploratory)
**What it does:** Uses Hierarchical Bootstrap testing to rigorously validate the top Wasserstein features, identifying statistically significant stable biomarkers across the population.
- **STEW Command:** `python stew/code/exploratory/stew_biomarker_stat_validation.py`
- **SAM40 Command:** `python sam40/code/exploratory/sam40_biomarker_stat_validation.py`

### 6. Standard LOSO Classification
**What it does:** Performs Leave-One-Subject-Out cross-validation using the pre-computed feature sets (Redundancy, W1, HBoot). Trains multiple classifiers (SVM, RF, LDA, etc.) and generates confusion matrices and performance metrics.
- **STEW Command:** `python stew/code/classification/stew_standard_loso_classification.py`
- **SAM40 Command:** `python sam40/code/classification/sam40_standard_loso_classification.py`

### 7. Leakage-Free LOSO Classification
**What it does:** A rigorous cross-validation protocol where feature selection (Redundancy Pruning and Wasserstein Ranking) is recalculated *inside* each LOSO fold using only training subjects, ensuring zero data leakage into the test subject.
- **STEW Command:** `python stew/code/classification/stew_loso_leakage_free.py`
- **SAM40 Command:** `python sam40/code/classification/sam40_loso_leakage_free.py`

---

## Output Locations

All intermediate files, features, models, plots, and logs are saved within their respective dataset's `runs/` directory. For example, SAM40 outputs are routed to:
- `sam40/runs/preprocessing/outputs/FinalData/`
- `sam40/runs/feature_extraction/outputs/`
- `sam40/runs/loso_standard/outputs/`

To completely reset the pipeline, simply delete the `runs/` directory inside `stew/` or `sam40/`. The raw data in `raw/` will remain untouched.

---

## Results Summary (Balanced Accuracy & ROC-AUC)

The tables below summarize the mean **Balanced Accuracy** and **ROC-AUC** achieved across our standard and leakage-free classification setups, comparing Untuned vs Tuned settings. 

### STEW Dataset

| Model | Standard (Untuned) | Standard (Tuned) | Leakage-Free (Untuned) | Leakage-Free (Tuned) |
|:---|:---:|:---:|:---:|:---:|
| **LDA** | **0.770 (0.874)** | 0.744 (0.878) | 0.649 (0.864) | *Pending* |
| **LogRegL1** | 0.757 (0.873) | **0.747 (0.881)** | **0.656 (0.852)** | *Pending* |
| **Random Forest** | 0.712 (0.849) | 0.739 (0.845) | 0.582 (0.764) | *Pending* |
| **LightGBM** | 0.717 (0.830) | 0.729 (0.846) | 0.540 (0.734) | *Pending* |

### SAM40 Dataset

| Model | Standard (Untuned) | Standard (Tuned) | Leakage-Free (Untuned) | Leakage-Free (Tuned) |
|:---|:---:|:---:|:---:|:---:|
| **LDA** | 0.600 (0.673) | 0.595 (0.671) | 0.596 (0.723) | *Pending* |
| **LogRegL1** | **0.605 (0.672)** | **0.603 (0.673)** | **0.601 (0.724)** | *Pending* |
| **Random Forest** | 0.583 (0.620) | 0.592 (0.632) | 0.532 (0.621) | *Pending* |
| **LightGBM** | 0.569 (0.602) | 0.588 (0.634) | 0.527 (0.618) | *Pending* |

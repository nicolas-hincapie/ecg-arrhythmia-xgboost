# Classifying cardiac rhythms from 12-lead ECG measurements with XGBoost

BME6938 Foundations of Biomedical AI — final project (University of Florida)
Author: Nicolas Hincapie-Leon

This project classifies 10-second, 12-lead ECGs into four rhythm groups, 
**sinus bradycardia (SB), atrial fibrillation/flutter (AFIB), general supraventricular
tachycardia (GSVT) and sinus rhythm (SR)**, following the multi-stage approach of
Zheng et al. (2020). It uses their Feature Group 1 (11 ECG-machine measurements plus
age and sex) and their best-performing classifier, Extreme Gradient Boosting (XGBoost),
with a held-out test set on 20% of the data.

## Results at a glance

| | Training (n = 8,516) | 5-fold CV | Test (n = 2,130) |
|---|---|---|---|
| Weighted F1 | 1.000 | 0.920 | **0.927** |
| Macro F1 | 1.000 | 0.908 | 0.916 |
| Accuracy | 1.000 | 0.921 | 0.928 |

Test weighted F1 95% bootstrap confidence interval: 0.916–0.938.

**Comparison with Zheng et al. (2020), Feature Group 1** (`results/tables/comparison_zheng2020.csv`):

| Weighted F1 | Zheng et al. 2020 (10-fold CV, 40,258 ECGs) | This project (held-out test) |
|---|---|---|
| All patients | 0.937 | **0.927** |
| Patients without additional cardiac conditions | 0.962 | **0.957** |

**Key findings**

- **By class:** sinus bradycardia is almost perfect (F1 0.987); the AFIB group is weakest (F1 0.842),
  mostly confused with GSVT.
- **Additional cardiac conditions** (`Beat` column, used only to split the test set, never as a feature):
  F1 0.957 without vs 0.897 with conditions (`results/tables/conditions_comparison.csv`). Part of this gap
  reflects a different rhythm mix: patients with conditions are much more often in the AFIB group.
- **Main failure, atrial flutter** (recall 0.65): in 34% of flutter patients the ECG machine reported the
  atrial rate equal to the ventricular rate, i.e. it missed the flutter waves. Flutter recall is 0.44 in these
  patients vs 0.74 otherwise (`notebooks/02_Demo.ipynb`).
- **What the model relies on:** ventricular rate (51% of total gain) and atrial rate (24%), plus age (10%),
  a possible shortcut because atrial fibrillation patients are older.

Full tables are in `results/tables/`, figures in `results/figures/`.

## Data

The data come from the Chapman University – Shaoxing People's Hospital 12-lead ECG database
(Zheng et al., *Scientific Data*, 2020), shared on Figshare:
https://doi.org/10.6084/m9.figshare.c.4560497.v1

Only `Diagnostics.xlsx` (about 1 MB, 10,646 patients) is needed. It is **included in this
repository** under `data/`, so the code runs as-is. It contains one row per patient with the
rhythm label, additional conditions (`Beat`), age, sex and the ECG machine's measurements.
The raw ECG signal files are not needed for the core results.

**License:** The dataset was released by Zheng et al. (2020, *Scientific Data*) under
[CC0 1.0 Universal (public domain dedication)](https://creativecommons.org/publicdomain/zero/1.0/),
which allows redistribution, so the diagnostics file is included in this repository.
The raw waveform files (`ECGData/`, `ECGDataDenoised/`, several GB) are not included;
they can be downloaded from the Figshare link above if needed.

## Repository structure

```
ecg-arrhythmia-xgboost/
├── README.md
├── requirements.txt
├── data/
│   ├── Diagnostics.xlsx            input data (Figshare)
│   └── processed/                  created by step 1
├── notebooks/
│   ├── 01_EDA.ipynb                exploratory data analysis: findings that shaped the pipeline
│   └── 02_Demo.ipynb               load the trained model, run inference, evaluate and interpret
├── src/
│   ├── config.py                   paths, label mapping, features, hyperparameter grid
│   ├── cv_utils.py                 the 5-fold cross-validation loop (used by steps 2 and 2b)
│   ├── 01_prepare_data.py          labels (11 -> 4), features, 80/20 split, data tables
│   ├── 02_train.py                 class weights, grid search (5-fold CV), final model
│   ├── 02b_edge_check.py           optional: confirms the grid did not stop too early
│   ├── 03_evaluate.py              test-set evaluation, tables and figures
│   ├── extra_split_example.py      teaching figure: how the AFIB tree's first split was chosen
│   └── 04_rr_features_optional.py  optional add-on, needs the raw ECG files (not used in results)
├── models/xgb_final.json           trained final model
└── results/
    ├── best_params.json            winning hyperparameters and CV scores
    ├── tables/                     all result tables (.csv)
    └── figures/                    all figures (.png, 300 dpi)
```

## How to run (step by step)

**1. Install Python 3.12 or newer** (tested with Python 3.12.3), then open a terminal in this folder.
No GPU is needed: everything runs on a laptop CPU in about 3-5 minutes in total.

**2. (Recommended) create a virtual environment**

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS / Linux:
source .venv/bin/activate
```

**3. Install the packages**

```bash
pip install -r requirements.txt
```

**4. Run the three steps in order**

```bash
python src/01_prepare_data.py     # a few seconds
python src/02_train.py            # about 3-5 minutes (120 model fits)
python src/03_evaluate.py         # a few seconds
```

Optional: `python src/02b_edge_check.py` (about 1 minute).

All outputs are written to `results/` and `models/`. A fixed random seed (42) is used
throughout, so the split, folds and model are the same on every run.

## Notebooks

Both notebooks are saved with their outputs, so they can be read directly on GitHub. To run them yourself
(after step 3 above), open a terminal in this folder and type `jupyter notebook`, then open them from `notebooks/`.

| Notebook | What it shows | Runtime |
|---|---|---|
| `01_EDA.ipynb` | Dataset overview, missingness, class distribution (11 rhythms -> 4 groups), feature summaries by group, correlations, demographics, additional conditions, and a table linking each finding to a modeling decision | seconds |
| `02_Demo.ipynb` | Loads `models/xgb_final.json`, rebuilds the test set, predicts class probabilities, and reports metrics with 95% bootstrap confidence intervals, confusion matrix, ROC/PR curves, recall per original rhythm, feature importance, and how to classify a single new patient | seconds (needs the trained model from step 4) |

## Method summary

1. **Labels:** 11 physician-labelled rhythms merged into 4 groups as in Zheng et al. (2020):
   SB = sinus bradycardia; AFIB = atrial fibrillation + atrial flutter;
   GSVT = sinus tachycardia, supraventricular tachycardia, atrial tachycardia, AVNRT, AVRT,
   wandering atrial pacemaker; SR = sinus rhythm + sinus irregularity.
2. **Features (13):** ventricular rate, atrial rate, QRS duration, QT interval, corrected QT,
   R axis, T axis, QRS count, Q onset, Q offset, T offset, age, sex.
3. **Split:** stratified 80/20 train/test split; the test set is used once, in step 3.
4. **Class weights:** each patient weighted inversely to their group's size
   (used to train the models only; F1 scores are computed without weights).
5. **Model:** XGBoost (`multi:softprob`, multi-class log loss, `hist` tree method).
6. **Hyperparameter search:** 24 combinations (trees 300/500, max depth 4/6/10,
   learning rate 0.05/0.1, subsample 0.8/1.0), stratified 5-fold cross-validation on the
   training set, selected by weighted F1 (the criterion used by Zheng et al.).
   Best: 500 trees, max depth 6, learning rate 0.1, subsample 1.0.
7. **Final model:** retrained with the best settings on the full training set and
   evaluated once on the test set; results also split by presence of additional
   cardiac conditions (`Beat` column).

## Author and contributions

**Nicolas Hincapie-Leon** (sole author): project design, data preparation, model training and evaluation,
analysis, notebooks, report and presentation. AI assistance (Claude, Anthropic) was used for code and
figure drafting; all results were run and checked by the author.

## References

- Zheng J, Chu H, Struppa D, et al. Optimal multi-stage arrhythmia classification approach.
  *Sci Rep.* 2020;10:2898. doi:10.1038/s41598-020-59821-7
- Zheng J, Zhang J, Danioko S, et al. A 12-lead electrocardiogram database for arrhythmia
  research covering more than 10,000 patients. *Sci Data.* 2020;7:48.
  doi:10.1038/s41597-020-0386-x
- Chen T, Guestrin C. XGBoost: a scalable tree boosting system. *Proc. KDD.* 2016:785-794.

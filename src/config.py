"""
config.py — shared settings for every script in this project.

Change paths here if your folders are arranged differently.
"""
from pathlib import Path

# ---------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parents[1]          # project folder
DATA_DIR = ROOT / "data"
DIAGNOSTICS_FILE = DATA_DIR / "Diagnostics.xlsx"     # from Figshare (Zheng et al. 2020)
PROCESSED_DIR = DATA_DIR / "processed"
RESULTS_DIR = ROOT / "results"
TABLES_DIR = RESULTS_DIR / "tables"
FIGURES_DIR = RESULTS_DIR / "figures"
MODELS_DIR = ROOT / "models"

# ---------------------------------------------------------------- reproducibility
RANDOM_STATE = 42        # fixed seed: same split, folds and model every run
TEST_SIZE = 0.20         # 80% training / 20% locked test set
N_FOLDS = 5              # stratified k-fold cross-validation for the grid search

# ---------------------------------------------------------------- labels
# 11 physician-labelled rhythms -> 4 groups, exactly as in Zheng et al. (2020)
#   AF = atrial flutter, SA = sinus irregularity, SAAWR = wandering atrial pacemaker
RHYTHM_TO_GROUP = {
    "SB": "SB",
    "AFIB": "AFIB", "AF": "AFIB",
    "ST": "GSVT", "SVT": "GSVT", "AT": "GSVT",
    "AVNRT": "GSVT", "AVRT": "GSVT", "SAAWR": "GSVT",
    "SR": "SR", "SA": "SR",
}
CLASSES = ["AFIB", "GSVT", "SB", "SR"]   # fixed order: class index 0..3

# ---------------------------------------------------------------- features
# Feature Group 1 (Zheng et al. 2020): ECG-machine measurements + age and sex
MACHINE_FEATURES = [
    "VentricularRate", "AtrialRate", "QRSDuration", "QTInterval", "QTCorrected",
    "RAxis", "TAxis", "QRSCount", "QOnset", "QOffset", "TOffset",
]
DEMOGRAPHIC_FEATURES = ["PatientAge", "Male"]       # Male = 1 if Gender == "MALE"
FEATURES = MACHINE_FEATURES + DEMOGRAPHIC_FEATURES   # 13 features

# Descriptions from the dataset's AttributesDictionary.xlsx (used for the variable table)
FEATURE_DESCRIPTIONS = {
    "VentricularRate": ("Ventricular rate", "beats/min"),
    "AtrialRate": ("Atrial rate", "beats/min"),
    "QRSDuration": ("QRS duration", "ms"),
    "QTInterval": ("QT interval", "ms"),
    "QTCorrected": ("Corrected QT interval", "ms"),
    "RAxis": ("R-wave axis", "degrees"),
    "TAxis": ("T-wave axis", "degrees"),
    "QRSCount": ("Number of QRS complexes in the 10-s recording", "count"),
    "QOnset": ("Q-wave onset", "samples (500 Hz)"),
    "QOffset": ("Q-wave offset", "samples (500 Hz)"),
    "TOffset": ("T-wave offset", "samples (500 Hz)"),
    "PatientAge": ("Age", "years"),
    "Male": ("Sex (1 = male, 0 = female)", "binary"),
}

# ---------------------------------------------------------------- grid search
# 2 x 3 x 2 x 2 = 24 combinations, each scored by 5-fold CV (120 model fits)
PARAM_GRID = {
    "n_estimators": [300, 500],
    "max_depth": [4, 6, 10],
    "learning_rate": [0.05, 0.1],
    "subsample": [0.8, 1.0],
}
# Settings that stay fixed in every run
FIXED_PARAMS = {
    "objective": "multi:softprob",   # softmax over 4 classes, multi-class log loss
    "eval_metric": "mlogloss",
    "tree_method": "hist",
    "random_state": RANDOM_STATE,
    "n_jobs": -1,
}
SELECTION_METRIC = "f1_weighted"     # same criterion as Zheng et al. (2020)

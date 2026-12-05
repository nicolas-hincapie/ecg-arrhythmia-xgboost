"""
cv_utils.py — the cross-validation loop used by 02_train.py and 02b_edge_check.py.

Written out explicitly (instead of scikit-learn's GridSearchCV) so every step is visible:
for one hyperparameter combination, train one model per fold on the other 4 folds
(with class weights) and score it on the held-out fold (without weights).
"""
import numpy as np
from sklearn.metrics import accuracy_score, f1_score
from xgboost import XGBClassifier

import config as C


def cross_validate(params, X, y, weights, cv):
    """
    Score one hyperparameter combination with k-fold cross-validation.

    params  : dict of hyperparameters, e.g. {"n_estimators": 500, "max_depth": 6, ...}
    X, y    : training-set features (DataFrame) and labels (0-3)
    weights : class weights, one per training patient (used ONLY to train each fold's model)
    cv      : a StratifiedKFold object

    Returns a dict with the per-fold scores and their mean / SD.
    """
    fold_f1w, fold_f1m, fold_acc, fold_train_f1w = [], [], [], []
    for train_idx, val_idx in cv.split(X, y):
        model = XGBClassifier(**C.FIXED_PARAMS, **params)
        model.fit(X.iloc[train_idx], y[train_idx], sample_weight=weights[train_idx])

        pred_val = model.predict(X.iloc[val_idx])          # held-out fold: never seen in training
        fold_f1w.append(f1_score(y[val_idx], pred_val, average="weighted"))
        fold_f1m.append(f1_score(y[val_idx], pred_val, average="macro"))
        fold_acc.append(accuracy_score(y[val_idx], pred_val))

        pred_tr = model.predict(X.iloc[train_idx])          # the 4 folds it trained on
        fold_train_f1w.append(f1_score(y[train_idx], pred_tr, average="weighted"))

    return {
        **params,
        "cv_f1_weighted_mean": np.mean(fold_f1w),
        "cv_f1_weighted_sd": np.std(fold_f1w),
        "cv_f1_macro_mean": np.mean(fold_f1m),
        "cv_accuracy_mean": np.mean(fold_acc),
        "train_folds_f1_weighted_mean": np.mean(fold_train_f1w),
        "cv_f1_weighted_per_fold": [round(float(s), 4) for s in fold_f1w],
    }

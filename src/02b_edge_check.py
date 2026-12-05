"""
02b_edge_check.py — optional check after 02_train.py.

The grid search winner had n_estimators = 500 and learning_rate = 0.1, both at the
upper edge of the grid. This script extends those two settings one step further
(800 trees, learning rate 0.2) with the winner's other settings, to confirm that
going beyond the grid does not improve the cross-validated weighted F1.
(subsample = 1.0 is also at the edge, but 1.0 is its maximum possible value.)

Uses only the training set. Output: results/tables/grid_edge_check.csv

Run from the project folder:
    python src/02b_edge_check.py
"""
import json

import pandas as pd
from sklearn.model_selection import ParameterGrid, StratifiedKFold
from sklearn.utils.class_weight import compute_sample_weight

import config as C
from cv_utils import cross_validate


def main():
    df = pd.read_csv(C.PROCESSED_DIR / "dataset_group1.csv")
    train = df[df["Split"] == "train"]
    X, y = train[C.FEATURES], train["Label"].to_numpy()
    weights = compute_sample_weight(class_weight="balanced", y=y)

    best = json.load(open(C.RESULTS_DIR / "best_params.json"))["best_params"]
    grid = ParameterGrid({
        "n_estimators": [best["n_estimators"], 800],
        "learning_rate": [best["learning_rate"], 0.2],
        "max_depth": [best["max_depth"]],
        "subsample": [best["subsample"]],
    })
    cv = StratifiedKFold(n_splits=C.N_FOLDS, shuffle=True, random_state=C.RANDOM_STATE)
    rows = [cross_validate(p, X, y, weights, cv) for p in grid]

    out = pd.DataFrame(rows)[["n_estimators", "learning_rate", "cv_f1_weighted_mean", "cv_f1_weighted_sd"]]
    out = out.sort_values("cv_f1_weighted_mean", ascending=False).round(3)
    out.to_csv(C.TABLES_DIR / "grid_edge_check.csv", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()

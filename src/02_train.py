"""
02_train.py — Step 2 of the pipeline: hyperparameter grid search + final training.

Uses ONLY the training set (80%). The test set is not touched here.

1. Class weights: each patient is weighted inversely to the size of their rhythm group,
   so all four groups contribute equally to the training loss.
2. Grid search: every combination in config.PARAM_GRID (24) is trained and scored with
   stratified 5-fold cross-validation -> 120 model fits (see cv_utils.py).
   Score = weighted F1 on the held-out fold, averaged over the 5 folds
   (the selection criterion used by Zheng et al., 2020).
3. Selection: the combination with the HIGHEST mean cross-validated weighted F1 wins.
4. Final training: the winner is retrained once on all training patients.

Outputs:
    results/tables/grid_search_results.csv   one row per combination, ranked
    results/best_params.json                 winning hyperparameters + CV scores
    models/xgb_final.json                    the trained final model

Run from the project folder (after 01_prepare_data.py):
    python src/02_train.py
"""
import json
import time

import pandas as pd
from sklearn.model_selection import ParameterGrid, StratifiedKFold
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

import config as C
from cv_utils import cross_validate


def load_training_set():
    df = pd.read_csv(C.PROCESSED_DIR / "dataset_group1.csv")
    train = df[df["Split"] == "train"]
    return train[C.FEATURES], train["Label"].to_numpy()


def main():
    C.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    X_train, y_train = load_training_set()
    print(f"Training set: {len(y_train)} patients, {X_train.shape[1]} features")

    # 1. Class weights: n_patients / (n_classes * n_patients_in_class)
    weights = compute_sample_weight(class_weight="balanced", y=y_train)
    for k, c in enumerate(C.CLASSES):
        print(f"  class weight {c:4s}: {weights[y_train == k][0]:.3f}")

    # 2. Grid search: every combination x 5 stratified folds
    cv = StratifiedKFold(n_splits=C.N_FOLDS, shuffle=True, random_state=C.RANDOM_STATE)
    grid = list(ParameterGrid(C.PARAM_GRID))
    print(f"\nGrid search: {len(grid)} combinations x {C.N_FOLDS} folds = {len(grid) * C.N_FOLDS} fits")
    t0 = time.time()
    results = []
    for i, params in enumerate(grid, start=1):
        res = cross_validate(params, X_train, y_train, weights, cv)
        results.append(res)
        print(f"  [{i:2d}/{len(grid)}] {params}  ->  CV weighted F1 = {res['cv_f1_weighted_mean']:.3f}")
    print(f"Finished in {time.time() - t0:.0f} s")

    # 3. Selection: highest mean cross-validated weighted F1
    table = pd.DataFrame(results).sort_values("cv_f1_weighted_mean", ascending=False)
    table.insert(0, "rank", range(1, len(table) + 1))
    table.drop(columns="cv_f1_weighted_per_fold").round(3).to_csv(
        C.TABLES_DIR / "grid_search_results.csv", index=False)
    best = table.iloc[0]
    best_params = {p: (int(best[p]) if p in ("n_estimators", "max_depth") else float(best[p]))
                   for p in C.PARAM_GRID}

    # 4. Final training: winner retrained on ALL training patients
    final_model = XGBClassifier(**C.FIXED_PARAMS, **best_params)
    final_model.fit(X_train, y_train, sample_weight=weights)
    final_model.save_model(C.MODELS_DIR / "xgb_final.json")

    summary = {
        "best_params": best_params,
        "fixed_params": C.FIXED_PARAMS,
        "class_weighting": "balanced (n / (n_classes * n_class)), training only",
        "cv_f1_weighted_mean": round(float(best["cv_f1_weighted_mean"]), 4),
        "cv_f1_weighted_sd": round(float(best["cv_f1_weighted_sd"]), 4),
        "cv_f1_weighted_per_fold": best["cv_f1_weighted_per_fold"],
        "cv_f1_macro_mean": round(float(best["cv_f1_macro_mean"]), 4),
        "cv_accuracy_mean": round(float(best["cv_accuracy_mean"]), 4),
    }
    with open(C.RESULTS_DIR / "best_params.json", "w") as f:
        json.dump(summary, f, indent=2)

    print("\nTop 5 combinations (cross-validated weighted F1):")
    cols = ["rank"] + list(C.PARAM_GRID) + ["cv_f1_weighted_mean", "cv_f1_weighted_sd", "train_folds_f1_weighted_mean"]
    print(table[cols].head(5).round(3).to_string(index=False))
    print(f"\nBest: {best_params}")
    print(f"CV weighted F1 = {summary['cv_f1_weighted_mean']:.3f} ± {summary['cv_f1_weighted_sd']:.3f}")

    # Edge check: if a winner sits at the end of a range, a wider grid might do better
    for p, values in C.PARAM_GRID.items():
        if len(values) > 1 and best_params[p] in (min(values), max(values)):
            print(f"  note: best {p} = {best_params[p]} is at the edge of the grid {values}")

    print(f"\nSaved model -> {C.MODELS_DIR / 'xgb_final.json'}")


if __name__ == "__main__":
    main()

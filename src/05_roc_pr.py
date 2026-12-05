"""
05_roc_pr.py — Step 5: threshold-independent evaluation (ROC-AUC and PR-AUC).

F1, precision and recall use the model's final call (the class with the highest
probability). ROC and precision-recall curves instead use the predicted PROBABILITY
for each class and sweep a decision threshold over it.

Because ROC/PR curves are defined for two classes, the 4-class problem is split into
four one-vs-rest problems (AFIB vs rest, GSVT vs rest, SB vs rest, SR vs rest). For each:
    input 1: true label as 0/1 (1 = patient is in this class)
    input 2: the model's predicted probability for this class (predict_proba column)
The four AUCs are then averaged two ways:
    macro    = plain mean (every rhythm group counts equally)
    weighted = weighted by class size (like Zheng et al.'s weighted F1)
The model itself is still ONE multi-class XGBoost model; only the evaluation is one-vs-rest.

Zheng et al. (2020) did not report AUC, so these numbers are an addition, not a comparison.

Uses the saved split (dataset_group1.csv) and saved final model (xgb_final.json), so the
test set is the same 2,130 patients as 03_evaluate.py. Cross-validated AUCs reuse the
same 5 stratified folds, class weights and winning hyperparameters as 02_train.py.

Outputs:
    results/tables/roc_pr_auc.csv          per-class + macro/weighted AUCs: training, 5-fold CV, test
    results/figures/fig_roc_test.png       one-vs-rest ROC curves, test set
    results/figures/fig_pr_test.png        one-vs-rest precision-recall curves, test set

Run from the project folder (after 02_train.py):
    python src/05_roc_pr.py
"""
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, precision_recall_curve,
                             roc_auc_score, roc_curve)
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import label_binarize
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

import config as C

plt.rcParams.update({
    "font.family": ["Arial", "Liberation Sans", "DejaVu Sans"],
    "font.size": 11, "axes.titlesize": 12, "axes.labelsize": 11,
    "axes.edgecolor": "#666666", "axes.labelcolor": "#191919",
    "xtick.color": "#666666", "ytick.color": "#666666",
    "axes.spines.top": False, "axes.spines.right": False,
    "savefig.dpi": 300, "savefig.bbox": "tight",
})
TEXT, GRID = "#191919", "#e5e5e5"
COLORS = {"AFIB": "#d62728", "GSVT": "#f47230", "SB": "#257de0", "SR": "#2ca02c"}


def auc_table(y, proba, split_name):
    """One-vs-rest ROC-AUC and PR-AUC (average precision) per class + macro/weighted averages."""
    Y = label_binarize(y, classes=range(len(C.CLASSES)))     # n x 4 matrix of 0/1
    rows = []
    for k, c in enumerate(C.CLASSES):
        rows.append({"Set": split_name, "Rhythm group": c, "n positive": int(Y[:, k].sum()),
                     "ROC-AUC": roc_auc_score(Y[:, k], proba[:, k]),
                     "PR-AUC": average_precision_score(Y[:, k], proba[:, k]),
                     "PR chance level": Y[:, k].mean()})
    for avg in ("macro", "weighted"):
        rows.append({"Set": split_name, "Rhythm group": f"{avg} average", "n positive": len(y),
                     "ROC-AUC": roc_auc_score(Y, proba, average=avg),
                     "PR-AUC": average_precision_score(Y, proba, average=avg),
                     "PR chance level": np.nan})
    return rows


def plot_roc(y, proba, path):
    Y = label_binarize(y, classes=range(len(C.CLASSES)))
    fig, ax = plt.subplots(figsize=(5.6, 5.0))
    ins = ax.inset_axes([0.38, 0.32, 0.42, 0.42])
    for k, c in enumerate(C.CLASSES):
        fpr, tpr, _ = roc_curve(Y[:, k], proba[:, k])
        a = roc_auc_score(Y[:, k], proba[:, k])
        ax.plot(fpr, tpr, color=COLORS[c], lw=1.8, label=f"{c} vs rest (AUC = {a:.3f})")
        ins.plot(fpr, tpr, color=COLORS[c], lw=1.4)
    ax.plot([0, 1], [0, 1], ls="--", color="grey", lw=1, label="Chance (AUC = 0.500)")
    macro = roc_auc_score(Y, proba, average="macro")
    ax.set(xlim=(0, 1), ylim=(0, 1.01), xlabel="False positive rate (1 − specificity)",
           ylabel="True positive rate (sensitivity)")
    ax.set_title(f"One-vs-rest ROC curves, test set (n = {len(y):,})\nmacro ROC-AUC = {macro:.3f}",
                 color=TEXT)
    ax.legend(loc="lower right", fontsize=8.5, frameon=False)
    ax.grid(color=GRID, lw=0.8)
    ins.set(xlim=(0, 0.2), ylim=(0.8, 1.0))
    ins.set_title("zoom: FPR 0–0.2", fontsize=8)
    ins.tick_params(labelsize=7)
    ins.grid(color=GRID, lw=0.6)
    fig.savefig(path)
    plt.close(fig)


def plot_pr(y, proba, path):
    Y = label_binarize(y, classes=range(len(C.CLASSES)))
    fig, ax = plt.subplots(figsize=(5.6, 5.0))
    for k, c in enumerate(C.CLASSES):
        p, r, _ = precision_recall_curve(Y[:, k], proba[:, k])
        ap = average_precision_score(Y[:, k], proba[:, k])
        ax.plot(r, p, color=COLORS[c], lw=1.8, label=f"{c} vs rest (PR-AUC = {ap:.3f})")
        ax.axhline(Y[:, k].mean(), color=COLORS[c], ls=":", lw=1)
    ax.plot([], [], ls=":", color="grey", lw=1, label="Chance = class prevalence")
    macro = average_precision_score(Y, proba, average="macro")
    ax.set(xlim=(0, 1), ylim=(0, 1.01), xlabel="Recall (sensitivity)",
           ylabel="Precision (positive predictive value)")
    ax.set_title(f"One-vs-rest precision-recall curves, test set (n = {len(y):,})\n"
                 f"macro PR-AUC = {macro:.3f}", color=TEXT)
    ax.legend(loc="lower left", fontsize=8.5, frameon=True, framealpha=0.9, edgecolor="none")
    ax.grid(color=GRID, lw=0.8)
    fig.savefig(path)
    plt.close(fig)


def main():
    C.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(C.PROCESSED_DIR / "dataset_group1.csv")
    train, test = df[df["Split"] == "train"], df[df["Split"] == "test"]
    X_tr, y_tr = train[C.FEATURES], train["Label"].to_numpy()
    X_te, y_te = test[C.FEATURES], test["Label"].to_numpy()

    # Final model from 02_train.py
    model = XGBClassifier()
    model.load_model(C.MODELS_DIR / "xgb_final.json")
    p_tr, p_te = model.predict_proba(X_tr), model.predict_proba(X_te)
    print(f"Check: test accuracy = {np.mean(p_te.argmax(1) == y_te):.3f} (03_evaluate.py: 0.928)")

    # 5-fold CV on the training set: out-of-fold probabilities, same folds/weights/params as 02_train.py
    best = json.load(open(C.RESULTS_DIR / "best_params.json"))["best_params"]
    weights = compute_sample_weight(class_weight="balanced", y=y_tr)
    cv = StratifiedKFold(n_splits=C.N_FOLDS, shuffle=True, random_state=C.RANDOM_STATE)
    p_cv = np.zeros((len(y_tr), len(C.CLASSES)))
    for tr_idx, va_idx in cv.split(X_tr, y_tr):
        m = XGBClassifier(**C.FIXED_PARAMS, **best)
        m.fit(X_tr.iloc[tr_idx], y_tr[tr_idx], sample_weight=weights[tr_idx])
        p_cv[va_idx] = m.predict_proba(X_tr.iloc[va_idx])

    table = pd.DataFrame(auc_table(y_tr, p_tr, f"Training (n={len(y_tr)})")
                         + auc_table(y_tr, p_cv, "5-fold CV (training set)")
                         + auc_table(y_te, p_te, f"Test (n={len(y_te)})"))
    table.round(3).to_csv(C.TABLES_DIR / "roc_pr_auc.csv", index=False)

    plot_roc(y_te, p_te, C.FIGURES_DIR / "fig_roc_test.png")
    plot_pr(y_te, p_te, C.FIGURES_DIR / "fig_pr_test.png")

    pd.set_option("display.width", 200)
    print(table.round(3).to_string(index=False))
    print(f"\nSaved -> {C.TABLES_DIR / 'roc_pr_auc.csv'} and 2 figures in {C.FIGURES_DIR}")


if __name__ == "__main__":
    main()

"""
03_evaluate.py — Step 3 of the pipeline: evaluate the final model.

This is the ONLY script that uses the locked test set, and it uses it once.

Outputs (results/tables and results/figures):
    metrics_summary.csv            training vs cross-validation vs test (weighted F1, macro F1, accuracy)
    per_class_report.csv           precision / recall / F1 per rhythm group, training and test
    confusion_matrix_test.csv      test-set confusion matrix (counts)
    conditions_comparison.csv      test performance with vs without additional cardiac conditions
    comparison_zheng2020.csv       our results next to Zheng et al. (2020), Feature Group 1
    feature_importance.csv         XGBoost total-gain importance of the 13 features
    test_misclassified.csv         every wrong test prediction (for the failure-case discussion)
    fig_confusion_test.png         test confusion matrix: counts and row percentages
    fig_confusion_train.png        training confusion matrix
    fig_f1_by_class.png            per-class F1, training vs test
    fig_feature_importance.png     feature importance

Run from the project folder (after 02_train.py):
    python src/03_evaluate.py
"""
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_recall_fscore_support)
from xgboost import XGBClassifier

import config as C

# ---------------------------------------------------------------- figure style
plt.rcParams.update({
    "font.family": ["Arial", "Liberation Sans", "DejaVu Sans"],
    "font.size": 11, "axes.titlesize": 12, "axes.labelsize": 11,
    "axes.edgecolor": "#666666", "axes.labelcolor": "#191919",
    "xtick.color": "#666666", "ytick.color": "#666666",
    "axes.spines.top": False, "axes.spines.right": False,
    "savefig.dpi": 300, "savefig.bbox": "tight",
})
BLUE, ORANGE, TEXT, GRID = "#257de0", "#f47230", "#191919", "#e5e5e5"


# ---------------------------------------------------------------- metrics helpers
def overall_metrics(y_true, y_pred):
    return {
        "F1 (weighted)": f1_score(y_true, y_pred, average="weighted"),
        "F1 (macro)": f1_score(y_true, y_pred, average="macro"),
        "Accuracy": accuracy_score(y_true, y_pred),
    }


def per_class(y_true, y_pred, split_name):
    p, r, f, n = precision_recall_fscore_support(y_true, y_pred, labels=range(len(C.CLASSES)))
    return pd.DataFrame({"Set": split_name, "Rhythm group": C.CLASSES,
                         "Precision": p, "Recall": r, "F1": f, "n": n})


# ---------------------------------------------------------------- figures
def plot_confusion(cm, title, path, show_percent=True):
    """Counts on the left, row-normalized percentages (recall per class) on the right."""
    pct = cm / cm.sum(axis=1, keepdims=True) * 100
    panels = [(cm, "Counts", "{:d}"), (pct, "Row %  (share of each true class)", "{:.1f}%")]
    if not show_percent:
        panels = panels[:1]
    fig, axes = plt.subplots(1, len(panels), figsize=(5.2 * len(panels), 4.4))
    axes = np.atleast_1d(axes)
    for ax, (mat, sub, fmt) in zip(axes, panels):
        shade = mat / mat.max()
        ax.imshow(shade, cmap="Blues", vmin=0, vmax=1.15)
        for i in range(len(C.CLASSES)):
            for j in range(len(C.CLASSES)):
                val = mat[i, j]
                txt = fmt.format(int(val)) if fmt == "{:d}" else fmt.format(val)
                ax.text(j, i, txt, ha="center", va="center", fontsize=11,
                        color="white" if shade[i, j] > 0.55 else TEXT)
        ax.set_xticks(range(4), C.CLASSES)
        ax.set_yticks(range(4), C.CLASSES)
        ax.set_xlabel("Predicted rhythm")
        ax.set_ylabel("True rhythm (cardiologist label)")
        ax.set_title(sub, color=TEXT)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.tick_params(length=0)
    fig.suptitle(title, fontsize=12, color=TEXT)
    fig.savefig(path)
    plt.close(fig)


def plot_f1_by_class(report, path):
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    x = np.arange(len(C.CLASSES))
    w = 0.36
    for k, (split, color) in enumerate([("Training", BLUE), ("Test", ORANGE)]):
        vals = report[report["Set"] == split]["F1"].to_numpy()
        bars = ax.bar(x + (k - 0.5) * (w + 0.02), vals, width=w, color=color, label=split)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.3f}",
                    ha="center", va="bottom", fontsize=9, color=TEXT)
    ax.set_xticks(x, C.CLASSES)
    ax.set_ylim(0, 1.18)
    ax.set_ylabel("F1 score")
    ax.set_xlabel("Rhythm group")
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.02))
    ax.set_title("Per-class F1: training vs test set", color=TEXT)
    fig.savefig(path)
    plt.close(fig)


def plot_importance(imp, path):
    imp = imp.sort_values("Gain share", ascending=True)
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    ax.barh(imp["Feature"], imp["Gain share"] * 100, color=BLUE, height=0.65)
    for y, v in enumerate(imp["Gain share"] * 100):
        ax.text(v + 0.4, y, f"{v:.1f}%", va="center", fontsize=9, color=TEXT)
    ax.set_xlim(0, imp["Gain share"].max() * 100 * 1.15)
    ax.set_xlabel("Share of total gain (%)")
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    ax.set_title("Feature importance (XGBoost total gain)", color=TEXT)
    fig.savefig(path)
    plt.close(fig)


# ---------------------------------------------------------------- main
def main():
    C.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(C.PROCESSED_DIR / "dataset_group1.csv")
    train, test = df[df["Split"] == "train"], df[df["Split"] == "test"]

    model = XGBClassifier()
    model.load_model(C.MODELS_DIR / "xgb_final.json")
    cv = json.load(open(C.RESULTS_DIR / "best_params.json"))

    pred_train = model.predict(train[C.FEATURES])
    proba_test = model.predict_proba(test[C.FEATURES])
    pred_test = proba_test.argmax(axis=1)
    y_train, y_test = train["Label"].to_numpy(), test["Label"].to_numpy()

    # 1. Training vs cross-validation vs test
    m_train, m_test = overall_metrics(y_train, pred_train), overall_metrics(y_test, pred_test)
    m_cv = {"F1 (weighted)": cv["cv_f1_weighted_mean"], "F1 (macro)": cv["cv_f1_macro_mean"],
            "Accuracy": cv["cv_accuracy_mean"]}
    summary = pd.DataFrame({
        "Metric": list(m_train),
        f"Training (n={len(train)})": list(m_train.values()),
        "5-fold CV (training set)": list(m_cv.values()),
        f"Test (n={len(test)})": list(m_test.values()),
    })
    summary.round(3).to_csv(C.TABLES_DIR / "metrics_summary.csv", index=False)

    # 2. Per-class precision / recall / F1
    report = pd.concat([per_class(y_train, pred_train, "Training"), per_class(y_test, pred_test, "Test")])
    report.round(3).to_csv(C.TABLES_DIR / "per_class_report.csv", index=False)

    # 3. Confusion matrices
    cm_test = confusion_matrix(y_test, pred_test, labels=range(4))
    cm_train = confusion_matrix(y_train, pred_train, labels=range(4))
    pd.DataFrame(cm_test, index=[f"True {c}" for c in C.CLASSES],
                 columns=[f"Pred {c}" for c in C.CLASSES]).to_csv(C.TABLES_DIR / "confusion_matrix_test.csv")
    plot_confusion(cm_test, f"Confusion matrix, test set (n = {len(test)})",
                   C.FIGURES_DIR / "fig_confusion_test.png")
    plot_confusion(cm_train, f"Confusion matrix, training set (n = {len(train)})",
                   C.FIGURES_DIR / "fig_confusion_train.png")
    plot_f1_by_class(report, C.FIGURES_DIR / "fig_f1_by_class.png")

    # 4. With vs without additional cardiac conditions (test set only, same model)
    rows = []
    for flag, name in [(1, "Without additional conditions"), (0, "With additional conditions")]:
        mask = (test["NoAdditionalCondition"] == flag).to_numpy()
        row = {"Test subgroup": name, "n": int(mask.sum())}
        row.update(overall_metrics(y_test[mask], pred_test[mask]))
        f1s = f1_score(y_test[mask], pred_test[mask], labels=range(4), average=None)
        for c, f in zip(C.CLASSES, f1s):
            row[f"F1 {c}"] = f
        counts = np.bincount(y_test[mask], minlength=4)
        row["n per class (AFIB/GSVT/SB/SR)"] = "/".join(str(n) for n in counts)
        rows.append(row)
    cond = pd.DataFrame(rows)
    cond.round(3).to_csv(C.TABLES_DIR / "conditions_comparison.csv", index=False)

    # 5. Comparison with Zheng et al. (2020), Feature Group 1 (their Table 3)
    without = cond.loc[cond["Test subgroup"].str.startswith("Without"), "F1 (weighted)"].item()
    zheng = pd.DataFrame({
        "Study": ["Zheng et al. 2020 (best of 98 models, 10-fold CV)", "This project (XGBoost, held-out test)"],
        "Patients": ["40,258", "10,646"],
        "F1 weighted, all patients": [0.937, m_test["F1 (weighted)"]],
        "F1 weighted, no additional conditions": [0.962, without],
    })
    zheng.round(3).to_csv(C.TABLES_DIR / "comparison_zheng2020.csv", index=False)

    # 6. Feature importance: total gain = total loss reduction from all splits on that feature,
    #    summed over all 2,000 trees ("share of the work" each feature did)
    gain = model.get_booster().get_score(importance_type="total_gain")
    imp = pd.DataFrame({"Feature": C.FEATURES,
                        "Gain": [gain.get(f, 0.0) for f in C.FEATURES]})
    imp["Gain share"] = imp["Gain"] / imp["Gain"].sum()
    imp.sort_values("Gain share", ascending=False).round(4).to_csv(
        C.TABLES_DIR / "feature_importance.csv", index=False)
    plot_importance(imp, C.FIGURES_DIR / "fig_feature_importance.png")

    # 7. Misclassified test patients, for the failure-case discussion
    wrong = test.loc[pred_test != y_test, ["FileName", "Rhythm", "Group", "Beat"] + C.FEATURES].copy()
    wrong.insert(3, "Predicted", [C.CLASSES[k] for k in pred_test[pred_test != y_test]])
    probs = proba_test[pred_test != y_test]
    for k, c in enumerate(C.CLASSES):
        wrong.insert(4 + k, f"p({c})", probs[:, k].round(3))
    wrong.to_csv(C.TABLES_DIR / "test_misclassified.csv", index=False)

    # 8. Accuracy by ORIGINAL rhythm label (e.g. atrial fibrillation vs atrial flutter inside AFIB)
    by_rhythm = (test.assign(Correct=(pred_test == y_test))
                 .groupby(["Group", "Rhythm"])
                 .agg(n=("Correct", "size"), correct=("Correct", "sum"))
                 .reset_index())
    by_rhythm["Recall"] = by_rhythm["correct"] / by_rhythm["n"]
    wrong_pred = wrong.groupby("Rhythm")["Predicted"].agg(
        lambda s: ", ".join(f"{k} {v}" for k, v in s.value_counts().items()))
    by_rhythm["Misclassified as"] = by_rhythm["Rhythm"].map(wrong_pred).fillna("")
    by_rhythm.round(3).to_csv(C.TABLES_DIR / "recall_by_original_rhythm.csv", index=False)

    # Console summary
    pd.set_option("display.width", 200)
    print("Training vs cross-validation vs test\n", summary.round(3).to_string(index=False))
    print("\nPer-class report\n", report.round(3).to_string(index=False))
    print("\nTest confusion matrix (rows = true, columns = predicted)")
    print(pd.DataFrame(cm_test, index=C.CLASSES, columns=C.CLASSES).to_string())
    print("\nWith vs without additional conditions (test set)\n", cond.round(3).to_string(index=False))
    print("\nFeature importance\n", imp.sort_values("Gain share", ascending=False).round(3).to_string(index=False))
    print(f"\n{len(wrong)} misclassified test patients saved for review")


if __name__ == "__main__":
    main()

"""
06_hyperparameter_effects.py — Step 6: which hyperparameters matter most?

Re-runs the same 24-setting grid search as 02_train.py (same 5 stratified folds,
class weights and seed, via cv_utils.py) but keeps the score of EVERY fold, so the
spread of cross-validated weighted F1 can be shown for each hyperparameter value
(e.g. max_depth = 4 vs 6 vs 10). Uses the training set only; the test set is not touched.

How the influence of each hyperparameter is measured:
  1. Distribution: per-fold CV weighted F1 grouped by the value of one hyperparameter
     (each box pools every setting of the other three hyperparameters x 5 folds).
  2. Main effect: the range (max - min) of the mean CV F1 across its values.
  3. Share of variance: a main-effects ANOVA on the 24 setting means (sum of squares
     for each hyperparameter / total sum of squares across the 24 settings).
  4. Overfitting: mean F1 on the 4 training folds vs the held-out fold for each value.

Outputs:
    results/tables/grid_search_per_fold.csv        one row per setting x fold (120 rows)
    results/tables/hyperparameter_effects.csv      per-value mean/SD, range, variance share
    results/figures/fig_hyperparameter_effects.png 4-panel distribution plot

Run from the project folder (after 01_prepare_data.py):
    python src/06_hyperparameter_effects.py
"""
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import ParameterGrid, StratifiedKFold
from sklearn.utils.class_weight import compute_sample_weight

import config as C
from cv_utils import cross_validate

plt.rcParams.update({
    "font.family": ["Arial", "Liberation Sans", "DejaVu Sans"],
    "font.size": 11, "axes.titlesize": 11, "axes.labelsize": 11,
    "axes.edgecolor": "#666666", "axes.labelcolor": "#191919",
    "xtick.color": "#666666", "ytick.color": "#666666",
    "axes.spines.top": False, "axes.spines.right": False,
    "savefig.dpi": 300, "savefig.bbox": "tight",
})
BLUE, TEXT, GRID, MUTED = "#257de0", "#191919", "#e5e5e5", "#8c8c8c"
LABELS = {"max_depth": "Max tree depth", "learning_rate": "Learning rate (η)",
          "n_estimators": "Number of trees (rounds)", "subsample": "Subsample (share of patients)"}
ORDER = ["max_depth", "learning_rate", "n_estimators", "subsample"]


def run_grid():
    df = pd.read_csv(C.PROCESSED_DIR / "dataset_group1.csv")
    train = df[df["Split"] == "train"]
    X, y = train[C.FEATURES], train["Label"].to_numpy()
    weights = compute_sample_weight(class_weight="balanced", y=y)
    cv = StratifiedKFold(n_splits=C.N_FOLDS, shuffle=True, random_state=C.RANDOM_STATE)

    rows, summaries = [], []
    grid = list(ParameterGrid(C.PARAM_GRID))
    t0 = time.time()
    for i, params in enumerate(grid, start=1):
        res = cross_validate(params, X, y, weights, cv)
        for fold, score in enumerate(res["cv_f1_weighted_per_fold"], start=1):
            rows.append({**params, "fold": fold, "cv_f1_weighted": score})
        summaries.append({**params, "cv_f1_weighted_mean": res["cv_f1_weighted_mean"],
                          "train_folds_f1_weighted_mean": res["train_folds_f1_weighted_mean"]})
        print(f"  [{i:2d}/{len(grid)}] {params} -> CV weighted F1 = {res['cv_f1_weighted_mean']:.3f}")
    print(f"Finished in {time.time() - t0:.0f} s")
    return pd.DataFrame(rows), pd.DataFrame(summaries)


def effects_table(summ):
    """Per-value means, range, and main-effect share of variance across the 24 setting means."""
    grand = summ["cv_f1_weighted_mean"].mean()
    ss_total = ((summ["cv_f1_weighted_mean"] - grand) ** 2).sum()
    rows = []
    for p in ORDER:
        g = summ.groupby(p)
        means = g["cv_f1_weighted_mean"].mean()
        ss_p = (g.size() * (means - grand) ** 2).sum()
        for val in means.index:
            sub = summ[summ[p] == val]
            rows.append({
                "Hyperparameter": p, "Value": val, "Settings": len(sub),
                "Mean CV F1 (weighted)": sub["cv_f1_weighted_mean"].mean(),
                "SD across settings": sub["cv_f1_weighted_mean"].std(ddof=1),
                "Mean training-fold F1": sub["train_folds_f1_weighted_mean"].mean(),
                "Range across values": means.max() - means.min(),
                "Share of variance (%)": 100 * ss_p / ss_total,
            })
    return pd.DataFrame(rows)


def plot(folds, shares, path):
    fig, axes = plt.subplots(1, 4, figsize=(13, 4.0), sharey=True)
    rng = np.random.default_rng(C.RANDOM_STATE)
    for ax, p in zip(axes, ORDER):
        vals = sorted(folds[p].unique())
        data = [folds.loc[folds[p] == v, "cv_f1_weighted"].to_numpy() for v in vals]
        bp = ax.boxplot(data, widths=0.55, patch_artist=True, showfliers=False,
                        medianprops=dict(color=TEXT, lw=1.5),
                        boxprops=dict(facecolor="#d6e6fa", edgecolor=BLUE),
                        whiskerprops=dict(color=BLUE), capprops=dict(color=BLUE))
        for k, d in enumerate(data, start=1):
            ax.scatter(k + rng.uniform(-0.15, 0.15, len(d)), d, s=9, color=BLUE, alpha=0.45, lw=0)
            ax.scatter(k, d.mean(), marker="D", s=28, color="#f47230", zorder=3,
                       label="Mean" if (k == 1 and p == ORDER[0]) else None)
            ax.text(k, 0.9315, f"{d.mean():.3f}", ha="center", fontsize=9, color=TEXT)
        ax.set_xticks(range(1, len(vals) + 1), [f"{v:.1f}" if p == "subsample" else f"{v:g}" for v in vals])
        ax.set_xlabel(LABELS[p])
        ax.set_title(f"{shares[p]:.1f}% of variance between settings\n(n = {len(data[0])} per box)",
                     fontsize=9.5, color=TEXT if shares[p] > 10 else MUTED)
        ax.yaxis.grid(True, color=GRID, lw=0.8)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Cross-validated weighted F1\n(one point = one setting × one fold)")
    axes[0].set_ylim(0.895, 0.935)
    axes[0].legend(loc="lower left", frameon=False, fontsize=9)
    fig.suptitle("Effect of each XGBoost hyperparameter on 5-fold cross-validated weighted F1 "
                 "(training set, 24 settings × 5 folds)", fontsize=12, color=TEXT, y=1.02)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main():
    C.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    folds, summ = run_grid()
    folds.round(4).to_csv(C.TABLES_DIR / "grid_search_per_fold.csv", index=False)

    eff = effects_table(summ)
    eff.round(4).to_csv(C.TABLES_DIR / "hyperparameter_effects.csv", index=False)
    shares = eff.groupby("Hyperparameter")["Share of variance (%)"].first()
    plot(folds, shares, C.FIGURES_DIR / "fig_hyperparameter_effects.png")

    pd.set_option("display.width", 200)
    print("\n", eff.round(4).to_string(index=False))
    best = summ.sort_values("cv_f1_weighted_mean", ascending=False).iloc[0]
    print(f"\nCheck: best setting CV F1 = {best['cv_f1_weighted_mean']:.3f} (02_train.py: 0.920)")


if __name__ == "__main__":
    main()

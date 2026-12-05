"""
extra_split_example.py — teaching figure: how XGBoost chose the FIRST split of the AFIB tree.

Recomputes, by hand, round 1 of the final model's AFIB tree at its root node
(all 8,516 training patients, everyone starting at p = 0.25):
    g = c * (p - y)            gradient   (c = class weight, y = 1 if AFIB else 0)
    h = c * 2p(1 - p)          hessian    (XGBoost's multi-class hessian includes the factor 2)
    Gain = 1/2 [ G_L^2/(H_L+lam) + G_R^2/(H_R+lam) - G^2/(H+lam) ]
for every threshold of every feature, and compares the two best features.
The winner matches the root split stored in models/xgb_final.json
(XGBoost's own log reports the gain without the 1/2, i.e. twice the value shown here).

Outputs:
    results/tables/split_example_afib_root.csv     best threshold and gain for each of the 13 features
    results/figures/fig_split_example_curves.png   gain at every threshold, age vs atrial rate
    results/figures/fig_split_example_trees.png    the two candidate splits side by side

Run from the project folder (after 02_train.py):
    python src/extra_split_example.py
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch
from sklearn.utils.class_weight import compute_sample_weight

import config as C

LAMBDA = 1.0
CLASS = "AFIB"
BLUE, ORANGE, TEXT, MUTED, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e5e5e5"
plt.rcParams.update({"font.family": ["Arial", "Liberation Sans", "DejaVu Sans"], "font.size": 11,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.dpi": 300, "savefig.bbox": "tight"})


def score(G, H):
    return G ** 2 / (H + LAMBDA)


def scan_feature(values, g, h, is_pos, G, H):
    """Histogram one feature, then scan every threshold with running totals."""
    hist = (pd.DataFrame({"v": values, "g": g, "h": h, "n": 1, "pos": is_pos})
            .groupby("v").sum().sort_index())
    cg, ch, cn, cp = (hist[c].cumsum().to_numpy() for c in ("g", "h", "n", "pos"))
    bins = hist.index.to_numpy()
    rows = []
    for i in range(len(bins) - 1):                      # threshold between bin i and bin i+1
        GL, HL = cg[i], ch[i]
        GR, HR = G - GL, H - HL
        gain = 0.5 * (score(GL, HL) + score(GR, HR) - score(G, H))
        rows.append({"threshold": bins[i + 1], "G_L": GL, "H_L": HL, "G_R": GR, "H_R": HR,
                     "n_L": int(cn[i]), "pos_L": int(cp[i]), "gain": gain})
    return pd.DataFrame(rows)


def main():
    df = pd.read_csv(C.PROCESSED_DIR / "dataset_group1.csv")
    train = df[df["Split"] == "train"].reset_index(drop=True)
    y = train["Label"].to_numpy()
    c = compute_sample_weight(class_weight="balanced", y=y)
    is_pos = (y == C.CLASSES.index(CLASS)).astype(float)

    p = 0.25                                    # round 1: all four classes equally likely
    g = c * (p - is_pos)
    h = c * 2 * p * (1 - p)
    G, H = g.sum(), h.sum()
    n, n_pos = len(y), int(is_pos.sum())

    scans, best = {}, []
    for f in C.FEATURES:
        s = scan_feature(train[f], g, h, is_pos, G, H)
        scans[f] = s
        b = s.loc[s["gain"].idxmax()]
        best.append({"Feature": f, "Best question": f"{f} < {b['threshold']:g}",
                     "Gain": b["gain"], "n left": b["n_L"], "AFIB left": b["pos_L"],
                     "n right": n - b["n_L"], "AFIB right": n_pos - b["pos_L"],
                     "G_L": b["G_L"], "H_L": b["H_L"], "G_R": b["G_R"], "H_R": b["H_R"]})
    best = pd.DataFrame(best).sort_values("Gain", ascending=False)
    best.round(2).to_csv(C.TABLES_DIR / "split_example_afib_root.csv", index=False)
    print(f"Root node: n = {n}, AFIB = {n_pos}, G = {G:.2f}, H = {H:.1f}")
    print(best[["Best question", "Gain", "n left", "AFIB left", "n right", "AFIB right"]].round(1).to_string(index=False))

    # ------------------------------------------------ figure 1: gain at every threshold
    show = ["PatientAge", "AtrialRate"]
    labels = {"PatientAge": "Age (years)", "AtrialRate": "Atrial rate (beats/min)"}
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    for ax, f in zip(axes, show):
        s = scans[f]
        ax.plot(s["threshold"], s["gain"], color=BLUE, linewidth=2)
        ax.set_ylim(0, 420)
        b = s.loc[s["gain"].idxmax()]
        ax.plot(b["threshold"], b["gain"], "o", color=ORANGE, markersize=8, zorder=3)
        ax.annotate(f"best: {f} < {b['threshold']:g}\ngain = {b['gain']:.1f}",
                    (b["threshold"], b["gain"]), textcoords="offset points", xytext=(14, 6),
                    bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="none"),
                    fontsize=10, color=TEXT)
        ax.set_xlabel(f"Threshold: {labels[f]}")
        ax.yaxis.grid(True, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.set_title(f"{len(s)} thresholds tried for {f}", fontsize=11, color=TEXT)
    axes[0].set_ylabel("Gain")
    fig.suptitle("AFIB tree, round 1, root node: gain of every candidate split", fontsize=12, color=TEXT, y=1.03)
    fig.savefig(C.FIGURES_DIR / "fig_split_example_curves.png")
    plt.close(fig)

    # ------------------------------------------------ figure 2: the two candidate splits
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.2))
    for ax, f, winner in zip(axes, show, [True, False]):
        b = best[best["Feature"] == f].iloc[0]
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 10)
        ax.axis("off")

        def box(x, y, w, hgt, lines, edge):
            ax.add_patch(FancyBboxPatch((x, y), w, hgt, boxstyle="round,pad=0.02,rounding_size=0.25",
                                        facecolor="white", edgecolor=edge, linewidth=1.4))
            for k, (txt, bold) in enumerate(lines):
                ax.text(x + w / 2, y + hgt - 0.45 - k * 0.55, txt, ha="center", va="center",
                        fontsize=10, color=TEXT, fontweight="bold" if bold else "normal")

        edge = ORANGE if winner else MUTED
        box(1.2, 7.3, 7.6, 2.3, [(f"Question: {b['Best question']}?", True),
                                 (f"All {n:,} training patients ({n_pos:,} AFIB)", False),
                                 (f"G = {G:.1f}   H = {H:.1f}", False),
                                 (f"Unsplit score = G²/(H+λ) = {score(G, H):.1f}", False)], edge)
        for side, x0, nL, aL, GG, HH in [
            ("Yes", 0.1, b["n left"], b["AFIB left"], b["G_L"], b["H_L"]),
            ("No", 5.1, b["n right"], b["AFIB right"], b["G_R"], b["H_R"])]:
            ax.annotate("", xy=(x0 + 2.4, 5.8), xytext=(5.0, 7.3),
                        arrowprops=dict(arrowstyle="->", color=MUTED, linewidth=1.2))
            ax.text((x0 + 2.4 + 5.0) / 2 + (-0.5 if side == "Yes" else 0.5), 6.55, side,
                    ha="center", fontsize=10, color=MUTED)
            box(x0, 2.75, 4.8, 3.0, [(f"{int(nL):,} patients", True),
                                    (f"{int(aL):,} AFIB ({100 * aL / nL:.0f}%)", False),
                                    (f"G = {GG:+.1f}   H = {HH:.1f}", False),
                                    (f"score = ({GG:.1f})² / ({HH:.1f} + 1)", False),
                                    (f"= {score(GG, HH):.1f}", True)], edge)
        sL, sR = score(b["G_L"], b["H_L"]), score(b["G_R"], b["H_R"])
        ax.text(5.0, 1.8, f"Gain = ½ ({sL:.1f} + {sR:.1f} − {score(G, H):.1f}) = {b['Gain']:.1f}",
                ha="center", fontsize=11.5, color=TEXT, fontweight="bold")
        ax.text(5.0, 1.0, "WINNER: highest gain of all 13 features" if winner else "Runner-up (2nd of 13 features)",
                ha="center", fontsize=10.5, color=ORANGE if winner else MUTED, fontweight="bold")
    fig.suptitle("How the first split of the AFIB tree was chosen (real training data, round 1)",
                 fontsize=12.5, color=TEXT)
    fig.savefig(C.FIGURES_DIR / "fig_split_example_trees.png")
    plt.close(fig)
    print("Saved figures: fig_split_example_curves.png, fig_split_example_trees.png")


if __name__ == "__main__":
    main()

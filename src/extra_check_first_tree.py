"""Check, from the saved model, what the very first AFIB tree looks like.

Run from the repo root:  python src/extra_check_first_tree.py
No AI or hand-copied numbers: everything is read from models/xgb_final.json.
"""
import json
import sys
from pathlib import Path

import numpy as np
import xgboost as xgb

sys.path.insert(0, str(Path(__file__).parent))
import config as C  # noqa: E402

booster = xgb.Booster()
booster.load_model(str(C.MODELS_DIR / "xgb_final.json"))

# 1. Which class does each tree belong to?  XGBoost stores this in the model file.
tree_info = json.loads(booster.save_raw("json"))["learner"]["gradient_booster"]["model"]["tree_info"]
print("Class of the first 8 trees:", [C.CLASSES[k] for k in tree_info[:8]])
print("-> trees go AFIB, GSVT, SB, SR each round, so tree 0 = round 1's AFIB tree\n")

# 2. The first few lines of tree 0 as text: root question, gain and cover.
print("Tree 0 (top of the tree):")
for line in booster.get_dump(with_stats=True)[0].splitlines()[:5]:
    print("  ", line)

# 3. The same tree as a table (one row per node).
df = booster.trees_to_dataframe()
root = df[(df.Tree == 0) & (df.Node == 0)].iloc[0]
print(f"\nRoot of tree 0: {root.Feature} < {root.Split:g}, gain = {root.Gain:.2f}, cover = {root.Cover:.2f}")

# 4. Sanity check of 'cover': it is the sum of hessians at the root.
#    Round 1: p = 0.25 for everyone, h = c * 2p(1-p) = 0.375c, and the balanced weights sum to n.
import pandas as pd
n_train = int((pd.read_csv(C.PROCESSED_DIR / "dataset_group1.csv")["Split"] == "train").sum())
print(f"Expected cover = 0.375 x {n_train} = {0.375 * n_train:.2f}")

# Optional picture (needs graphviz installed):
# xgb.plot_tree(booster, num_trees=0)

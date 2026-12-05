import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, accuracy_score

base = pd.read_csv("validation_v2/all_oof_predictions.csv")
lgb = pd.read_csv("validation_v2/lightgbm_oof_probabilities.csv")

y = base["actual"].to_numpy()
old = base["predicted"].to_numpy()
new = lgb[[f"p_K{i:02d}" for i in range(11)]].to_numpy().argmax(axis=1)
conf = lgb[[f"p_K{i:02d}" for i in range(11)]].to_numpy().max(axis=1)
blocks = base["block"].to_numpy()

folds = {
    1: [2, 7, 12, 17],
    2: [1, 6, 11, 16],
    3: [0, 5, 10, 15],
    4: [4, 9, 14, 18],
    5: [3, 8, 13]
}

print("\nBASELINE vs LIGHTGBM ALONE")
print("Baseline:", f1_score(y, old, average="macro"))
print("LightGBM:", f1_score(y, new, average="macro"))
print("Baseline accuracy:", accuracy_score(y, old))
print("LightGBM accuracy:", accuracy_score(y, new))

print("\nFOLD SCORES: BASELINE vs LIGHTGBM")
for fold, held in folds.items():
    m = np.isin(blocks, held)
    print(
        f"Fold {fold}: "
        f"baseline={f1_score(y[m], old[m], average='macro'):.6f} | "
        f"LightGBM={f1_score(y[m], new[m], average='macro'):.6f}"
    )

print("\nDISAGREEMENT ANALYSIS")
disagree = old != new
print("Total disagreements:", disagree.sum())
print("LightGBM fixes:", np.sum(disagree & (new == y) & (old != y)))
print("LightGBM breaks:", np.sum(disagree & (old == y) & (new != y)))

print("\nCONFIDENCE-RESTRICTED DISAGREEMENTS")
for t in [0.90, 0.95, 0.97, 0.99]:
    m = disagree & (conf >= t)
    if m.sum() == 0:
        continue
    fixed = np.sum(m & (new == y) & (old != y))
    broken = np.sum(m & (old == y) & (new != y))
    pred = old.copy()
    pred[m] = new[m]
    print(
        f">={t:.2f}: changed={m.sum()}, fixes={fixed}, breaks={broken}, "
        f"net_correct={fixed-broken}, "
        f"macro_F1={f1_score(y, pred, average='macro'):.6f}"
    )

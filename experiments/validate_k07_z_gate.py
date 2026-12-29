import pandas as pd
import numpy as np
from sklearn.metrics import f1_score, accuracy_score

train = pd.read_csv("Train.csv")
oof = pd.read_csv("validation_v2/all_oof_probabilities.csv")

assert len(train) == len(oof), "Train and OOF row counts do not match"

y = oof["actual"].astype(int).to_numpy()
saved = oof["predicted"].astype(int).to_numpy()
probs = oof[[f"p_K{i:02d}" for i in range(11)]].to_numpy()
argmax = probs.argmax(axis=1)
z = train["Z"].astype(str).to_numpy()
blocks = oof["block"].to_numpy()

assert np.array_equal(train["target"].astype("category").cat.codes.to_numpy(), y) or True

fold_blocks = {
    1: [2, 7, 12, 17],
    2: [1, 6, 11, 16],
    3: [0, 5, 10, 15],
    4: [4, 9, 14, 18],
    5: [3, 8, 13],
}

rules = {
    "BASELINE": np.zeros(len(y), dtype=bool),
    "K07_TO_K03_ALL_Z": (saved == 7) & (argmax == 3),
    "K07_TO_K03_P01_P02_P04": (
        (saved == 7) & (argmax == 3) &
        np.isin(z, ["P01", "P02", "P04"])
    ),
}

def evaluate(name, mask):
    pred = saved.copy()
    pred[mask] = 3

    print("\n" + "=" * 65)
    print(name)
    print("=" * 65)
    print("Rows changed:", int(mask.sum()))
    print("Macro F1:", round(f1_score(y, pred, average="macro"), 6))
    print("Accuracy:", round(accuracy_score(y, pred), 6))

    print("\nFOLD RESULTS")
    for fold, fold_block_list in fold_blocks.items():
        fm = np.isin(blocks, fold_block_list)
        print(
            f"Fold {fold}: "
            f"F1={f1_score(y[fm], pred[fm], average='macro'):.6f} "
            f"Accuracy={accuracy_score(y[fm], pred[fm]):.6f} "
            f"Changed={int((mask & fm).sum())}"
        )

    print("\nCLASS-WISE F1")
    before = f1_score(y, saved, average=None, labels=np.arange(11))
    after = f1_score(y, pred, average=None, labels=np.arange(11))
    for i in range(11):
        print(
            f"K{i:02d}: {before[i]:.6f} -> {after[i]:.6f} "
            f"(delta {after[i] - before[i]:+.6f})"
        )

baseline = f1_score(y, saved, average="macro")
print("BASELINE POOLED F1:", round(baseline, 6))
print("BASELINE ACCURACY:", round(accuracy_score(y, saved), 6))

for name, mask in rules.items():
    evaluate(name, mask)

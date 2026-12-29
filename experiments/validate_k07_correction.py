
import pandas as pd
import numpy as np
from sklearn.metrics import f1_score, accuracy_score

oof = pd.read_csv("validation_v2/all_oof_probabilities.csv")

y = oof["actual"].astype(int).to_numpy()
saved = oof["predicted"].astype(int).to_numpy()
argmax = oof[
    [f"p_K{i:02d}" for i in range(11)]
].to_numpy().argmax(axis=1)

blocks = oof["block"].to_numpy()

# Existing five-fold GroupKFold splits
folds = {
    1: [2, 7, 12, 17],
    2: [1, 6, 11, 16],
    3: [0, 5, 10, 15],
    4: [4, 9, 14, 18],
    5: [3, 8, 13],
}

# Apply ONLY this correction
candidate = saved.copy()
rule = (saved == 7) & (argmax == 3)
candidate[rule] = 3

def metrics(y, pred):
    return (
        f1_score(y, pred, average="macro"),
        accuracy_score(y, pred)
    )

print("K07 -> K03 VALIDATION")
print("Rows affected:", rule.sum())

print("\nPOOLED OOF")
before = metrics(y, saved)
after = metrics(y, candidate)

print(f"Original: Macro F1={before[0]:.6f}, Accuracy={before[1]:.6f}")
print(f"Changed:  Macro F1={after[0]:.6f}, Accuracy={after[1]:.6f}")
print(f"Delta:    Macro F1={after[0]-before[0]:+.6f}, Accuracy={after[1]-before[1]:+.6f}")

print("\nFOLD-WISE RESULTS")

for fold, held_blocks in folds.items():
    mask = np.isin(blocks, held_blocks)

    old_f1, old_acc = metrics(y[mask], saved[mask])
    new_f1, new_acc = metrics(y[mask], candidate[mask])

    affected = np.sum(rule & mask)

    print(f"\nFold {fold} | Blocks {held_blocks} | Affected {affected}")
    print(f"Original: F1={old_f1:.6f}, Acc={old_acc:.6f}")
    print(f"Changed:  F1={new_f1:.6f}, Acc={new_acc:.6f}")
    print(f"Delta:    F1={new_f1-old_f1:+.6f}, Acc={new_acc-old_acc:+.6f}")

print("\nCLASS-WISE F1 CHANGE")
for cls in range(11):
    old = f1_score(y, saved, labels=[cls], average="macro", zero_division=0)
    new = f1_score(y, candidate, labels=[cls], average="macro", zero_division=0)
    print(f"K{cls:02d}: {old:.5f} -> {new:.5f} ({new-old:+.5f})")

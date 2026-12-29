
import pandas as pd
import numpy as np
from sklearn.metrics import f1_score

FILE = "validation_v2/all_oof_probabilities.csv"

df = pd.read_csv(FILE)

classes = [str(i) for i in range(11)]
names = [f"K{i:02d}" for i in range(11)]

df["actual"] = df["actual"].astype(str)
df["predicted"] = df["predicted"].astype(str)

# --------------------------------------------------
# 1. ACTUAL CLASS DISTRIBUTION PER BLOCK
# --------------------------------------------------

print("\n========================================")
print("ACTUAL CLASS DISTRIBUTION BY BLOCK")
print("========================================")

distribution = pd.crosstab(
    df["block"],
    df["actual"]
).reindex(columns=classes, fill_value=0)

distribution.columns = names

print(distribution.to_string())

# --------------------------------------------------
# 2. BLOCK PERFORMANCE
# --------------------------------------------------

print("\n========================================")
print("BLOCK PERFORMANCE")
print("========================================")

for block, part in df.groupby("block"):

    y_true = part["actual"]
    y_pred = part["predicted"]

    present = sorted(y_true.unique())

    fixed_f1 = f1_score(
        y_true,
        y_pred,
        labels=classes,
        average="macro",
        zero_division=0
    )

    present_f1 = f1_score(
        y_true,
        y_pred,
        labels=present,
        average="macro",
        zero_division=0
    )

    accuracy = (y_true == y_pred).mean()

    print(
        f"Block {block:>2} | "
        f"Rows: {len(part):5d} | "
        f"Present classes: {len(present):2d} | "
        f"Accuracy: {accuracy:.5f} | "
        f"Fixed F1: {fixed_f1:.5f} | "
        f"Present-class F1: {present_f1:.5f}"
    )

# --------------------------------------------------
# 3. CLASS RECALL PER BLOCK
# --------------------------------------------------

print("\n========================================")
print("WEAK CLASS RECALL BY BLOCK")
print("========================================")

weak_classes = ["1", "2", "4", "5", "6", "7", "8", "10"]

for block, part in df.groupby("block"):

    print(f"\nBLOCK {block}")

    for c in weak_classes:

        mask = part["actual"] == c

        if mask.sum() == 0:
            continue

        recall = (
            part.loc[mask, "predicted"] == c
        ).mean()

        print(
            f"K{int(c):02d}: "
            f"Recall={recall:.4f} "
            f"({mask.sum()} actual rows)"
        )

print("\nAnalysis complete.")

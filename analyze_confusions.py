
import pandas as pd
import numpy as np
from sklearn.metrics import confusion_matrix, f1_score

FILE = "validation_v2/all_oof_probabilities.csv"

df = pd.read_csv(FILE)

classes = [str(i) for i in range(11)]
names = [f"K{i:02d}" for i in range(11)]

actual = df["actual"].astype(str)
predicted = df["predicted"].astype(str)

# --------------------------------------------------
# 1. CONFUSION MATRIX
# --------------------------------------------------

cm = confusion_matrix(actual, predicted, labels=classes)

cm_df = pd.DataFrame(
    cm,
    index=[f"Actual_{c}" for c in names],
    columns=[f"Pred_{c}" for c in names]
)

print("\n========================================")
print("CONFUSION MATRIX")
print("========================================")
print(cm_df.to_string())

# --------------------------------------------------
# 2. MOST COMMON MISCLASSIFICATIONS
# --------------------------------------------------

print("\n========================================")
print("TOP 25 MISCLASSIFICATIONS")
print("========================================")

errors = []

for i in range(11):
    for j in range(11):
        if i != j and cm[i, j] > 0:
            errors.append({
                "Actual": names[i],
                "Predicted": names[j],
                "Count": int(cm[i, j]),
                "Actual_Class_Total": int(cm[i].sum()),
                "Error_Rate": cm[i, j] / cm[i].sum()
            })

errors_df = pd.DataFrame(errors)

errors_df = errors_df.sort_values(
    "Count", ascending=False
).head(25)

print(errors_df.to_string(index=False))

# --------------------------------------------------
# 3. PER-CLASS RECALL AND PRECISION
# --------------------------------------------------

print("\n========================================")
print("CLASS-WISE ERROR PROFILE")
print("========================================")

for i, name in enumerate(names):

    total_actual = cm[i].sum()
    total_predicted = cm[:, i].sum()
    correct = cm[i, i]

    recall = correct / total_actual if total_actual else 0
    precision = correct / total_predicted if total_predicted else 0

    print(
        f"{name} | "
        f"Actual: {total_actual:6d} | "
        f"Predicted: {total_predicted:6d} | "
        f"Precision: {precision:.4f} | "
        f"Recall: {recall:.4f}"
    )

# --------------------------------------------------
# 4. BLOCK-WISE PERFORMANCE
# --------------------------------------------------

print("\n========================================")
print("BLOCK-WISE PERFORMANCE")
print("========================================")

for block, part in df.groupby("block"):

    score = f1_score(
        part["actual"].astype(str),
        part["predicted"].astype(str),
        labels=classes,
        average="macro",
        zero_division=0
    )

    acc = (
        part["actual"].astype(str) ==
        part["predicted"].astype(str)
    ).mean()

    print(
        f"Block {block:>3} | "
        f"Rows: {len(part):5d} | "
        f"Macro F1: {score:.5f} | "
        f"Accuracy: {acc:.5f}"
    )

print("\nAnalysis complete.")


import numpy as np
import pandas as pd
from sklearn.metrics import (
    f1_score,
    accuracy_score,
    classification_report
)

FILE = "validation_v2/all_oof_probabilities.csv"

df = pd.read_csv(FILE)

# Actual labels are 0 through 10, not K00 through K10.
classes = [str(i) for i in range(11)]
prob_cols = [f"p_K{i:02d}" for i in range(11)]

y_true = df["actual"].astype(str).to_numpy()
y_pred = df["predicted"].astype(str).to_numpy()
probs = df[prob_cols].to_numpy()

# Probability columns map to numeric class labels.
best_class = np.array(classes)[probs.argmax(axis=1)]
confidence = probs.max(axis=1)

# --------------------------------------------------
# 1. VALIDATE LABEL MAPPING
# --------------------------------------------------

print("\n========================================")
print("LABEL MAPPING CHECK")
print("========================================")

print("Actual classes:", sorted(np.unique(y_true)))
print("Predicted classes:", sorted(np.unique(y_pred)))

mismatch = np.sum(best_class != y_pred)

print("Argmax vs saved prediction mismatches:", mismatch)

# --------------------------------------------------
# 2. BASELINE
# --------------------------------------------------

baseline_f1 = f1_score(
    y_true, y_pred,
    labels=classes,
    average="macro",
    zero_division=0
)

baseline_acc = accuracy_score(y_true, y_pred)

print("\n========================================")
print("BASELINE PERFORMANCE")
print("========================================")
print(f"Macro F1: {baseline_f1:.5f}")
print(f"Accuracy: {baseline_acc:.5f}")

# --------------------------------------------------
# 3. CONFIDENCE ANALYSIS
# --------------------------------------------------

print("\n========================================")
print("CONFIDENCE ANALYSIS")
print("========================================")

for threshold in [0.50, 0.60, 0.70, 0.80, 0.90, 0.95, 0.99]:

    mask = confidence >= threshold

    if mask.sum() == 0:
        continue

    accuracy = np.mean(y_pred[mask] == y_true[mask])

    print(
        f"Confidence >= {threshold:.2f} | "
        f"Rows: {mask.sum():6d} | "
        f"Accuracy: {accuracy:.5f}"
    )

# --------------------------------------------------
# 4. OVERRIDE EXPERIMENTS
# --------------------------------------------------

print("\n========================================")
print("OVERRIDE EXPERIMENTS")
print("========================================")

for threshold in [0.50, 0.60, 0.70, 0.80, 0.90, 0.95, 0.99]:

    new_pred = y_pred.copy()

    mask = (
        (confidence >= threshold) &
        (best_class != y_pred)
    )

    new_pred[mask] = best_class[mask]

    score = f1_score(
        y_true,
        new_pred,
        labels=classes,
        average="macro",
        zero_division=0
    )

    acc = accuracy_score(y_true, new_pred)

    rescued = np.sum(
        (y_pred != y_true) &
        (new_pred == y_true)
    )

    damaged = np.sum(
        (y_pred == y_true) &
        (new_pred != y_true)
    )

    print(
        f"Threshold: {threshold:.2f} | "
        f"Changed: {mask.sum():6d} | "
        f"Rescued: {rescued:5d} | "
        f"Damaged: {damaged:5d} | "
        f"Macro F1: {score:.5f} | "
        f"Accuracy: {acc:.5f} | "
        f"F1 change: {score - baseline_f1:+.5f}"
    )

# --------------------------------------------------
# 5. CLASS-WISE PERFORMANCE
# --------------------------------------------------

print("\n========================================")
print("CLASS-WISE PERFORMANCE")
print("========================================")

print(
    classification_report(
        y_true,
        y_pred,
        labels=classes,
        target_names=[f"K{i:02d}" for i in range(11)],
        zero_division=0,
        digits=5
    )
)

# --------------------------------------------------
# 6. CLASS-WISE ERROR COUNTS
# --------------------------------------------------

print("\n========================================")
print("CLASS-WISE ERROR COUNTS")
print("========================================")

for i, c in enumerate(classes):

    actual_mask = y_true == c
    correct = np.sum(actual_mask & (y_pred == c))
    total = actual_mask.sum()
    incorrect = total - correct

    print(
        f"K{i:02d} | "
        f"Total: {total:6d} | "
        f"Correct: {correct:6d} | "
        f"Incorrect: {incorrect:6d}"
    )

print("\nAnalysis complete. Original CSV unchanged.")


import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, accuracy_score

# --------------------------------------------------
# 1. LOAD OUT-OF-FOLD PROBABILITIES
# --------------------------------------------------

FILE = "validation_v2/all_oof_probabilities.csv"

df = pd.read_csv(FILE)

classes = [f"K{i:02d}" for i in range(11)]
prob_cols = [f"p_{c}" for c in classes]

y_true = df["actual"].astype(str).to_numpy()
y_pred = df["predicted"].astype(str).to_numpy()
probs = df[prob_cols].to_numpy()

confidence = probs.max(axis=1)
best_class = np.array(classes)[probs.argmax(axis=1)]

# --------------------------------------------------
# 2. BASELINE PERFORMANCE
# --------------------------------------------------

baseline_f1 = f1_score(y_true, y_pred, average="macro")
baseline_acc = accuracy_score(y_true, y_pred)

print("\n========================================")
print("BASELINE PERFORMANCE")
print("========================================")
print(f"Macro F1 : {baseline_f1:.5f}")
print(f"Accuracy : {baseline_acc:.5f}")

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

    correct = (y_pred[mask] == y_true[mask]).sum()
    accuracy = correct / mask.sum()

    print(
        f"Confidence >= {threshold:.2f} | "
        f"Rows: {mask.sum():6d} | "
        f"Accuracy: {accuracy:.5f}"
    )

# --------------------------------------------------
# 4. TEST SIMPLE CONFIDENCE OVERRIDES
# --------------------------------------------------

print("\n========================================")
print("OVERRIDE EXPERIMENTS")
print("========================================")

for threshold in [0.50, 0.60, 0.70, 0.80, 0.90, 0.95, 0.99]:

    new_pred = y_pred.copy()

    # Only override when the probability-based
    # top class differs from the saved prediction.
    mask = (confidence >= threshold) & (best_class != y_pred)

    new_pred[mask] = best_class[mask]

    score = f1_score(y_true, new_pred, average="macro")
    acc = accuracy_score(y_true, new_pred)

    changed = mask.sum()

    print(
        f"Threshold: {threshold:.2f} | "
        f"Changed: {changed:6d} | "
        f"Macro F1: {score:.5f} | "
        f"Accuracy: {acc:.5f} | "
        f"F1 change: {score - baseline_f1:+.5f}"
    )

# --------------------------------------------------
# 5. CLASS-WISE BASELINE
# --------------------------------------------------

print("\n========================================")
print("CLASS-WISE BASELINE F1")
print("========================================")

for c in classes:
    mask = y_true == c

    if mask.sum() == 0:
        continue

    score = f1_score(
        y_true,
        y_pred,
        labels=[c],
        average="macro",
        zero_division=0
    )

    print(f"{c}: F1={score:.5f} | Actual rows={mask.sum()}")

print("\nAnalysis complete. Original CSV unchanged.")

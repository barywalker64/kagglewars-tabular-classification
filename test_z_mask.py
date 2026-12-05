
import pandas as pd
import numpy as np

from sklearn.metrics import (
    f1_score,
    accuracy_score,
    classification_report
)

# Load data
train = pd.read_csv("Train.csv")
oof = pd.read_csv("validation_v2/all_oof_probabilities.csv")

# Verify row alignment
assert len(train) == len(oof), "Train and OOF row counts differ!"
assert np.array_equal(
    train.index.to_numpy(),
    oof["row_index"].to_numpy()
), "OOF row order does not match Train!"

# Class labels and probability columns
labels = list(range(11))
prob_cols = [f"p_K{i:02d}" for i in labels]

y_true = oof["actual"].astype(int).to_numpy()
original = oof["predicted"].astype(int).to_numpy()

probs = oof[prob_cols].to_numpy().copy()

# Method 1: Original predictions
pred_original = original

# Method 2: Plain probability argmax
pred_argmax = probs.argmax(axis=1)

# Method 3: Z-based probability mask
pred_masked = probs.copy()

restricted_classes = [2, 6, 8, 10]
z_values = train["Z"].to_numpy()

for cls in restricted_classes:
    pred_masked[z_values != "P02", cls] = 0

pred_masked = pred_masked.argmax(axis=1)


def evaluate(name, predictions):
    print("\n" + "=" * 65)
    print(name)
    print("=" * 65)

    print("Macro F1:", round(
        f1_score(y_true, predictions, average="macro"), 6
    ))

    print("Accuracy:", round(
        accuracy_score(y_true, predictions), 6
    ))

    print("\nClass-wise F1:")
    report = classification_report(
        y_true,
        predictions,
        labels=labels,
        output_dict=True,
        zero_division=0
    )

    for cls in labels:
        print(
            f"K{cls:02d}: "
            f"{report[str(cls)]['f1-score']:.5f}"
        )


evaluate("ORIGINAL ENSEMBLE", pred_original)
evaluate("PLAIN ARGMAX", pred_argmax)
evaluate("Z-MASKED ARGMAX", pred_masked)

# Compare changes against original
changed = pred_masked != pred_original
correct_before = pred_original == y_true
correct_after = pred_masked == y_true

print("\n" + "=" * 65)
print("CHANGE ANALYSIS")
print("=" * 65)

print("Changed predictions:", changed.sum())
print("Previously incorrect, now correct:",
      np.sum(changed & ~correct_before & correct_after))
print("Previously correct, now incorrect:",
      np.sum(changed & correct_before & ~correct_after))

print("\nChanges by Z:")
comparison = pd.DataFrame({
    "Z": z_values,
    "changed": changed
})

print(
    comparison.groupby("Z")["changed"]
    .agg(["sum", "count", "mean"])
    .to_string()
)

print("\nChanges by actual class:")
for cls in labels:
    mask = y_true == cls
    print(
        f"K{cls:02d}: "
        f"{np.sum(changed & mask)} changed"
    )


import pandas as pd
import numpy as np

TRAIN_PATH = "Train.csv"
OOF_PATH = "validation_v2/all_oof_predictions.csv"

# Features that stood out in our previous analysis.
FEATURES = [
    "X046", "X015", "X055", "X035", "X013",
    "X007", "X048", "X026", "X010",
    "X019", "X021", "X052", "X016",
    "X054", "X028", "X040"
]

print("Loading files...")

train = pd.read_csv(TRAIN_PATH)
oof = pd.read_csv(OOF_PATH)

# Reconstruct the original training-row alignment.
rows = train.iloc[oof["row_index"].to_numpy()].copy()
rows = rows.reset_index(drop=True)

# Verify that OOF actual labels match Train.csv.
label_map = {
    f"K{i:02d}": i for i in range(11)
}

actual_from_train = rows["target"].map(label_map).to_numpy()
actual_from_oof = oof["actual"].to_numpy()

if not np.array_equal(actual_from_train, actual_from_oof):
    raise ValueError("Label alignment failed!")

rows["actual"] = actual_from_oof
rows["predicted"] = oof["predicted"].to_numpy()
rows["block"] = oof["block"].to_numpy()

print("Alignment verified.")
print()

summary = []

for block in sorted(rows["block"].unique()):

    b = rows[rows["block"] == block]

    # Actual K05 rows predicted as K01.
    mistaken = b[
        (b["actual"] == 5) &
        (b["predicted"] == 1)
    ]

    # Actual K05 rows correctly predicted as K05.
    correct = b[
        (b["actual"] == 5) &
        (b["predicted"] == 5)
    ]

    # Actual K01 rows.
    actual_k01 = b[b["actual"] == 1]

    total_k05 = len(mistaken) + len(correct)

    if total_k05 == 0:
        continue

    error_rate = len(mistaken) / total_k05

    print("=" * 75)
    print(f"BLOCK {block}")
    print(f"Total actual K05: {total_k05}")
    print(f"K05 predicted K01: {len(mistaken)}")
    print(f"K05 correctly predicted: {len(correct)}")
    print(f"K05-to-K01 error rate: {error_rate:.2%}")

    if len(mistaken) < 10 or len(correct) < 10:
        print("Not enough rows for a reliable feature comparison.")
        continue

    print()
    print("Feature median comparisons:")
    print("-" * 75)

    for feature in FEATURES:

        mis_median = mistaken[feature].median()
        correct_median = correct[feature].median()

        k01_median = actual_k01[feature].median()

        # Difference between misclassified and correctly
        # classified K05 rows.
        difference = mis_median - correct_median

        print(
            f"{feature:6s} | "
            f"Misclassified K05: {mis_median:11.3f} | "
            f"Correct K05: {correct_median:11.3f} | "
            f"Actual K01: {k01_median:11.3f} | "
            f"Difference: {difference:11.3f}"
        )

        summary.append({
            "block": block,
            "feature": feature,
            "misclassified_K05_median": mis_median,
            "correct_K05_median": correct_median,
            "actual_K01_median": k01_median,
            "median_difference": difference,
            "mistaken_rows": len(mistaken),
            "correct_rows": len(correct),
            "actual_K01_rows": len(actual_k01),
            "K05_to_K01_error_rate": error_rate
        })

print()
print("=" * 75)
print("SAVING RESULTS")

result = pd.DataFrame(summary)

output = "validation_v2/k05_cross_block_comparison.csv"
result.to_csv(output, index=False)

print(f"Saved to: {output}")
print("Analysis complete.")

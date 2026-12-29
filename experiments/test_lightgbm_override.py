
import pandas as pd
import numpy as np

from sklearn.metrics import f1_score


# ============================================================
# 1. LOAD PREDICTIONS
# ============================================================

original = pd.read_csv(
    "validation_v2/all_oof_predictions.csv"
)

lightgbm = pd.read_csv(
    "validation_v2/lightgbm_oof_probabilities.csv"
)

if not np.array_equal(
    original["row_index"],
    lightgbm["row_index"]
):
    raise ValueError("Row alignment problem!")

if not np.array_equal(
    original["actual"],
    lightgbm["actual"]
):
    raise ValueError("Actual labels do not match!")

actual = original["actual"].to_numpy()
original_pred = original["predicted"].to_numpy()

probability_columns = [
    f"p_K{i:02d}" for i in range(11)
]

probabilities = lightgbm[
    probability_columns
].to_numpy()

lightgbm_pred = probabilities.argmax(axis=1)
confidence = probabilities.max(axis=1)

blocks = original["block"].to_numpy()


# ============================================================
# 2. DEFINE THE ORIGINAL FIVE VALIDATION FOLDS
# ============================================================

fold_blocks = {
    1: [2, 7, 12, 17],
    2: [1, 6, 11, 16],
    3: [0, 5, 10, 15],
    4: [4, 9, 14, 18],
    5: [3, 8, 13]
}


# ============================================================
# 3. TEST CONFIDENCE THRESHOLDS
# ============================================================

thresholds = [
    0.40,
    0.45,
    0.50,
    0.55,
    0.60,
    0.65,
    0.70,
    0.75,
    0.80,
    0.85,
    0.90,
    0.95
]

results = []

baseline_f1 = f1_score(
    actual,
    original_pred,
    average="macro"
)

print("\nORIGINAL BASELINE:", round(baseline_f1, 6))
print("=" * 85)

for threshold in thresholds:

    # Start with original predictions.
    new_predictions = original_pred.copy()

    # Only override when LightGBM is confident.
    override = confidence >= threshold

    new_predictions[override] = lightgbm_pred[override]

    pooled_f1 = f1_score(
        actual,
        new_predictions,
        average="macro"
    )

    # Evaluate each original validation fold separately.
    fold_scores = []

    for fold, held_blocks in fold_blocks.items():

        mask = np.isin(blocks, held_blocks)

        fold_f1 = f1_score(
            actual[mask],
            new_predictions[mask],
            average="macro"
        )

        fold_scores.append(fold_f1)

    results.append({
        "threshold": threshold,
        "overridden_rows": int(override.sum()),
        "override_percentage": override.mean() * 100,
        "pooled_macro_f1": pooled_f1,
        "mean_fold_f1": np.mean(fold_scores),
        "fold_1": fold_scores[0],
        "fold_2": fold_scores[1],
        "fold_3": fold_scores[2],
        "fold_4": fold_scores[3],
        "fold_5": fold_scores[4]
    })

    print(
        f"Threshold: {threshold:.2f} | "
        f"Overrides: {override.sum():6d} | "
        f"Pooled F1: {pooled_f1:.6f} | "
        f"Mean Fold F1: {np.mean(fold_scores):.6f}"
    )


# ============================================================
# 4. SAVE RESULTS
# ============================================================

results_df = pd.DataFrame(results)

results_df.to_csv(
    "validation_v2/lightgbm_override_results.csv",
    index=False
)

print("\nDETAILED RESULTS")
print("=" * 85)
print(results_df.to_string(index=False))

print("\nSaved:")
print("validation_v2/lightgbm_override_results.csv")

print("\nExperiment complete!")



import pandas as pd
import numpy as np

from sklearn.metrics import (
    f1_score,
    classification_report,
    confusion_matrix
)

# ============================================================
# 1. LOAD BOTH MODELS' OOF PREDICTIONS
# ============================================================

original = pd.read_csv(
    "validation_v2/all_oof_predictions.csv"
)

lightgbm = pd.read_csv(
    "validation_v2/lightgbm_oof_probabilities.csv"
)

# ============================================================
# 2. CHECK ROW ALIGNMENT
# ============================================================

if not np.array_equal(
    original["row_index"],
    lightgbm["row_index"]
):
    raise ValueError("Row indices do not match!")

if not np.array_equal(
    original["actual"],
    lightgbm["actual"]
):
    raise ValueError("Actual labels do not match!")

actual = original["actual"].to_numpy()

original_pred = original["predicted"].to_numpy()

lightgbm_pred = lightgbm["predicted"].to_numpy()

# ============================================================
# 3. CHECK INDIVIDUAL PERFORMANCE
# ============================================================

original_f1 = f1_score(
    actual,
    original_pred,
    average="macro"
)

lightgbm_f1 = f1_score(
    actual,
    lightgbm_pred,
    average="macro"
)

print("\nMODEL COMPARISON")
print("=" * 60)

print("Original Macro F1:", round(original_f1, 6))
print("LightGBM Macro F1:", round(lightgbm_f1, 6))

# ============================================================
# 4. COMPARE CORRECT AND INCORRECT PREDICTIONS
# ============================================================

original_correct = original_pred == actual
lightgbm_correct = lightgbm_pred == actual

both_correct = np.sum(
    original_correct & lightgbm_correct
)

original_only = np.sum(
    original_correct & ~lightgbm_correct
)

lightgbm_only = np.sum(
    ~original_correct & lightgbm_correct
)

both_wrong = np.sum(
    ~original_correct & ~lightgbm_correct
)

print("\nCORRECTNESS OVERLAP")
print("=" * 60)

print("Both models correct:", both_correct)
print("Only original correct:", original_only)
print("Only LightGBM correct:", lightgbm_only)
print("Both models wrong:", both_wrong)

print(
    "\nPotential LightGBM rescues:",
    lightgbm_only
)

# ============================================================
# 5. CLASS-WISE PERFORMANCE
# ============================================================

print("\nORIGINAL CLASS REPORT")
print("=" * 60)

print(
    classification_report(
        actual,
        original_pred,
        labels=range(11),
        target_names=[f"K{i:02d}" for i in range(11)],
        zero_division=0
    )
)

print("\nLIGHTGBM CLASS REPORT")
print("=" * 60)

print(
    classification_report(
        actual,
        lightgbm_pred,
        labels=range(11),
        target_names=[f"K{i:02d}" for i in range(11)],
        zero_division=0
    )
)

# ============================================================
# 6. ANALYSE WHERE LIGHTGBM RESCUES THE ORIGINAL
# ============================================================

rescues = (
    ~original_correct
    & lightgbm_correct
)

rescue_table = pd.crosstab(
    actual[rescues],
    original_pred[rescues]
)

print("\nLIGHTGBM RESCUE BREAKDOWN")
print("=" * 60)

if rescues.sum() > 0:
    print(rescue_table.to_string())
else:
    print("No rescue cases found.")

# ============================================================
# 7. SAVE COMPARISON DATA
# ============================================================

comparison = pd.DataFrame({
    "row_index": original["row_index"],
    "actual": actual,
    "original_predicted": original_pred,
    "lightgbm_predicted": lightgbm_pred,
    "original_correct": original_correct,
    "lightgbm_correct": lightgbm_correct,
    "lightgbm_rescues_original": rescues
})

comparison.to_csv(
    "validation_v2/model_comparison.csv",
    index=False
)

print("\nSaved: validation_v2/model_comparison.csv")
print("\nComparison complete!")

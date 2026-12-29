
import pandas as pd
import numpy as np

from lightgbm import LGBMClassifier, early_stopping, log_evaluation
from sklearn.model_selection import GroupKFold
from sklearn.metrics import f1_score, accuracy_score


# ============================================================
# 1. LOAD DATA
# ============================================================

print("Loading training data...")

from pathlib import Path

DATA_DIR = Path(__file__).resolve().parents[2]
OUTPUT_DIR = DATA_DIR / "validation_v2"

train = pd.read_csv(DATA_DIR / "Train.csv")

print("Training shape:", train.shape)


# ============================================================
# 2. PREPARE FEATURES AND TARGET
# ============================================================

label_map = {
    f"K{i:02d}": i
    for i in range(11)
}

target = train["target"].map(label_map)

if target.isna().any():
    raise ValueError("Unknown target labels found!")

target = target.astype(int)

# Remove ID and target from model features.
X = train.drop(columns=["id", "target"]).copy()

# Treat Z as a categorical feature if it exists.
if "Z" in X.columns:
    X["Z"] = X["Z"].astype("category")

print("Feature count:", X.shape[1])
print("Number of classes:", target.nunique())


# ============================================================
# 3. CREATE THE SAME BLOCK GROUPS
# ============================================================

# Original validation used consecutive 5,000-row blocks.
blocks = np.arange(len(train)) // 5000

print("\nNumber of blocks:", len(np.unique(blocks)))

cv = GroupKFold(n_splits=5)


# ============================================================
# 4. PREPARE OUT-OF-FOLD STORAGE
# ============================================================

oof_probabilities = np.zeros((len(train), 11))
oof_predictions = np.full(len(train), -1)

fold_results = []


# ============================================================
# 5. TRAIN FIVE LIGHTGBM MODELS
# ============================================================

for fold, (train_idx, val_idx) in enumerate(
    cv.split(X, target, groups=blocks), start=1
):

    print("\n" + "=" * 65)
    print(f"FOLD {fold}/5")
    print("=" * 65)

    X_train = X.iloc[train_idx]
    X_val = X.iloc[val_idx]

    y_train = target.iloc[train_idx]
    y_val = target.iloc[val_idx]

    print("Training rows:", len(train_idx))
    print("Validation rows:", len(val_idx))

    held_blocks = sorted(np.unique(blocks[val_idx]).tolist())
    print("Validation blocks:", held_blocks)

    # --------------------------------------------------------
    # CREATE MODEL
    # --------------------------------------------------------

    model = LGBMClassifier(
        objective="multiclass",
        num_class=11,

        n_estimators=2000,
        learning_rate=0.03,

        num_leaves=31,
        max_depth=-1,

        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,

        reg_lambda=1.0,

        random_state=42,
        n_jobs=-1,
        verbosity=-1
    )

    # --------------------------------------------------------
    # TRAIN
    # --------------------------------------------------------

    model.fit(
        X_train,
        y_train,

        eval_set=[(X_val, y_val)],
        eval_metric="multi_logloss",

        callbacks=[
            early_stopping(
                stopping_rounds=100,
                verbose=True
            ),
            log_evaluation(period=100)
        ]
    )

    print(
        "Best iteration:",
        model.best_iteration_
    )

    # --------------------------------------------------------
    # PREDICT PROBABILITIES
    # --------------------------------------------------------

    probabilities = model.predict_proba(
        X_val,
        num_iteration=model.best_iteration_
    )

    # Make sure probability columns correspond to K00-K10.
    ordered_probabilities = np.zeros((len(val_idx), 11))

    for column, class_id in enumerate(model.classes_):
        ordered_probabilities[:, int(class_id)] = (
            probabilities[:, column]
        )

    predictions = ordered_probabilities.argmax(axis=1)

    # --------------------------------------------------------
    # SAVE OUT-OF-FOLD PREDICTIONS
    # --------------------------------------------------------

    oof_probabilities[val_idx] = ordered_probabilities
    oof_predictions[val_idx] = predictions

    # --------------------------------------------------------
    # EVALUATE THIS FOLD
    # --------------------------------------------------------

    fold_f1 = f1_score(
        y_val,
        predictions,
        average="macro"
    )

    fold_accuracy = accuracy_score(
        y_val,
        predictions
    )

    print("\nFold Macro F1:", round(fold_f1, 6))
    print("Fold Accuracy:", round(fold_accuracy, 6))

    fold_results.append({
        "fold": fold,
        "blocks": str(held_blocks),
        "macro_f1": fold_f1,
        "accuracy": fold_accuracy,
        "best_iteration": model.best_iteration_
    })


# ============================================================
# 6. CHECK ALL OOF PREDICTIONS
# ============================================================

if np.any(oof_predictions == -1):
    raise ValueError("Some training rows have no OOF prediction!")


# ============================================================
# 7. OVERALL RESULTS
# ============================================================

overall_f1 = f1_score(
    target,
    oof_predictions,
    average="macro"
)

overall_accuracy = accuracy_score(
    target,
    oof_predictions
)

print("\n" + "=" * 65)
print("FINAL LIGHTGBM RESULTS")
print("=" * 65)

print("Pooled OOF Macro F1:", round(overall_f1, 6))
print("Pooled OOF Accuracy:", round(overall_accuracy, 6))

results_df = pd.DataFrame(fold_results)

print("\nFOLD RESULTS:")
print(results_df.to_string(index=False))

print(
    "\nMean Fold Macro F1:",
    round(results_df["macro_f1"].mean(), 6)
)

print(
    "Fold Standard Deviation:",
    round(results_df["macro_f1"].std(), 6)
)


# ============================================================
# 8. SAVE ALL PREDICTIONS AND PROBABILITIES
# ============================================================

output = pd.DataFrame({
    "row_index": np.arange(len(train)),
    "block": blocks,
    "actual": target,
    "predicted": oof_predictions
})

for class_id in range(11):
    output[f"p_K{class_id:02d}"] = (
        oof_probabilities[:, class_id]
    )

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

output.to_csv(
    OUTPUT_DIR / "lightgbm_oof_probabilities.csv",
    index=False
)

results_df.to_csv(
    OUTPUT_DIR / "lightgbm_fold_results.csv",
    index=False
)

print("\nSaved:")
print("validation_v2/lightgbm_oof_probabilities.csv")
print("validation_v2/lightgbm_fold_results.csv")

print("\nLightGBM experiment complete!")

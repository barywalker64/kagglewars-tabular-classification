import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

train = pd.read_csv("Train.csv")
oof = pd.read_csv("validation_v2/all_oof_probabilities.csv")

label_map = {f"K{i:02d}": i for i in range(11)}
y_train = train["target"].map(label_map).to_numpy()
y = oof["actual"].astype(int).to_numpy()
probs = oof[[f"p_K{i:02d}" for i in range(11)]].to_numpy()
blocks = oof["block"].to_numpy()

folds = {
    1: [2, 7, 12, 17],
    2: [1, 6, 11, 16],
    3: [0, 5, 10, 15],
    4: [4, 9, 14, 18],
    5: [3, 8, 13]
}

exponents = [0.15, 0.20, 0.225, 0.25, 0.275, 0.30, 0.325, 0.35, 0.375, 0.40]

# Generate predictions using each fold's training prevalence.
predictions = {}

for exponent in exponents:
    pred = np.full(len(y), -1)

    for fold, held in folds.items():
        valid = np.isin(blocks, held)
        fit = ~valid

        prevalence = np.bincount(
            y_train[fit], minlength=11
        ) / fit.sum()

        pred[valid] = (
            probs[valid] / np.maximum(prevalence, 1e-12) ** exponent
        ).argmax(axis=1)

    predictions[exponent] = pred

print("\nNESTED EXPONENT SELECTION")
print("=" * 75)

outer_scores = []

for outer_fold, held in folds.items():
    test_mask = np.isin(blocks, held)
    selection_mask = ~test_mask

    scores = {
        e: f1_score(
            y[selection_mask],
            predictions[e][selection_mask],
            labels=range(11),
            average="macro",
            zero_division=0
        )
        for e in exponents
    }

    selected = max(scores, key=scores.get)

    score = f1_score(
        y[test_mask],
        predictions[selected][test_mask],
        labels=range(11),
        average="macro",
        zero_division=0
    )

    outer_scores.append(score)

    print(
        f"Fold {outer_fold}: selected exponent={selected:.3f} | "
        f"held-out F1={score:.6f}"
    )

print("\nNested mean F1:", round(np.mean(outer_scores), 6))
print("Nested fold std:", round(np.std(outer_scores), 6))

print("\nFIXED EXPONENT COMPARISON")
for e in [0.15, 0.25, 0.275, 0.30, 0.325, 0.35]:
    fold_scores = []

    for held in folds.values():
        mask = np.isin(blocks, held)
        fold_scores.append(
            f1_score(
                y[mask], predictions[e][mask],
                labels=range(11), average="macro",
                zero_division=0
            )
        )

    pooled = f1_score(
        y, predictions[e],
        labels=range(11), average="macro",
        zero_division=0
    )

    print(
        f"{e:.3f}: pooled={pooled:.6f}, "
        f"mean_fold={np.mean(fold_scores):.6f}"
    )

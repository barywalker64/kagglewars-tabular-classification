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

fold_blocks = {
    1: [2, 7, 12, 17],
    2: [1, 6, 11, 16],
    3: [0, 5, 10, 15],
    4: [4, 9, 14, 18],
    5: [3, 8, 13]
}

print("PREVALENCE CORRECTION SWEEP")
print("=" * 95)
print("Exponent | Pooled F1 | Mean Fold F1 | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5")

for exponent in [0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 0.60, 0.75, 1.0]:
    predictions = np.full(len(y), -1)
    fold_scores = []

    for fold, held in fold_blocks.items():
        mask = np.isin(blocks, held)
        training_mask = ~mask

        prevalence = np.bincount(
            y_train[training_mask], minlength=11
        ) / training_mask.sum()

        adjusted = probs[mask] / np.maximum(prevalence, 1e-12) ** exponent
        predictions[mask] = adjusted.argmax(axis=1)

        fold_scores.append(
            f1_score(y[mask], predictions[mask],
                     labels=range(11), average="macro", zero_division=0)
        )

    pooled = f1_score(
        y, predictions, labels=range(11),
        average="macro", zero_division=0
    )

    print(
        f"{exponent:8.2f} | {pooled:.6f} | {np.mean(fold_scores):.6f} | "
        + " | ".join(f"{s:.6f}" for s in fold_scores)
    )

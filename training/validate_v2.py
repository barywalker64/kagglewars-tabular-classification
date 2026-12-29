from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, accuracy_score
from sklearn.model_selection import GroupKFold

from train_kagglewars_v2 import (
    BLOCK_SIZE,
    labels,
    predict_classes,
)

# Competition data and validation outputs are kept outside the Git repository.
DATA_DIR = Path(__file__).resolve().parents[2]
TRAIN_FILE = DATA_DIR / "Train.csv"
OUTPUT_DIR = DATA_DIR / "validation_v2"

N_SPLITS = 5
ALL_CLASSES = np.arange(11)


def main():
    OUTPUT_DIR.mkdir(exist_ok=True)

    print("Loading training data...", flush=True)
    train = pd.read_csv(TRAIN_FILE, dtype={"id": str})
    y = labels(train)

    # Preserve the original 5,000-row batch boundaries.
    groups = train.index.to_numpy() // BLOCK_SIZE
    unique_blocks = np.unique(groups)

    print(f"Training rows: {len(train):,}")
    print(f"Number of original blocks: {len(unique_blocks)}")
    print(f"Number of classes: {len(np.unique(y))}")
    print(f"Running {N_SPLITS}-fold block validation.")
    print("Each fold holds out complete blocks.\n")

    splitter = GroupKFold(n_splits=N_SPLITS)
    oof_predictions = np.full(len(train), -1, dtype=int)
    fold_scores = []

    for fold, (train_idx, valid_idx) in enumerate(
        splitter.split(train, y, groups), start=1
    ):
        train_part = train.iloc[train_idx].copy()
        valid_part = train.iloc[valid_idx].copy()

        held_blocks = np.unique(groups[valid_idx])

        print("=" * 65)
        print(f"FOLD {fold}/{N_SPLITS}")
        print(f"Training rows:   {len(train_part):,}")
        print(f"Validation rows: {len(valid_part):,}")
        print(f"Held-out blocks: {held_blocks.tolist()}")
        print("Training the original five-model ensemble...", flush=True)

        predictions = predict_classes(
            train_part,
            valid_part.drop(columns=["target"]),
        )

        oof_predictions[valid_idx] = predictions

        score = f1_score(
            y[valid_idx],
            predictions,
            labels=ALL_CLASSES,
            average="macro",
            zero_division=0,
        )

        accuracy = accuracy_score(y[valid_idx], predictions)

        fold_scores.append(score)

        print(f"\nFold {fold} Macro F1: {score:.5f}")
        print(f"Fold {fold} Accuracy: {accuracy:.5f}")

        fold_result = pd.DataFrame({
            "row_index": valid_idx,
            "block": groups[valid_idx],
            "actual": y[valid_idx],
            "predicted": predictions,
        })

        fold_result.to_csv(
            OUTPUT_DIR / f"fold_{fold}_predictions.csv",
            index=False,
        )

        del train_part, valid_part, predictions

    if np.any(oof_predictions < 0):
        raise RuntimeError("Some rows did not receive an OOF prediction.")

    overall = f1_score(
        y,
        oof_predictions,
        labels=ALL_CLASSES,
        average="macro",
        zero_division=0,
    )

    accuracy = accuracy_score(y, oof_predictions)

    print("\n" + "=" * 65)
    print("FINAL BLOCK VALIDATION RESULTS")
    print("=" * 65)

    for i, score in enumerate(fold_scores, start=1):
        print(f"Fold {i}: {score:.5f}")

    print(f"\nMean fold Macro F1: {np.mean(fold_scores):.5f}")
    print(f"Fold score std:    {np.std(fold_scores):.5f}")
    print(f"Combined OOF F1:   {overall:.5f}")
    print(f"Combined accuracy:{accuracy:.5f}")

    result = pd.DataFrame({
        "row_index": np.arange(len(train)),
        "block": groups,
        "actual": y,
        "predicted": oof_predictions,
    })

    result.to_csv(
        OUTPUT_DIR / "all_oof_predictions.csv",
        index=False,
    )

    print(f"\nResults saved in: {OUTPUT_DIR.resolve()}")


if __name__ == "__main__":
    main()
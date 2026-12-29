
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, accuracy_score
from sklearn.model_selection import GroupKFold

from train_kagglewars_v2 import (
    BLOCK_SIZE,
    labels,
    predict_probabilities,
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

    groups = train.index.to_numpy() // BLOCK_SIZE

    splitter = GroupKFold(n_splits=N_SPLITS)

    oof_probabilities = np.full((len(train), 11), np.nan)

    for fold, (train_idx, valid_idx) in enumerate(
        splitter.split(train, y, groups), start=1
    ):
        train_part = train.iloc[train_idx].copy()
        valid_part = train.iloc[valid_idx].copy()

        held_blocks = np.unique(groups[valid_idx])

        print("\n" + "=" * 65)
        print(f"FOLD {fold}/{N_SPLITS}")
        print(f"Training rows: {len(train_part):,}")
        print(f"Validation rows: {len(valid_part):,}")
        print(f"Held-out blocks: {held_blocks.tolist()}")

        probabilities = predict_probabilities(
            train_part,
            valid_part.drop(columns=["target"]),
        )

        if probabilities.shape != (len(valid_idx), 11):
            raise ValueError("Unexpected probability array shape.")

        oof_probabilities[valid_idx] = probabilities

        prevalence = np.bincount(
            labels(train_part), minlength=11
        ) / len(train_part)

        predictions = (
            probabilities / prevalence**0.15
        ).argmax(axis=1)

        score = f1_score(
            y[valid_idx],
            predictions,
            labels=ALL_CLASSES,
            average="macro",
            zero_division=0,
        )

        accuracy = accuracy_score(y[valid_idx], predictions)

        print(f"Fold {fold} Macro F1: {score:.5f}")
        print(f"Fold {fold} Accuracy: {accuracy:.5f}")

        del train_part, valid_part, probabilities, predictions

    if not np.isfinite(oof_probabilities).all():
        raise RuntimeError("Some rows are missing probability predictions.")

    result = pd.DataFrame({
        "row_index": np.arange(len(train)),
        "block": groups,
        "actual": y,
    })

    for class_number in ALL_CLASSES:
        result[f"p_K{class_number:02d}"] = (
            oof_probabilities[:, class_number]
        )

    result["predicted"] = (
        oof_probabilities
        / (
            np.bincount(y, minlength=11) / len(y)
        )**0.15
    ).argmax(axis=1)

    output_file = OUTPUT_DIR / "all_oof_probabilities.csv"

    result.to_csv(output_file, index=False)

    print("\n" + "=" * 65)
    print("PROBABILITY VALIDATION COMPLETE")
    print("=" * 65)
    print(f"Rows saved: {len(result):,}")
    print(f"Probability columns: 11")
    print(f"Saved to: {output_file.resolve()}")


if __name__ == "__main__":
    main()

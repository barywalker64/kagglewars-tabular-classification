
import pandas as pd
import numpy as np

FILE = r"D:\KaggleWars\validation_v2\all_oof_predictions.csv"

df = pd.read_csv(FILE)

classes = sorted(df["actual"].unique())

with open(r"D:\KaggleWars\block_diagnostics.txt", "w", encoding="utf-8") as f:

    def section(title):
        f.write("\n" + "=" * 75 + "\n")
        f.write(title + "\n")
        f.write("=" * 75 + "\n")

    # 1. Actual class distribution in each block
    section("1. ACTUAL CLASS COUNTS BY BLOCK")

    actual_counts = pd.crosstab(df["block"], df["actual"])
    actual_counts = actual_counts.reindex(columns=classes, fill_value=0)
    f.write(actual_counts.to_string())

    # 2. Predicted class distribution in each block
    section("2. PREDICTED CLASS COUNTS BY BLOCK")

    predicted_counts = pd.crosstab(df["block"], df["predicted"])
    predicted_counts = predicted_counts.reindex(columns=classes, fill_value=0)
    f.write(predicted_counts.to_string())

    # 3. Recall for every class in every block
    section("3. CLASS RECALL BY BLOCK")

    recall_table = pd.DataFrame(index=sorted(df["block"].unique()),
                                columns=classes, dtype=float)

    for block, group in df.groupby("block"):
        for cls in classes:
            actual_mask = group["actual"] == cls
            support = actual_mask.sum()

            if support == 0:
                recall_table.loc[block, cls] = np.nan
            else:
                correct = (
                    (group["actual"] == cls) &
                    (group["predicted"] == cls)
                ).sum()
                recall_table.loc[block, cls] = correct / support

    f.write(recall_table.round(3).to_string())

    # 4. Actual class proportions by block
    section("4. ACTUAL CLASS PERCENTAGES BY BLOCK")

    proportions = actual_counts.div(actual_counts.sum(axis=1), axis=0) * 100
    f.write(proportions.round(1).to_string())

    # 5. Overall prediction bias
    section("5. OVERALL ACTUAL VS PREDICTED COUNTS")

    overall = pd.DataFrame({
        "actual": df["actual"].value_counts(),
        "predicted": df["predicted"].value_counts()
    }).fillna(0).astype(int).sort_index()

    overall["difference"] = overall["predicted"] - overall["actual"]
    f.write(overall.to_string())

    # 6. Block-level summary
    section("6. BLOCK SUMMARY")

    summary = []

    for block, group in df.groupby("block"):
        actual_classes = group["actual"].nunique()
        predicted_classes = group["predicted"].nunique()

        summary.append({
            "block": block,
            "rows": len(group),
            "actual_classes": actual_classes,
            "predicted_classes": predicted_classes,
            "actual_majority_class": group["actual"].mode().iloc[0],
            "actual_majority_pct": (
                group["actual"].value_counts(normalize=True).max() * 100
            ),
            "prediction_majority_class": group["predicted"].mode().iloc[0],
            "prediction_majority_pct": (
                group["predicted"].value_counts(normalize=True).max() * 100
            )
        })

    f.write(pd.DataFrame(summary).to_string(index=False))

print("Block diagnostics saved to D:\\KaggleWars\\block_diagnostics.txt")

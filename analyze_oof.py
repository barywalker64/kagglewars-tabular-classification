
import pandas as pd
import numpy as np
from sklearn.metrics import (
    f1_score,
    accuracy_score,
    classification_report,
    confusion_matrix
)

# Load your complete OOF predictions
FILE = r"D:\KaggleWars\validation_v2\all_oof_predictions.csv"

df = pd.read_csv(FILE)

print("=" * 65)
print("KAGGLE WARS - OOF ANALYSIS")
print("=" * 65)

# Basic information
print("\n1. DATASET INFORMATION")
print("-" * 65)
print("Total rows:", len(df))
print("Columns:", list(df.columns))
print("Number of blocks:", df["block"].nunique())
print("Missing values:\n", df.isnull().sum())

# Overall performance
print("\n2. OVERALL MODEL PERFORMANCE")
print("-" * 65)

print("Accuracy:", round(accuracy_score(df["actual"], df["predicted"]), 6))
print("Macro F1:", round(
    f1_score(df["actual"], df["predicted"], average="macro"), 6
))
print("Weighted F1:", round(
    f1_score(df["actual"], df["predicted"], average="weighted"), 6
))

# Per-class performance
print("\n3. CLASSIFICATION REPORT")
print("-" * 65)

print(classification_report(
    df["actual"],
    df["predicted"],
    labels=sorted(df["actual"].unique()),
    zero_division=0
))

# Confusion matrix
print("\n4. CONFUSION MATRIX")
print("-" * 65)

classes = sorted(df["actual"].unique())

cm = confusion_matrix(
    df["actual"],
    df["predicted"],
    labels=classes
)

print("Class order:", classes)
print(pd.DataFrame(cm, index=classes, columns=classes).to_string())

# Most common misclassification pairs
print("\n5. MOST COMMON MISCLASSIFICATIONS")
print("-" * 65)

errors = df[df["actual"] != df["predicted"]].copy()

pairs = (
    errors.groupby(["actual", "predicted"])
    .size()
    .sort_values(ascending=False)
    .head(25)
)

for (actual, predicted), count in pairs.items():
    print(f"{actual} -> {predicted}: {count} times")

# Performance by block
print("\n6. PERFORMANCE BY BLOCK")
print("-" * 65)

block_results = []

for block, group in df.groupby("block"):
    block_results.append({
        "block": block,
        "rows": len(group),
        "accuracy": accuracy_score(group["actual"], group["predicted"]),
        "macro_f1": f1_score(
            group["actual"], group["predicted"], average="macro"
        )
    })

block_df = pd.DataFrame(block_results).sort_values("block")

print(block_df.to_string(index=False))

print("\nWorst 5 blocks:")
print(
    block_df.sort_values("macro_f1")
    .head(5)
    .to_string(index=False)
)

print("\nBest 5 blocks:")
print(
    block_df.sort_values("macro_f1", ascending=False)
    .head(5)
    .to_string(index=False)
)

# Class performance inside each block
print("\n7. CLASS PERFORMANCE BY BLOCK")
print("-" * 65)

for block, group in df.groupby("block"):
    scores = f1_score(
        group["actual"],
        group["predicted"],
        labels=classes,
        average=None,
        zero_division=0
    )

    print(f"\nBlock {block}:")
    for cls, score in zip(classes, scores):
        print(f"  {cls}: {score:.4f}")

# Save a compact report
with open(r"D:\KaggleWars\oof_analysis_report.txt", "w", encoding="utf-8") as f:
    import contextlib

    with contextlib.redirect_stdout(f):
        print("KAGGLE WARS - OOF ANALYSIS")
        print("Rows:", len(df))
        print("Blocks:", df["block"].nunique())

        print("\nOVERALL PERFORMANCE")
        print("Accuracy:", accuracy_score(df["actual"], df["predicted"]))
        print("Macro F1:", f1_score(df["actual"], df["predicted"], average="macro"))
        print("Weighted F1:", f1_score(df["actual"], df["predicted"], average="weighted"))

        print("\nCLASSIFICATION REPORT")
        print(classification_report(df["actual"], df["predicted"], zero_division=0))

        print("\nCONFUSION MATRIX")
        print(pd.DataFrame(cm, index=classes, columns=classes))

        print("\nTOP 25 MISCLASSIFICATIONS")
        print(pairs)

        print("\nBLOCK PERFORMANCE")
        print(block_df.to_string(index=False))

        print("\nCLASS PERFORMANCE BY BLOCK")
        for block, group in df.groupby("block"):
            scores = f1_score(
                group["actual"], group["predicted"],
                labels=classes, average=None, zero_division=0
            )
            print(f"\nBlock {block}:")
            for cls, score in zip(classes, scores):
                print(f"  {cls}: {score:.4f}")

print("\n" + "=" * 65)
print("ANALYSIS COMPLETE")
print("Report saved to D:\\KaggleWars\\oof_analysis_report.txt")
print("=" * 65)

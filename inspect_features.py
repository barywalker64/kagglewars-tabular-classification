
import pandas as pd
import numpy as np

TRAIN = r"D:\KaggleWars\Train.csv"
OOF = r"D:\KaggleWars\validation_v2\all_oof_predictions.csv"

train = pd.read_csv(TRAIN)
oof = pd.read_csv(OOF)

# Join OOF information to the original training features
df = train.merge(
    oof[["row_index", "block"]],
    left_index=True,
    right_on="row_index"
)

features = [c for c in train.columns if c.startswith("X")]

with open(r"D:\KaggleWars\feature_diagnostics.txt", "w", encoding="utf-8") as f:

    # 1. Feature statistics by block
    f.write("=" * 75 + "\n")
    f.write("1. FEATURE DISTRIBUTION BY BLOCK\n")
    f.write("=" * 75 + "\n")

    block_stats = df.groupby("block")[features].mean().T

    # Show features with the largest variation in block means
    variation = block_stats.std(axis=1).sort_values(ascending=False)

    selected = variation.head(20).index
    f.write(block_stats.loc[selected].round(4).to_string())
    f.write("\n\nTop 20 features by variation in block means:\n")
    f.write(variation.head(20).to_string())

    # 2. Feature statistics by class
    f.write("\n\n" + "=" * 75 + "\n")
    f.write("2. FEATURE DISTRIBUTION BY CLASS\n")
    f.write("=" * 75 + "\n")

    class_stats = df.groupby("target")[features].mean().T

    class_variation = class_stats.std(axis=1).sort_values(ascending=False)
    selected = class_variation.head(20).index

    f.write(class_stats.loc[selected].round(4).to_string())
    f.write("\n\nTop 20 features by variation between class means:\n")
    f.write(class_variation.head(20).to_string())

    # 3. Class counts and missingness by block
    f.write("\n\n" + "=" * 75 + "\n")
    f.write("3. CLASS COUNTS BY BLOCK\n")
    f.write("=" * 75 + "\n")

    f.write(pd.crosstab(df["block"], df["target"]).to_string())

    f.write("\n\n" + "=" * 75 + "\n")
    f.write("4. MISSING VALUES BY BLOCK\n")
    f.write("=" * 75 + "\n")

    missing = df.groupby("block")[features].apply(
        lambda x: x.isna().mean() * 100
    )

    f.write(missing.round(2).to_string())

print("Saved feature diagnostics to D:\\KaggleWars\\feature_diagnostics.txt")

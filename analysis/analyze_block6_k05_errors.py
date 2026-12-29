
import pandas as pd
import numpy as np

TRAIN = r"D:\KaggleWars\Train.csv"
OOF = r"D:\KaggleWars\validation_v2\all_oof_predictions.csv"

print("Loading files...")

train = pd.read_csv(TRAIN)
oof = pd.read_csv(OOF)

# Reconstruct the exact training-row order used by OOF.
row_indices = oof["row_index"].astype(int)
data = train.iloc[row_indices.to_numpy()].reset_index(drop=True)

data["block"] = oof["block"].to_numpy()
data["actual"] = oof["actual"].astype(int).to_numpy()
data["predicted"] = oof["predicted"].astype(int).to_numpy()

# Verify labels again.
train_labels = (
    data["target"]
    .astype(str)
    .str.extract(r"K(\d+)$")[0]
    .astype(int)
)

if not (train_labels == data["actual"]).all():
    raise ValueError("Label alignment failed!")

feature_cols = [
    col for col in train.columns
    if col not in ["id", "target"]
]

data["missing_count"] = data[feature_cols].isna().sum(axis=1)

# Create a missingness signature for each row.
data["signature"] = data[feature_cols].isna().apply(
    lambda row: tuple(
        feature_cols[i]
        for i, missing in enumerate(row)
        if missing
    ),
    axis=1
)

# ============================================================
# 1. BLOCK 6: K05 PREDICTION PERFORMANCE
# ============================================================

print("\n" + "=" * 65)
print("1. BLOCK 6: K05 PREDICTION PERFORMANCE")
print("=" * 65)

block6_k05 = data[
    (data["block"] == 6) &
    (data["actual"] == 5)
].copy()

print("Total actual K05 rows:", len(block6_k05))

print("\nPredicted class distribution:")

print(
    block6_k05["predicted"]
    .value_counts()
    .sort_index()
    .rename(index=lambda x: f"K{x:02d}")
    .to_string()
)

print("\nOverall K05 recall in Block 6:")

correct = (block6_k05["predicted"] == 5).sum()

print("Correct K05 predictions:", correct)
print("Incorrect K05 predictions:", len(block6_k05) - correct)
print("K05 recall:", round(correct / len(block6_k05), 4))

# ============================================================
# 2. K05 PERFORMANCE BY MISSINGNESS SIGNATURE
# ============================================================

print("\n" + "=" * 65)
print("2. K05 PERFORMANCE BY MISSINGNESS SIGNATURE")
print("=" * 65)

results = []

for signature, group in block6_k05.groupby("signature"):

    total = len(group)
    correct = (group["predicted"] == 5).sum()
    predicted_k01 = (group["predicted"] == 1).sum()

    results.append({
        "missing_count": len(signature),
        "rows": total,
        "correct_K05": correct,
        "K05_recall_pct": round(correct / total * 100, 2),
        "predicted_K01": predicted_k01,
        "K05_to_K01_pct": round(predicted_k01 / total * 100, 2)
    })

results = pd.DataFrame(results).sort_values(
    ["missing_count", "rows"]
)

print(results.to_string(index=False))

# ============================================================
# 3. EXACT PREDICTION DISTRIBUTION PER SIGNATURE
# ============================================================

print("\n" + "=" * 65)
print("3. PREDICTION DISTRIBUTION PER SIGNATURE")
print("=" * 65)

for signature, group in block6_k05.groupby("signature"):

    print("\nMissing feature count:", len(signature))
    print("Rows:", len(group))
    print("Missing features:", signature)

    print("\nPredictions:")

    counts = (
        group["predicted"]
        .value_counts()
        .sort_index()
    )

    for predicted_class, count in counts.items():

        percentage = count / len(group) * 100

        print(
            f"K{predicted_class:02d}: "
            f"{count} rows ({percentage:.2f}%)"
        )

# ============================================================
# 4. COMPARE ALL ACTUAL CLASSES BY SIGNATURE IN BLOCK 6
# ============================================================

print("\n" + "=" * 65)
print("4. ALL CLASSES BY MISSINGNESS SIGNATURE")
print("=" * 65)

block6 = data[data["block"] == 6].copy()

summary = (
    block6.groupby(
        ["missing_count", "actual", "predicted"],
        observed=True
    )
    .size()
    .reset_index(name="rows")
)

for missing_count in sorted(block6["missing_count"].unique()):

    subset = summary[
        summary["missing_count"] == missing_count
    ]

    print(f"\n--- Missing feature count: {missing_count} ---")

    table = subset.pivot_table(
        index="actual",
        columns="predicted",
        values="rows",
        fill_value=0
    )

    table.index = [f"K{x:02d}" for x in table.index]
    table.columns = [f"K{x:02d}" for x in table.columns]

    print(table.to_string())

# ============================================================
# 5. K05 ERRORS ACROSS ALL BLOCKS
# ============================================================

print("\n" + "=" * 65)
print("5. K05 -> K01 ERRORS ACROSS ALL BLOCKS")
print("=" * 65)

all_k05 = data[data["actual"] == 5].copy()

all_k05["predicted_K01"] = (
    all_k05["predicted"] == 1
)

print(
    all_k05.groupby("block")
    .agg(
        K05_rows=("actual", "size"),
        K05_to_K01=("predicted_K01", "sum"),
        mean_missing=("missing_count", "mean")
    )
    .assign(
        K05_to_K01_pct=lambda x:
        (x["K05_to_K01"] / x["K05_rows"] * 100).round(2)
    )
    .round(2)
    .to_string()
)

print("\n" + "=" * 65)
print("DIAGNOSTIC COMPLETE")
print("=" * 65)

print("No files were modified.")


import pandas as pd
import numpy as np

# ============================================================
# FILE PATHS
# ============================================================

TRAIN = r"D:\KaggleWars\Train.csv"
OOF = r"D:\KaggleWars\validation_v2\all_oof_predictions.csv"

# ============================================================
# LOAD FILES
# ============================================================

print("Loading files...")

train = pd.read_csv(TRAIN)
oof = pd.read_csv(OOF)

print("Files loaded successfully.")

# ============================================================
# 1. ALIGN OOF ROWS WITH TRAINING ROWS
# ============================================================

print("\n" + "=" * 65)
print("1. CHECKING ROW AND LABEL ALIGNMENT")
print("=" * 65)

row_indices = oof["row_index"].astype(int)

if not row_indices.between(0, len(train) - 1).all():
    raise ValueError("Some OOF row indices are outside Train.csv.")

if row_indices.nunique() != len(oof):
    raise ValueError("Duplicate OOF row indices found.")

# Retrieve the original training rows in OOF order.
matched_train = train.iloc[row_indices.to_numpy()].copy()
matched_train = matched_train.reset_index(drop=True)

actual = oof["actual"].astype(int).reset_index(drop=True)

# Convert labels such as K03 into integer 3.
train_labels = (
    matched_train["target"]
    .astype(str)
    .str.strip()
    .str.extract(r"K(\d+)$")[0]
)

if train_labels.isna().any():
    raise ValueError("Could not convert some Train.csv target labels.")

train_labels = train_labels.astype(int)

matches = train_labels == actual

print("Train rows:", len(train))
print("OOF rows:", len(oof))
print("Unique OOF row indices:", row_indices.nunique())
print("Matching labels:", int(matches.sum()))
print("Mismatching labels:", int((~matches).sum()))
print("Match percentage:", round(matches.mean() * 100, 4), "%")

if not matches.all():
    print("\nFirst mismatched rows:")
    print(pd.DataFrame({
        "row_index": row_indices[~matches].to_numpy(),
        "train_target": train_labels[~matches].to_numpy(),
        "oof_actual": actual[~matches].to_numpy()
    }).head(30).to_string(index=False))

    raise ValueError("OOF labels do not match Train.csv.")

print("\nAlignment verified successfully!")

# ============================================================
# 2. CREATE COMBINED DATAFRAME
# ============================================================

data = matched_train.copy()

data["block"] = oof["block"].to_numpy()
data["actual"] = actual.to_numpy()
data["predicted"] = oof["predicted"].astype(int).to_numpy()

# Feature columns: exclude ID and target.
feature_cols = [
    col for col in train.columns
    if col not in ["id", "target"]
]

# Missing-value count for each row.
data["missing_count"] = data[feature_cols].isna().sum(axis=1)

# Convenient class names for displaying results.
data["class_name"] = data["actual"].map(
    lambda x: f"K{x:02d}"
)

# ============================================================
# 3. MISSINGNESS BY BLOCK AND CLASS
# ============================================================

print("\n" + "=" * 65)
print("2. MISSINGNESS BY BLOCK AND CLASS")
print("=" * 65)

missing_by_block_class = (
    data.groupby(["block", "class_name"], observed=True)
    .agg(
        rows=("actual", "size"),
        mean_missing=("missing_count", "mean"),
        median_missing=("missing_count", "median"),
        max_missing=("missing_count", "max"),
        rows_with_missing=("missing_count", lambda x: (x > 0).sum())
    )
    .reset_index()
)

missing_by_block_class["mean_missing"] = (
    missing_by_block_class["mean_missing"].round(2)
)

missing_by_block_class["rows_with_missing_pct"] = (
    missing_by_block_class["rows_with_missing"]
    / missing_by_block_class["rows"] * 100
).round(2)

print(missing_by_block_class.to_string(index=False))

# ============================================================
# 4. BLOCK 6: K05 VS OTHER CLASSES
# ============================================================

print("\n" + "=" * 65)
print("3. BLOCK 6: K05 VS OTHER CLASSES")
print("=" * 65)

block6 = data[data["block"] == 6].copy()

if block6.empty:
    print("Block 6 was not found.")

else:
    block6["group"] = np.where(
        block6["actual"] == 5,
        "K05",
        "Other classes"
    )

    print("\nRow counts:")
    print(block6["group"].value_counts().to_string())

    print("\nMissing-value statistics:")

    print(
        block6.groupby("group")["missing_count"]
        .agg(["count", "mean", "median", "std", "min", "max"])
        .round(2)
        .to_string()
    )

    print("\nMissing-value count distribution:")

    distribution = (
        block6.groupby(["group", "missing_count"])
        .size()
        .unstack(fill_value=0)
    )

    print(distribution.to_string())

# ============================================================
# 5. INDIVIDUAL FEATURES: BLOCK 6 K05 VS OTHER CLASSES
# ============================================================

print("\n" + "=" * 65)
print("4. FEATURE-LEVEL MISSINGNESS IN BLOCK 6")
print("=" * 65)

if not block6.empty:

    k05 = block6[block6["actual"] == 5]
    other = block6[block6["actual"] != 5]

    feature_results = []

    for col in feature_cols:

        k05_pct = k05[col].isna().mean() * 100
        other_pct = other[col].isna().mean() * 100

        feature_results.append({
            "feature": col,
            "K05_missing_pct": k05_pct,
            "other_missing_pct": other_pct,
            "difference": k05_pct - other_pct
        })

    feature_results = pd.DataFrame(feature_results)

    feature_results["K05_missing_pct"] = (
        feature_results["K05_missing_pct"].round(2)
    )

    feature_results["other_missing_pct"] = (
        feature_results["other_missing_pct"].round(2)
    )

    feature_results["difference"] = (
        feature_results["difference"].round(2)
    )

    feature_results["absolute_difference"] = (
        feature_results["difference"].abs()
    )

    feature_results = feature_results.sort_values(
        "absolute_difference",
        ascending=False
    )

    print(
        feature_results.drop(
            columns=["absolute_difference"]
        ).head(30).to_string(index=False)
    )

# ============================================================
# 6. K05 MISSINGNESS ACROSS ALL BLOCKS
# ============================================================

print("\n" + "=" * 65)
print("5. K05 MISSINGNESS ACROSS BLOCKS")
print("=" * 65)

k05_all = data[data["actual"] == 5].copy()

if k05_all.empty:
    print("No K05 rows found.")

else:
    k05_by_block = (
        k05_all.groupby("block")
        .agg(
            rows=("actual", "size"),
            mean_missing=("missing_count", "mean"),
            median_missing=("missing_count", "median"),
            rows_with_missing=(
                "missing_count",
                lambda x: (x > 0).sum()
            )
        )
        .reset_index()
    )

    k05_by_block["mean_missing"] = (
        k05_by_block["mean_missing"].round(2)
    )

    k05_by_block["rows_with_missing_pct"] = (
        k05_by_block["rows_with_missing"]
        / k05_by_block["rows"] * 100
    ).round(2)

    print(k05_by_block.to_string(index=False))

# ============================================================
# 7. COMMON MISSINGNESS SIGNATURES IN BLOCK 6
# ============================================================

print("\n" + "=" * 65)
print("6. COMMON MISSINGNESS SIGNATURES IN BLOCK 6")
print("=" * 65)

if not block6.empty:

    # A signature identifies which features are missing in a row.
    block6_signatures = block6[feature_cols].isna().apply(
        lambda row: tuple(
            feature_cols[i]
            for i, missing in enumerate(row)
            if missing
        ),
        axis=1
    )

    block6["missing_signature"] = block6_signatures

    signature_results = (
        block6.groupby(
            ["actual", "missing_signature"],
            observed=True
        )
        .size()
        .reset_index(name="count")
        .sort_values("count", ascending=False)
    )

    signature_results["class_name"] = signature_results["actual"].map(
        lambda x: f"K{x:02d}"
    )

    print("\nTop 20 signatures across all Block 6 classes:")

    for _, row in signature_results.head(20).iterrows():
        print(
            f"\nClass: {row['class_name']} | "
            f"Rows: {row['count']}"
        )
        print("Missing features:", row["missing_signature"])

    print("\nTop signatures among Block 6 K05 rows:")

    k05_signatures = (
        block6[block6["actual"] == 5]["missing_signature"]
        .value_counts()
        .head(15)
    )

    for signature, count in k05_signatures.items():
        print(f"\nRows: {count}")
        print("Missing features:", signature)

# ============================================================
# 8. COMMON MISSINGNESS SIGNATURES FOR K05 ACROSS BLOCKS
# ============================================================

print("\n" + "=" * 65)
print("7. K05 MISSINGNESS SIGNATURES ACROSS BLOCKS")
print("=" * 65)

if not k05_all.empty:

    k05_all["missing_signature"] = (
        k05_all[feature_cols].isna().apply(
            lambda row: tuple(
                feature_cols[i]
                for i, missing in enumerate(row)
                if missing
            ),
            axis=1
        )
    )

    signature_by_block = (
        k05_all.groupby(
            ["block", "missing_signature"],
            observed=True
        )
        .size()
        .reset_index(name="count")
        .sort_values(
            ["block", "count"],
            ascending=[True, False]
        )
    )

    for block in sorted(k05_all["block"].unique()):

        print(f"\n--- Block {block} ---")

        block_signatures = signature_by_block[
            signature_by_block["block"] == block
        ].head(5)

        for _, row in block_signatures.iterrows():
            print(f"Rows: {row['count']}")
            print("Missing features:", row["missing_signature"])

# ============================================================
# 9. SAVE RESULTS
# ============================================================

OUTPUT = r"D:\KaggleWars\validation_v2\missingness_diagnostics.csv"

summary = data[
    ["id", "block", "actual", "predicted", "missing_count"]
].copy()

summary.to_csv(OUTPUT, index=False)

print("\n" + "=" * 65)
print("DIAGNOSTIC COMPLETE")
print("=" * 65)

print("Saved row-level missingness data to:")
print(OUTPUT)

print("Original Train.csv and OOF files were not modified.")

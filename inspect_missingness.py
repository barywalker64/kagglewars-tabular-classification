
import pandas as pd

# --------------------------------------------------
# FILE PATHS
# --------------------------------------------------

TRAIN = r"D:\KaggleWars\Train.csv"

OOF = r"D:\KaggleWars\validation_v2\all_oof_predictions.csv"


# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

print("Loading files...")

train = pd.read_csv(TRAIN)
oof = pd.read_csv(OOF)

print("Files loaded successfully.")


# --------------------------------------------------
# BASIC INFORMATION
# --------------------------------------------------

print("\n" + "=" * 65)
print("1. DATA INFORMATION")
print("=" * 65)

print("Train shape:", train.shape)
print("OOF shape:", oof.shape)

print("\nTrain target data type:")
print(train["target"].dtype)

print("\nOOF actual data type:")
print(oof["actual"].dtype)

print("\nOOF row_index data type:")
print(oof["row_index"].dtype)


# --------------------------------------------------
# CHECK ROW INDEX
# --------------------------------------------------

print("\n" + "=" * 65)
print("2. ROW INDEX INFORMATION")
print("=" * 65)

print("Minimum row index:", oof["row_index"].min())
print("Maximum row index:", oof["row_index"].max())

print("Number of training rows:", len(train))
print("Number of OOF rows:", len(oof))

print(
    "Number of unique OOF row indices:",
    oof["row_index"].nunique()
)

print(
    "Number of duplicate OOF row indices:",
    oof["row_index"].duplicated().sum()
)

print(
    "Are all row indices within Train.csv bounds?",
    oof["row_index"].between(0, len(train) - 1).all()
)


# --------------------------------------------------
# DISPLAY FIRST VALUES
# --------------------------------------------------

print("\n" + "=" * 65)
print("3. FIRST 10 VALUES")
print("=" * 65)

print("\nTrain target:")
print(train["target"].head(10).to_list())

print("\nOOF actual:")
print(oof["actual"].head(10).to_list())

print("\nOOF row_index:")
print(oof["row_index"].head(10).to_list())


# --------------------------------------------------
# CHECK LABEL ALIGNMENT
# --------------------------------------------------

print("\n" + "=" * 65)
print("4. LABEL ALIGNMENT CHECK")
print("=" * 65)

# Convert row indices to integers before selecting rows.
row_indices = oof["row_index"].astype(int)

# Get the corresponding training labels.
check = (
    train.iloc[row_indices.to_numpy()]["target"]
    .reset_index(drop=True)
)

# Get the labels recorded in the OOF file.
actual = oof["actual"].reset_index(drop=True)

# Compare labels as strings, ignoring surrounding whitespace.
check_clean = check.astype(str).str.strip()
actual_clean = actual.astype(str).str.strip()

matches = check_clean == actual_clean

print("Matching rows:", int(matches.sum()))
print("Mismatching rows:", int((~matches).sum()))

print(
    "Match percentage:",
    round(matches.mean() * 100, 4),
    "%"
)


# --------------------------------------------------
# SHOW MISMATCHED ROWS
# --------------------------------------------------

print("\n" + "=" * 65)
print("5. FIRST 30 MISMATCHED ROWS")
print("=" * 65)

if matches.all():

    print("All labels match!")

else:

    bad = oof.loc[~matches].copy()

    bad["train_target"] = check_clean.loc[~matches].to_numpy()

    print(
        bad[
            ["row_index", "train_target", "actual"]
        ].head(30).to_string(index=False)
    )


# --------------------------------------------------
# CHECK CLASS LABEL FORMATS
# --------------------------------------------------

print("\n" + "=" * 65)
print("6. UNIQUE LABELS")
print("=" * 65)

print("\nTrain target labels:")
print(sorted(train["target"].astype(str).unique()))

print("\nOOF actual labels:")
print(sorted(oof["actual"].astype(str).unique()))


# --------------------------------------------------
# FINISH
# --------------------------------------------------

print("\n" + "=" * 65)
print("DIAGNOSTIC COMPLETE")
print("=" * 65)

print("No files were modified.")

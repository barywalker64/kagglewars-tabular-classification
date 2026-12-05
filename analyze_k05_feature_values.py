
import pandas as pd
import numpy as np

TRAIN = r"D:\KaggleWars\Train.csv"
OOF = r"D:\KaggleWars\validation_v2\all_oof_predictions.csv"

print("Loading files...")

train = pd.read_csv(TRAIN)
oof = pd.read_csv(OOF)

row_indices = oof["row_index"].astype(int)
data = train.iloc[row_indices.to_numpy()].reset_index(drop=True)

data["block"] = oof["block"].to_numpy()
data["actual"] = oof["actual"].astype(int).to_numpy()
data["predicted"] = oof["predicted"].astype(int).to_numpy()

# Verify label alignment.
train_labels = (
    data["target"].astype(str)
    .str.extract(r"K(\d+)$")[0]
    .astype(int)
)

if not (train_labels == data["actual"]).all():
    raise ValueError("Label alignment failed!")

feature_cols = [
    col for col in train.columns
    if col not in ["id", "target"]
]

# ============================================================
# FUNCTION: COMPARE TWO GROUPS
# ============================================================

def compare_groups(group_a, group_b, name_a, name_b):

    results = []

    for feature in feature_cols:

        a = pd.to_numeric(
            group_a[feature], errors="coerce"
        ).dropna()

        b = pd.to_numeric(
            group_b[feature], errors="coerce"
        ).dropna()

        if len(a) < 2 or len(b) < 2:
            continue

        mean_a = a.mean()
        mean_b = b.mean()

        std_a = a.std()
        std_b = b.std()

        pooled_std = np.sqrt(
            (std_a ** 2 + std_b ** 2) / 2
        )

        if pooled_std == 0 or not np.isfinite(pooled_std):
            effect = 0
        else:
            effect = (mean_a - mean_b) / pooled_std

        results.append({
            "feature": feature,
            f"{name_a}_mean": mean_a,
            f"{name_b}_mean": mean_b,
            f"{name_a}_median": a.median(),
            f"{name_b}_median": b.median(),
            f"{name_a}_missing_pct":
                group_a[feature].isna().mean() * 100,
            f"{name_b}_missing_pct":
                group_b[feature].isna().mean() * 100,
            "standardized_difference": effect
        })

    result = pd.DataFrame(results)

    result["absolute_difference"] = (
        result["standardized_difference"].abs()
    )

    result = result.sort_values(
        "absolute_difference",
        ascending=False
    )

    print(f"\nComparing {name_a} vs {name_b}")
    print("Rows:", len(group_a), "vs", len(group_b))

    print(
        result.drop(columns=["absolute_difference"])
        .head(25)
        .round(3)
        .to_string(index=False)
    )

    return result


# ============================================================
# BLOCK 6
# ============================================================

print("\n" + "=" * 70)
print("BLOCK 6 FEATURE COMPARISONS")
print("=" * 70)

b6 = data[data["block"] == 6]

b6_k05_to_k01 = b6[
    (b6["actual"] == 5) &
    (b6["predicted"] == 1)
]

b6_k05_correct = b6[
    (b6["actual"] == 5) &
    (b6["predicted"] == 5)
]

b6_actual_k01 = b6[
    b6["actual"] == 1
]

# A: What separates failed K05 from correctly predicted K05?
result_a = compare_groups(
    b6_k05_to_k01,
    b6_k05_correct,
    "K05_mispredicted",
    "K05_correct"
)

# B: How similar are failed K05 and actual K01?
result_b = compare_groups(
    b6_k05_to_k01,
    b6_actual_k01,
    "K05_predicted_K01",
    "actual_K01"
)

# ============================================================
# BLOCK 17
# ============================================================

print("\n" + "=" * 70)
print("BLOCK 17 FEATURE COMPARISONS")
print("=" * 70)

b17 = data[data["block"] == 17]

b17_k05_to_k01 = b17[
    (b17["actual"] == 5) &
    (b17["predicted"] == 1)
]

b17_k05_correct = b17[
    (b17["actual"] == 5) &
    (b17["predicted"] == 5)
]

b17_actual_k01 = b17[
    b17["actual"] == 1
]

# C: Failed K05 vs correctly predicted K05.
result_c = compare_groups(
    b17_k05_to_k01,
    b17_k05_correct,
    "K05_mispredicted",
    "K05_correct"
)

# D: Failed K05 vs actual K01.
result_d = compare_groups(
    b17_k05_to_k01,
    b17_actual_k01,
    "K05_predicted_K01",
    "actual_K01"
)

# ============================================================
# SAVE RESULTS
# ============================================================

output = r"D:\KaggleWars\validation_v2\k05_feature_comparisons.xlsx"

with pd.ExcelWriter(output) as writer:
    result_a.to_excel(
        writer, sheet_name="B6_Failed_vs_Correct", index=False
    )
    result_b.to_excel(
        writer, sheet_name="B6_Failed_vs_K01", index=False
    )
    result_c.to_excel(
        writer, sheet_name="B17_Failed_vs_Correct", index=False
    )
    result_d.to_excel(
        writer, sheet_name="B17_Failed_vs_K01", index=False
    )

print("\n" + "=" * 70)
print("ANALYSIS COMPLETE")
print("=" * 70)
print("Saved comparisons to:")
print(output)
print("No training data or model files were modified.")

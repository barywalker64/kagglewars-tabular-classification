
import pandas as pd
import numpy as np

train = pd.read_csv("Train.csv")
oof = pd.read_csv("validation_v2/all_oof_predictions.csv")

rows = train.iloc[oof["row_index"].to_numpy()].copy()
rows = rows.reset_index(drop=True)

label_map = {f"K{i:02d}": i for i in range(11)}

actual = rows["target"].map(label_map).to_numpy()
predicted = oof["predicted"].to_numpy()

if not np.array_equal(actual, oof["actual"].to_numpy()):
    raise ValueError("OOF labels do not align with training data!")

rows["actual"] = actual
rows["predicted"] = predicted
rows["block"] = oof["block"].to_numpy()

k05 = rows[rows["actual"] == 5].copy()

print("TOTAL K05 ROWS:", len(k05))
print()

# Every block, including every possible prediction outcome.
table = pd.crosstab(
    k05["block"],
    k05["predicted"]
).reindex(columns=range(11), fill_value=0)

table.columns = [f"Pred_K{i:02d}" for i in range(11)]

table["Total_K05"] = table.sum(axis=1)
table["Correct_K05"] = table["Pred_K05"]
table["K05_recall"] = (
    table["Correct_K05"] / table["Total_K05"]
)

table["Predicted_K01"] = table["Pred_K01"]
table["K05_to_K01_rate"] = (
    table["Predicted_K01"] / table["Total_K05"]
)

print("K05 PREDICTION OUTCOMES BY BLOCK")
print("=" * 100)
print(table.to_string())

print()
print("OVERALL K05 PREDICTION DISTRIBUTION")
print("=" * 60)

distribution = (
    k05["predicted"]
    .value_counts()
    .sort_index()
    .reindex(range(11), fill_value=0)
)

for class_id, count in distribution.items():
    print(
        f"K{class_id:02d}: {count:6d} "
        f"({count / len(k05):7.2%})"
    )

output = "validation_v2/k05_block_outcomes.csv"
table.to_csv(output)

print()
print("Saved:", output)
print("Analysis complete.")

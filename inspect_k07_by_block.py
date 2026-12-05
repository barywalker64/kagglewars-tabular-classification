
import pandas as pd
import numpy as np

train = pd.read_csv("Train.csv")
oof = pd.read_csv("validation_v2/all_oof_probabilities.csv")

probs = oof[[f"p_K{i:02d}" for i in range(11)]].to_numpy()

saved = oof["predicted"].astype(int).to_numpy()
actual = oof["actual"].astype(int).to_numpy()
argmax = probs.argmax(axis=1)

df = pd.DataFrame({
    "block": oof["block"],
    "Z": train["Z"],
    "actual": actual,
    "saved": saved,
    "argmax": argmax,
    "p_K03": probs[:, 3],
    "p_K07": probs[:, 7],
})

# Only rows where the proposed correction applies
d = df[(df["saved"] == 7) & (df["argmax"] == 3)].copy()

d["saved_correct"] = d["saved"] == d["actual"]
d["new_correct"] = d["argmax"] == d["actual"]
d["margin"] = d["p_K03"] - d["p_K07"]

print("TOTAL AFFECTED:", len(d))

print("\n1. RESULTS BY BLOCK")
print(
    d.groupby("block").agg(
        rows=("actual", "size"),
        actual_K03=("actual", lambda x: (x == 3).sum()),
        actual_K07=("actual", lambda x: (x == 7).sum()),
        saved_correct=("saved_correct", "sum"),
        new_correct=("new_correct", "sum"),
        mean_margin=("margin", "mean"),
    ).round(4).to_string()
)

print("\n2. RESULTS BY Z")
print(
    d.groupby("Z").agg(
        rows=("actual", "size"),
        actual_K03=("actual", lambda x: (x == 3).sum()),
        actual_K07=("actual", lambda x: (x == 7).sum()),
        saved_correct=("saved_correct", "sum"),
        new_correct=("new_correct", "sum"),
        mean_margin=("margin", "mean"),
    ).round(4).to_string()
)

print("\n3. ACTUAL CLASS DISTRIBUTION BY BLOCK")
print(pd.crosstab(d["block"], d["actual"]).to_string())

print("\n4. PROBABILITY MARGIN DISTRIBUTION")
print(d["margin"].describe().round(5).to_string())

print("\n5. RESULTS BY MARGIN RANGE")
d["margin_group"] = pd.cut(
    d["margin"],
    bins=[-np.inf, 0.01, 0.03, 0.06, 0.10, np.inf],
    labels=["<=0.01", "0.01-0.03", "0.03-0.06", "0.06-0.10", ">0.10"]
)

print(
    d.groupby("margin_group", observed=False).agg(
        rows=("actual", "size"),
        saved_correct=("saved_correct", "sum"),
        new_correct=("new_correct", "sum"),
    ).to_string()
)

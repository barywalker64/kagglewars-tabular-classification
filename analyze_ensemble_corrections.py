
import pandas as pd
import numpy as np

from sklearn.metrics import f1_score

train = pd.read_csv("Train.csv")
oof = pd.read_csv("validation_v2/all_oof_probabilities.csv")

prob_cols = [f"p_K{i:02d}" for i in range(11)]

y = oof["actual"].astype(int).to_numpy()
saved = oof["predicted"].astype(int).to_numpy()
probs = oof[prob_cols].to_numpy()

argmax = probs.argmax(axis=1)

changed = saved != argmax

df = pd.DataFrame({
    "Z": train["Z"],
    "block": oof["block"],
    "actual": y,
    "saved": saved,
    "argmax": argmax,
    "saved_correct": saved == y,
    "argmax_correct": argmax == y,
    "saved_probability": probs[np.arange(len(y)), saved],
    "argmax_probability": probs[np.arange(len(y)), argmax],
})

d = df[changed].copy()

print("Total differing rows:", len(d))
print("\nSaved prediction vs argmax:")
print(pd.crosstab(
    d["saved"].map(lambda x: f"K{x:02d}"),
    d["argmax"].map(lambda x: f"K{x:02d}")
).to_string())

print("\nWhich method was correct?")
print(pd.crosstab(
    d["saved_correct"],
    d["argmax_correct"]
).to_string())

print("\nDifferences by Z:")
print(pd.crosstab(
    d["Z"],
    d["saved_correct"],
    normalize="index"
).round(4).to_string())

print("\nDifferences by block:")
print(
    d.groupby("block")
    .agg(
        changed=("actual", "size"),
        saved_accuracy=("saved_correct", "mean"),
        argmax_accuracy=("argmax_correct", "mean"),
    )
    .round(4)
    .to_string()
)

print("\nMost common actual -> saved -> argmax transitions:")
print(
    d.groupby(["actual", "saved", "argmax"])
    .size()
    .sort_values(ascending=False)
    .head(30)
    .to_string()
)

print("\nProbability margin statistics:")
margin = (
    d["argmax_probability"] - d["saved_probability"]
)
print(margin.describe().to_string())

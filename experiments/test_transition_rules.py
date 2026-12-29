
import pandas as pd
import numpy as np
from sklearn.metrics import f1_score, accuracy_score

oof = pd.read_csv("validation_v2/all_oof_probabilities.csv")

y = oof["actual"].astype(int).to_numpy()
saved = oof["predicted"].astype(int).to_numpy()
probs = oof[[f"p_K{i:02d}" for i in range(11)]].to_numpy()
argmax = probs.argmax(axis=1)
blocks = oof["block"].to_numpy()

baseline_f1 = f1_score(y, saved, average="macro")
baseline_acc = accuracy_score(y, saved)

changed = saved != argmax

print("BASELINE")
print("Macro F1:", round(baseline_f1, 6))
print("Accuracy:", round(baseline_acc, 6))
print("")

results = []

# Test each individual saved -> argmax transition
for old_class in range(11):
    for new_class in range(11):
        mask = (saved == old_class) & (argmax == new_class)
        count = mask.sum()

        if count < 15:
            continue

        candidate = saved.copy()
        candidate[mask] = new_class

        new_f1 = f1_score(y, candidate, average="macro")
        new_acc = accuracy_score(y, candidate)

        block_deltas = []

        for block in np.unique(blocks):
            bm = blocks == block

            before = np.mean(saved[bm] == y[bm])
            after = np.mean(candidate[bm] == y[bm])

            block_deltas.append(after - before)

        results.append({
            "transition": f"K{old_class:02d}->K{new_class:02d}",
            "count": count,
            "correct_before": np.sum(mask & (saved == y)),
            "correct_after": np.sum(mask & (argmax == y)),
            "delta_F1": new_f1 - baseline_f1,
            "delta_accuracy": new_acc - baseline_acc,
            "blocks_helped": sum(x > 0 for x in block_deltas),
            "blocks_hurt": sum(x < 0 for x in block_deltas),
        })

result = pd.DataFrame(results)

print("INDIVIDUAL TRANSITION RESULTS")
print("(Sorted by Macro F1 improvement)")
print(
    result.sort_values("delta_F1", ascending=False)
    .round(6)
    .to_string(index=False)
)

print("\nTOP TRANSITIONS BY ACCURACY IMPROVEMENT")
print(
    result.sort_values("delta_accuracy", ascending=False)
    .head(15)
    .round(6)
    .to_string(index=False)
)

# Kaggle Wars: CatBoost and K05–K01 experiment

This package preserves the existing Kaggle Wars v2 submission. It performs
block-aware validation and writes new experiment results into separate folders.
It does **not** upload to Kaggle or replace any original files.

## What is already verified

- Original OOF predictions: **94,386 rows**, each with a unique row index.
- Original pooled Macro F1: **0.581527**.
- Original accuracy: **0.767444**.
- Block numbers match original row positions divided by 5,000.
- Baseline K05 → K01 mistakes: **2,007**, concentrated in Blocks 6 and 17.
- Block 17 has a feature-distribution shift; the previously attempted local
  K05 correction did not generalize across other blocks.

These are results from the saved OOF predictions. The uploaded `Train.csv`,
`test (1).csv`, and `sample_submission (4).csv` have since passed alignment
checks. **No CatBoost model has yet been trained**: the analysis environment
does not have the CatBoost package available.
Thus any CatBoost F1 score would still be unverified.

## Findings from the uploaded files

- Training: 94,386 rows with 76 numeric features and one categorical `Z`;
  test: 28,397 rows with identical feature columns and unique IDs.
- Test row IDs exactly match the order in the submission template. Test IDs
  do not occur in training data. The template's `target=3` values are example
  placeholders, **not true labels or model predictions**.
- Original training targets match the baseline OOF's row order exactly.
- Training has 965,292 missing numeric entries; there are no numeric
  positive or negative infinity entries in train or test.
- The share of `Z=P02` changes from 45.24% in training to 29.08% in test;
  `Z=P00` grows from 27.99% to 44.06%. This is a meaningful category shift.
- Baseline K05 F1 is about 0.408. Of its 3,424 actual K05 rows, 2,007 were
  predicted K01; Blocks 6 and 17 account for 1,721 of those mistakes.
- Fold 4 contains **no actual K05**. Only the pooled predictions across all
  folds yield a fair 11-class Macro F1 comparison; individual-fold Macro F1
  alone is misleading for K05.

The full baseline OOF file is included in this updated bundle as
`all_oof_predictions.csv`, so you do not need to reconstruct its original path.

## Required input files

Put these in your existing `D:\KaggleWars` folder:

1. `Train.csv` — the original training dataset, with original row order.
2. `all_oof_predictions.csv` — original ensemble's OOF labels (in this package).
3. `kagglewars_experiment.py` — from this package.

Optional for producing **test probabilities**, not a submission:

- `test (1).csv`
- `sample_submission (4).csv`

Do not sort, shuffle, or change the row order of `Train.csv`.

## Set up in PowerShell (Windows)

```powershell
cd D:\KaggleWars
py -3.13 -m pip install pandas numpy scikit-learn catboost
```

Use a 64-bit Python 3.13 interpreter for this workflow if you have it. CatBoost
publishes Windows wheels for Python 3.13. Python 3.15 may require a source build
or may fail to install until compatible wheels are released. Check the command
with `py -3.13 --version` first.

## Step 1 — Audit the existing baseline

```powershell
py -3.13 kagglewars_experiment.py audit --oof all_oof_predictions.csv
```

This writes baseline class, block, and confusion reports to
`kaggle_experiments\`.

## Step 2 — Verify CatBoost can run

```powershell
py -3.13 kagglewars_experiment.py train --train Train.csv --baseline all_oof_predictions.csv --smoke --out-dir catboost_smoke
```

The smoke test trains only Fold 1 with 250 maximum iterations. It cannot be
used for full OOF scoring or submission.

## Step 3 — Train a full CatBoost 5-fold baseline

```powershell
py -3.13 kagglewars_experiment.py train --train Train.csv --baseline all_oof_predictions.csv --out-dir catboost_raw
```

The five held-out groups exactly match the existing experiment:

| Fold | Held-out blocks |
|---|---|
| 1 | 2, 7, 12, 17 |
| 2 | 1, 6, 11, 16 |
| 3 | 0, 5, 10, 15 |
| 4 | 4, 9, 14, 18 |
| 5 | 3, 8, 13 |

The output `catboost_raw\catboost_oof.csv` is comparable to the original
ensemble's pooled OOF result. Read `catboost_summary.json`, `catboost_folds.csv`,
and `catboost_classes.csv` before adding any new model to your ensemble.

The script uses a **fixed number of trees** for all outer folds. It does not
early-stop on their held-out labels, which would make the benchmark optimistic.
Repeatedly selecting a new tree count based on these five folds can still
overfit the validation data. Keep initial model settings fixed and use a new
validation design before finalizing large hyperparameter changes.

## Step 4 — Evaluate class-specific K05 corrections

```powershell
py -3.13 kagglewars_experiment.py evaluate --baseline all_oof_predictions.csv --cat-oof catboost_raw/catboost_oof.csv --out-dir catboost_raw_eval
```

This tests a narrow change: changing an original K01 prediction to K05 when
CatBoost strongly favors K05. The threshold is chosen using **other** folds
and evaluated on each held-out fold. Inspect `catboost_gate_by_fold.csv` and
`experiment_comparison.csv`. It can still overfit indirectly because the
different OOF base models have overlapping training data: this is exploratory
cross-fold screening, **not a fully nested validation**.

Do not deploy a correction merely because the pooled OOF score increases.
It must behave sensibly across blocks, especially Blocks 6, 8 and 17.

## Step 5 — Optional engineered model and K01/K05 binary specialist

If the raw CatBoost results are promising:

```powershell
py -3.13 kagglewars_experiment.py train --train Train.csv --baseline all_oof_predictions.csv --engineered --weights sqrt --pair --out-dir catboost_specialists
```

This runs another five-fold multiclass CatBoost model with missingness-count
features and square-root-balanced class weights. It also fits a separate K01
versus K05 CatBoost specialist on the training blocks of each fold.

```powershell
py -3.13 kagglewars_experiment.py evaluate --baseline all_oof_predictions.csv --cat-oof catboost_specialists/catboost_oof.csv --pair-oof catboost_specialists/pair_oof.csv --out-dir catboost_specialists_eval
```

The binary specialist's K05 probability is *conditional on K01/K05*.
It should not be treated as a calibrated probability against all 11 classes.

## Optional: prepare test probabilities

Add these arguments to a full `train` run:

```powershell
--test "test (1).csv" --sample "sample_submission (4).csv"
```

The script then writes `catboost_test_probabilities.csv`, and if `--pair` is
set, `pair_test_probabilities.csv`. Neither is a Kaggle submission. Keeping
these separate prevents an unvalidated experiment from replacing your
**0.57642** benchmark.

## The acceptance rule

1. Confirm the new model's class encoding, row alignment, probability sums,
   and held-out-block separation.
2. Compare pooled **11-class Macro F1**, not accuracy or the mean of fold F1.
3. Review K04, K05, K08, K02, K06, and K10 separately.
4. Treat tuning results as hypotheses until tested using an independent block
   split, fully nested CV, or another genuinely untouched evaluation set.
5. Preserve the baseline submission and its score throughout.

The required data files have now been provided. Run this bundle in an
environment where CatBoost can be installed, and share the resulting
`catboost_summary.json`, `catboost_folds.csv`, and `catboost_oof.csv` for the
next decision. The three original dataset CSVs are not duplicated in this
bundle; place them beside the extracted scripts.

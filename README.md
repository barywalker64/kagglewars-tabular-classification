# KaggleWars — Tabular Classification

**Final result: 2nd place · Macro F1: 0.58039**

A machine-learning solution for KaggleWars, an 11-class tabular classification competition. The project focuses on handling missing values and class imbalance, building and validating ensemble models, and analysing class-specific errors to improve the final predictions.

## Competition Result

The final submission achieved a score of **0.58039**, placing **2nd** on the competition leaderboard. It improved on the previous personal best of 0.57642.

![KaggleWars leaderboard showing the second-place result](assets/leaderboard-second-place.webp)

## Understanding the Data

The target contains 11 classes, from `K00` to `K10`. Their frequencies are uneven: `K03` is the largest class, while classes such as `K06`, `K02`, and `K10` are much smaller.

This imbalance makes macro F1 an important evaluation metric because performance across classes matters, not just performance on the most common class.

![Distribution of target classes](assets/target-class-distribution.webp)

## Approach

The work covered the following stages:

1. **Exploratory analysis** — inspected feature distributions, missingness, categorical values, and target-class frequencies.
2. **Baseline modelling** — established initial gradient-boosting and ensemble approaches.
3. **Validation** — used cross-validation and out-of-fold predictions to compare experiments and inspect generalisation.
4. **Error analysis** — examined confusion patterns and class-specific mistakes, including behaviour across feature blocks and the categorical feature `Z`.
5. **Prediction refinement** — tested probability/prevalence correction and class-specific adjustments, retaining the configuration that performed best in validation and on the leaderboard.

The strongest final submission used the original ensemble approach with a prevalence-correction exponent of **0.30**.

Alternative experiments, including CatBoost/LightGBM comparisons and several class-specific rules, were evaluated rather than assumed to be improvements.

## Repository Contents

The repository contains the main training script, baseline and experiment scripts, validation utilities, and analysis scripts. The filenames are kept descriptive so individual experiments can be inspected independently.

| File | Purpose |
|---|---|
| `train_kagglewars_v2.py` | Main final ensemble approach |
| `train_lightgbm.py` | LightGBM baseline/experiment |
| `kagglewars_experiment.py` | Additional modelling experiments |
| `validate_*.py` | Validation and probability-correction checks |
| `analyze_*.py`, `inspect_*.py`, `diagnose_*.py` | Error analysis, feature inspection, and diagnostics |
| `sweep_prevalence.py` | Prevalence-correction parameter sweep |
| `README_KaggleWars_Experiments.md` | Notes on experiments and findings |

## Tech Stack

- Python
- NumPy
- pandas
- scikit-learn
- LightGBM
- CatBoost

## Running Locally

1. Clone this repository.
2. Install the dependencies:

   ```bash
   pip install -r requirements.txt
   ```

3. Download the competition data from the KaggleWars competition and place the required CSV files in the location expected by the script you want to run.
4. Open the relevant script and check its data-file paths and configuration before running it.

**Note:** Competition datasets and submission files are intentionally not included in this repository.

## What I Learned

- How class imbalance affects multiclass classification and macro F1.
- Why cross-validation and out-of-fold predictions are useful when comparing models.
- How to use confusion patterns and class-wise error analysis to guide experiments.
- How probability calibration and prevalence correction can affect final predictions.
- The importance of testing changes carefully: a more complicated model or rule is not automatically a better one.

---

*Built as a hands-on machine-learning competition project. The scripts and experiment notes document the iterative process behind the final result.*
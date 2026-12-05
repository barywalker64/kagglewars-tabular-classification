# KaggleWars — Tabular Classification Challenge

**Final Result: 2nd Place**

An ensemble-based machine learning solution developed for the KaggleWars multiclass classification competition.

## Overview

The objective was to build a model capable of predicting 11 target classes using structured tabular data containing numerical features and a categorical feature.

The competition was evaluated using the **Macro F1 Score**.

## Approach

The project focused on:

- Exploratory data analysis and understanding missing-value patterns
- Investigating class imbalance and distribution shifts
- Developing an ensemble-based classification pipeline
- Cross-validation using grouped data blocks
- Analysing class-wise performance and prediction errors
- Experimenting with probability calibration and prevalence correction
- Comparing experimental approaches against the original ensemble

## Experiments

Several approaches were explored, including:

- Original ensemble model
- Prevalence correction experiments
- CatBoost
- LightGBM
- Class-specific prediction adjustments

Experiments were evaluated before deciding whether they improved the original model.

## Final Result

**Achieved 2nd place on the KaggleWars competition leaderboard.**

## Technologies

- Python
- NumPy
- Pandas
- LightGBM
- CatBoost
- Scikit-learn

## Repository Structure

The repository contains the model implementation, validation scripts, experimental approaches, and supporting analysis.

Competition datasets and private submission files are intentionally excluded.

## What I Learned

This competition gave me practical experience with imbalanced multiclass classification, ensemble learning, cross-validation, feature and prediction analysis, model experimentation, and leaderboard-driven evaluation.

Most importantly, it taught me that a more complicated model does not necessarily produce a better result.

---

*Built as part of the KaggleWars machine learning competition.*

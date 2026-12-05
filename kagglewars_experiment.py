"""Block-aware Kaggle Wars CatBoost experiments.

Commands:
    python kagglewars_experiment.py audit --oof all_oof_predictions.csv
    python kagglewars_experiment.py train --train Train.csv --baseline all_oof_predictions.csv
    python kagglewars_experiment.py evaluate --baseline all_oof_predictions.csv

All new outputs go into --out-dir (default: kaggle_experiments). Existing
submissions and original training data are never modified.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)


LABELS = np.arange(11)
FEATURES = [f"X{i:03d}" for i in range(76)]
PROB_COLS = [f"p_K{i:02d}" for i in range(11)]
BLOCK_SIZE = 5000
FOLD_BLOCKS = {
    1: [2, 7, 12, 17],
    2: [1, 6, 11, 16],
    3: [0, 5, 10, 15],
    4: [4, 9, 14, 18],
    5: [3, 8, 13],
}


def integer_labels(series: pd.Series) -> np.ndarray:
    """Accept integer 0..10 or string labels K00..K10, without mixing them."""
    value = series.astype(str).str.removeprefix("K")
    result = value.astype(int).to_numpy()
    if not np.isin(result, LABELS).all():
        raise ValueError("Target labels must be integers 0..10 or K00..K10")
    return result


def macro(y: np.ndarray, pred: np.ndarray) -> float:
    return float(f1_score(y, pred, labels=LABELS, average="macro", zero_division=0))


def fold_numbers(blocks: np.ndarray) -> np.ndarray:
    result = np.zeros(len(blocks), dtype=int)
    for fold, held in FOLD_BLOCKS.items():
        idx = np.isin(blocks, held)
        if (result[idx] != 0).any():
            raise ValueError("Fold definitions overlap")
        result[idx] = fold
    if (result == 0).any():
        raise ValueError("Some training blocks have no validation fold")
    return result


def read_baseline(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    required = {"row_index", "block", "actual", "predicted"}
    if not required.issubset(df.columns):
        raise ValueError(f"Baseline missing columns: {sorted(required - set(df.columns))}")
    df = df[["row_index", "block", "actual", "predicted"]].copy()
    df["row_index"] = df.row_index.astype(int)
    df["block"] = df.block.astype(int)
    df["actual"] = integer_labels(df.actual)
    df["predicted"] = integer_labels(df.predicted)
    df = df.sort_values("row_index").reset_index(drop=True)
    if not np.array_equal(df.row_index.to_numpy(), np.arange(len(df))):
        raise ValueError("OOF must have every original row index exactly once")
    if not np.array_equal(df.block.to_numpy(), df.row_index.to_numpy() // BLOCK_SIZE):
        raise ValueError("Stored block numbers disagree with 5,000-row block rule")
    fold_numbers(df.block.to_numpy())
    return df


def assert_aligned(baseline: pd.DataFrame, frame: pd.DataFrame) -> None:
    if len(baseline) != len(frame):
        raise ValueError(f"Expected {len(baseline)} rows, found {len(frame)}")
    if not np.array_equal(baseline.row_index, frame.row_index):
        raise ValueError("Row indices do not match original baseline")
    if not np.array_equal(baseline.actual, integer_labels(frame.actual)):
        raise ValueError("Actual labels do not match original baseline")
    if "block" in frame and not np.array_equal(baseline.block, frame.block):
        raise ValueError("Block identifiers do not match original baseline")


def write_diagnostics(data: pd.DataFrame, out: Path, prefix: str) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    y = data.actual.to_numpy()
    p = data.predicted.to_numpy()
    precision, recall, f1, support = precision_recall_fscore_support(
        y, p, labels=LABELS, zero_division=0
    )
    class_report = pd.DataFrame({
        "class": [f"K{i:02d}" for i in LABELS],
        "support": support,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    })
    class_report.to_csv(out / f"{prefix}_classes.csv", index=False)

    confusion = confusion_matrix(y, p, labels=LABELS)
    pd.DataFrame(
        confusion,
        index=[f"actual_K{i:02d}" for i in LABELS],
        columns=[f"pred_K{i:02d}" for i in LABELS],
    ).to_csv(out / f"{prefix}_confusion.csv")

    blocks = []
    for b, g in data.groupby("block", sort=True):
        yy = g.actual.to_numpy()
        pp = g.predicted.to_numpy()
        k05 = yy == 5
        blocks.append({
            "block": int(b),
            "rows": len(g),
            "macro_f1_present_classes": f1_score(yy, pp, average="macro", zero_division=0),
            "macro_f1_all_11": macro(yy, pp),
            "accuracy": float(np.mean(yy == pp)),
            "actual_k05": int(k05.sum()),
            "k05_correct": int((k05 & (pp == 5)).sum()),
            "k05_to_k01": int((k05 & (pp == 1)).sum()),
        })
    pd.DataFrame(blocks).to_csv(out / f"{prefix}_blocks.csv", index=False)
    return {"rows": len(data), "macro_f1": macro(y, p), "accuracy": float(np.mean(y == p))}


def read_training(path: Path, baseline: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    df = pd.read_csv(path, dtype={"id": str})
    missing = set(FEATURES + ["Z", "target", "id"]) - set(df.columns)
    if missing:
        raise ValueError(f"Training data missing columns: {sorted(missing)}")
    if len(df) != len(baseline):
        raise ValueError("Training row count is different from baseline OOF")
    if not df.id.is_unique:
        raise ValueError("Training IDs must be unique")
    y = integer_labels(df.target)
    if not np.array_equal(y, baseline.actual.to_numpy()):
        raise ValueError("Training targets disagree with OOF row order")
    return df, y


def make_features(df: pd.DataFrame, engineered: bool) -> pd.DataFrame:
    X = df[FEATURES + ["Z"]].copy()
    for col in FEATURES:
        X[col] = pd.to_numeric(X[col], errors="raise").astype("float32")
    X["Z"] = X.Z.fillna("MISSING").astype(str)
    if engineered:
        X["n_missing_all"] = X[FEATURES].isna().sum(axis=1)
        X["n_missing_60"] = X[FEATURES[:60]].isna().sum(axis=1)
        X["n_missing_last16"] = X[FEATURES[60:]].isna().sum(axis=1)
        X["n_missing_six"] = X[["X011", "X032", "X008", "X051", "X000", "X020"]].isna().sum(axis=1)
    return X


def probabilities_in_class_order(model, raw: np.ndarray) -> np.ndarray:
    result = np.zeros((len(raw), 11), dtype=float)
    for idx, cls in enumerate(model.classes_):
        result[:, int(cls)] = raw[:, idx]
    if not np.isfinite(result).all() or not np.allclose(result.sum(axis=1), 1, atol=1e-4):
        raise ValueError("CatBoost probabilities are invalid")
    return result


def read_probabilities(path: Path, baseline: pd.DataFrame) -> np.ndarray:
    df = pd.read_csv(path).sort_values("row_index").reset_index(drop=True)
    assert_aligned(baseline, df)
    if not set(PROB_COLS).issubset(df.columns):
        raise ValueError("Probability CSV must include p_K00 through p_K10")
    p = df[PROB_COLS].to_numpy(dtype=float)
    if not np.isfinite(p).all() or (p < -1e-8).any() or not np.allclose(p.sum(axis=1), 1, atol=1e-3):
        raise ValueError("Probabilities must be finite, nonnegative and sum to one")
    return p


def train_catboost(args) -> None:
    try:
        from catboost import CatBoostClassifier
    except ImportError as exc:
        raise SystemExit("Install CatBoost first: py -m pip install catboost") from exc

    baseline = read_baseline(args.baseline)
    train, y = read_training(args.train, baseline)
    X = make_features(train, args.engineered)
    folds = fold_numbers(baseline.block.to_numpy())
    oof = np.full((len(y), 11), np.nan)
    pair_oof = np.full(len(y), np.nan) if args.pair else None
    test, Xt = None, None
    test_preds = np.zeros((0, 11))
    pair_test_preds = None

    if args.test is not None:
        if args.sample is None:
            raise ValueError("Provide --sample with --test to verify submission IDs")
        test = pd.read_csv(args.test, dtype={"id": str})
        sample = pd.read_csv(args.sample, dtype={"id": str})
        if (not test.id.equals(sample.id) or not test.id.is_unique or
                list(sample.columns) != ["id", "target"] or
                set(test.id).intersection(train.id)):
            raise ValueError("Test IDs, sample IDs or sample format are invalid")
        Xt = make_features(test, args.engineered)
        test_preds = np.zeros((len(test), 11))
        pair_test_preds = np.zeros(len(test)) if args.pair else None

    fold_rows = []
    run_folds = [1] if args.smoke else sorted(FOLD_BLOCKS)
    for fold in run_folds:
        val = folds == fold
        fit = ~val
        opts = dict(
            iterations=args.iterations,
            depth=args.depth,
            learning_rate=args.learning_rate,
            l2_leaf_reg=args.l2,
            loss_function="MultiClass",
            eval_metric="MultiClass",
            random_seed=args.seed + fold,
            thread_count=args.threads,
            allow_writing_files=False,
            verbose=False,
        )
        if args.weights == "sqrt":
            opts["auto_class_weights"] = "SqrtBalanced"
        model = CatBoostClassifier(**opts)
        print(f"Fold {fold}: fitting on {fit.sum():,} rows, validating on {val.sum():,} rows", flush=True)
        # Never use the held-out blocks for early stopping: doing so would
        # select tree count using the same labels we are trying to validate.
        # Use a fixed number of trees in this first, honest CV benchmark.
        model.fit(X.loc[fit], y[fit], cat_features=["Z"])
        pv = probabilities_in_class_order(model, model.predict_proba(X.loc[val]))
        oof[val] = pv
        if Xt is not None:
            test_preds += probabilities_in_class_order(model, model.predict_proba(Xt)) / len(run_folds)
        orig_f1 = macro(y[val], baseline.predicted.to_numpy()[val])
        new_f1 = macro(y[val], pv.argmax(axis=1))
        print(f"  CatBoost F1={new_f1:.6f} | original same fold={orig_f1:.6f} | trees={model.tree_count_}", flush=True)
        fold_rows.append({"fold": fold, "rows": int(val.sum()), "catboost_f1_all11": new_f1,
                          "baseline_f1_all11": orig_f1, "trees_used": int(model.tree_count_)})

        if args.pair:
            pair_fit = fit & np.isin(y, [1, 5])
            binary = CatBoostClassifier(
                iterations=180 if args.smoke else args.iterations,
                depth=args.depth,
                learning_rate=args.learning_rate,
                l2_leaf_reg=args.l2,
                loss_function="Logloss",
                eval_metric="Logloss",
                random_seed=args.seed + 100 + fold,
                thread_count=args.threads,
                allow_writing_files=False,
                verbose=False,
            )
            binary.fit(
                X.loc[pair_fit], (y[pair_fit] == 5).astype(int),
                cat_features=["Z"],
            )
            pair_oof[val] = binary.predict_proba(X.loc[val])[:, 1]
            if Xt is not None:
                pair_test_preds += binary.predict_proba(Xt)[:, 1] / len(run_folds)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(fold_rows).to_csv(args.out_dir / "catboost_folds.csv", index=False)
    if args.smoke:
        print("Smoke test complete. No full OOF file or submission was generated.")
        return

    if np.isnan(oof).any():
        raise ValueError("Not all OOF rows were predicted")
    result = baseline[["row_index", "block", "actual"]].copy()
    result["fold"] = folds
    for i, col in enumerate(PROB_COLS):
        result[col] = oof[:, i]
    result["predicted"] = oof.argmax(axis=1)
    result.to_csv(args.out_dir / "catboost_oof.csv", index=False)
    summary = write_diagnostics(result, args.out_dir, "catboost")
    summary.update({"baseline_macro_f1": macro(y, baseline.predicted.to_numpy()),
                    "weights": args.weights, "engineered": args.engineered})
    (args.out_dir / "catboost_summary.json").write_text(json.dumps(summary, indent=2))

    if pair_oof is not None:
        pd.DataFrame({"row_index": baseline.row_index, "block": baseline.block,
                      "actual": y, "fold": folds, "p_K05_conditional": pair_oof}).to_csv(
            args.out_dir / "pair_oof.csv", index=False)
    if test is not None:
        result = pd.DataFrame({"id": test.id})
        for i, col in enumerate(PROB_COLS):
            result[col] = test_preds[:, i]
        result.to_csv(args.out_dir / "catboost_test_probabilities.csv", index=False)
        if pair_test_preds is not None:
            pd.DataFrame({"id": test.id, "p_K05_conditional": pair_test_preds}).to_csv(
                args.out_dir / "pair_test_probabilities.csv", index=False)
    print("Wrote out-of-fold predictions and diagnostics. Baseline submission unchanged.")


def candidate_k05_gate(base: np.ndarray, score: np.ndarray, threshold: float) -> np.ndarray:
    candidate = base.copy()
    candidate[(base == 1) & (score >= threshold)] = 5
    return candidate


def tune_gate(y: np.ndarray, base: np.ndarray, score: np.ndarray) -> tuple[float, float]:
    baseline_f1 = macro(y, base)
    best_threshold, best_score = 1.01, baseline_f1  # 1.01 means make no change
    for threshold in [0.55, 0.65, 0.75, 0.85, 0.90, 0.95, 0.98, 0.995]:
        pred = candidate_k05_gate(base, score, threshold)
        value = macro(y, pred)
        if value > best_score + 0.0005:
            best_threshold, best_score = threshold, value
    return best_threshold, best_score


def crossfold_gate(y, base, score, folds) -> tuple[np.ndarray, pd.DataFrame]:
    """Exploratory cross-fold tuning; see README for dependence caveat."""
    predicted = base.copy()
    rows = []
    for fold in sorted(FOLD_BLOCKS):
        fit = folds != fold
        val = ~fit
        t, tuning_score = tune_gate(y[fit], base[fit], score[fit])
        predicted[val] = candidate_k05_gate(base[val], score[val], t)
        rows.append({"fold": fold, "threshold": t, "tuning_f1": tuning_score,
                     "original_heldout_f1": macro(y[val], base[val]),
                     "new_heldout_f1": macro(y[val], predicted[val]),
                     "changed": int((base[val] != predicted[val]).sum())})
    return predicted, pd.DataFrame(rows)


def evaluate(args) -> None:
    baseline = read_baseline(args.baseline)
    y = baseline.actual.to_numpy()
    base = baseline.predicted.to_numpy()
    folds = fold_numbers(baseline.block.to_numpy())
    catprobs = read_probabilities(args.cat_oof, baseline)
    cat = catprobs.argmax(axis=1)
    results = [{"model": "existing_ensemble", "pooled_macro_f1": macro(y, base), "changes": 0},
               {"model": "catboost_plain", "pooled_macro_f1": macro(y, cat),
                "changes": int((base != cat).sum())}]

    # A soft CatBoost K05 score is used for one narrow override of baseline K01.
    cat_gate, cat_folds = crossfold_gate(y, base, catprobs[:, 5], folds)
    results.append({"model": "original_plus_catboost_k05_gate_exploratory",
                    "pooled_macro_f1": macro(y, cat_gate),
                    "changes": int((base != cat_gate).sum())})
    args.out_dir.mkdir(parents=True, exist_ok=True)
    cat_folds.to_csv(args.out_dir / "catboost_gate_by_fold.csv", index=False)

    if args.pair_oof is not None:
        pair = pd.read_csv(args.pair_oof).sort_values("row_index").reset_index(drop=True)
        assert_aligned(baseline, pair)
        if "p_K05_conditional" not in pair.columns:
            raise ValueError("Pair OOF missing p_K05_conditional")
        score = pair.p_K05_conditional.to_numpy(dtype=float)
        if not np.isfinite(score).all() or ((score < 0) | (score > 1)).any():
            raise ValueError("Invalid pair probabilities")
        pair_gate, pair_folds = crossfold_gate(y, base, score, folds)
        results.append({"model": "original_plus_pair_k05_gate_exploratory",
                        "pooled_macro_f1": macro(y, pair_gate),
                        "changes": int((base != pair_gate).sum())})
        pair_folds.to_csv(args.out_dir / "pair_gate_by_fold.csv", index=False)

    pd.DataFrame(results).to_csv(args.out_dir / "experiment_comparison.csv", index=False)
    print(pd.DataFrame(results).to_string(index=False))
    print("Exploratory cross-fold gates are NOT independently validated. Do not submit them automatically.")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["audit", "train", "evaluate"])
    ap.add_argument("--out-dir", type=Path, default=Path("kaggle_experiments"))
    ap.add_argument("--oof", type=Path, help="Original OOF predictions, for audit")
    ap.add_argument("--baseline", type=Path, help="Original OOF predictions, for train/evaluate")
    ap.add_argument("--train", type=Path, help="Original Train.csv, in its original row order")
    ap.add_argument("--test", type=Path, help="Optional test__1_.csv; only produces probability CSV")
    ap.add_argument("--sample", type=Path, help="Required with --test: sample_submission__4_.csv")
    ap.add_argument("--cat-oof", type=Path, help="CatBoost OOF from train")
    ap.add_argument("--pair-oof", type=Path, help="Optional binary specialist OOF")
    ap.add_argument("--pair", action="store_true", help="Train K01/K05 specialist too")
    ap.add_argument("--engineered", action="store_true", help="Include missingness-count features")
    ap.add_argument("--weights", choices=["none", "sqrt"], default="none")
    ap.add_argument("--iterations", type=int, default=1400)
    ap.add_argument("--depth", type=int, default=7)
    ap.add_argument("--learning-rate", type=float, default=0.04)
    ap.add_argument("--l2", type=float, default=6.0)
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--smoke", action="store_true", help="Short training on fold 1 only; no OOF CSV")
    args = ap.parse_args()

    if args.command == "audit":
        if args.oof is None:
            ap.error("audit requires --oof")
        info = write_diagnostics(read_baseline(args.oof), args.out_dir, "baseline")
        print(json.dumps(info, indent=2))
    elif args.command == "train":
        if args.train is None or args.baseline is None:
            ap.error("train requires --train and --baseline")
        if args.iterations < 10 or args.threads < 1:
            ap.error("iterations must be >=10 and threads must be positive")
        train_catboost(args)
    else:
        if args.baseline is None or args.cat_oof is None:
            ap.error("evaluate requires --baseline and --cat-oof")
        evaluate(args)


if __name__ == "__main__":
    main()

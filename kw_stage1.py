"""
kw_stage1.py -- Kaggle Wars Stage 1 (READ-ONLY, standalone).
Does not touch train_kagglewars_v2.py or kw_diagnostics*.py.

Run (full):   python kw_stage1.py --train Train.csv --test test__1_.csv
Run (smoke):  python kw_stage1.py --train Train.csv --test test__1_.csv --fast
Needs: numpy, pandas, scikit-learn.

What it does
  A. Class mix per 5,000-row block                      -> A_class_mix_by_block.csv
  B. Macro F1 per held-out block, many block splits,
     incl. your original (2,7,16), vs plain random CV   -> B_split_scores.csv, B_block_scores.csv
  C. Per-class precision/recall per held-out block       -> C_class_pr_by_block.csv
  D. Same feature, opposite meaning across blocks        -> D_sign_flip_features.csv
  E. Drift-feature drop test: does removing features that
     separate train from test help block-held-out F1?    -> E_drift_drop.csv
"""
import argparse, os, warnings
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import f1_score, precision_recall_fscore_support, roc_auc_score
from sklearn.model_selection import StratifiedKFold

warnings.filterwarnings("ignore")


def hdr(t):
    print("\n" + "=" * 70 + f"\n{t}\n" + "=" * 70)


def fit_predict(Xa, ya, Xb, seed, iters):
    m = HistGradientBoostingClassifier(max_iter=iters, learning_rate=0.1,
                                       class_weight="balanced", random_state=seed)
    m.fit(Xa, ya)
    return m.predict(Xb)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--test", required=True)
    ap.add_argument("--block-size", type=int, default=5000)
    ap.add_argument("--n-splits", type=int, default=8, help="random 3-block hold-out splits")
    ap.add_argument("--hold", type=int, default=3, help="blocks held out per split")
    ap.add_argument("--orig-blocks", default="2,7,16")
    ap.add_argument("--drop-k", default="0,5,10,20", help="top-k drifting features to drop in E")
    ap.add_argument("--iters", type=int, default=150)
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--out", default="kw_stage1_out")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    if a.fast:
        a.iters, a.n_splits, a.drop_k = 40, 3, "0,10"
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(a.seed)

    tr, te = pd.read_csv(a.train), pd.read_csv(a.test)
    target = [c for c in tr.columns if c not in te.columns][0]
    id_col = next((c for c in tr.columns if c.lower() == "id"), tr.columns[0])
    feats = [c for c in tr.columns if c not in (target, id_col)]
    for c in feats:  # encode text columns (e.g. Z) consistently across train+test
        if not pd.api.types.is_numeric_dtype(tr[c]):
            cats = sorted(set(tr[c].astype(str)) | set(te[c].astype(str)))
            tr[c] = pd.Categorical(tr[c].astype(str), categories=cats).codes
            te[c] = pd.Categorical(te[c].astype(str), categories=cats).codes
    classes = sorted(tr[target].astype(str).unique())
    cmap = {c: i for i, c in enumerate(classes)}
    y = tr[target].astype(str).map(cmap).values
    X = tr[feats]
    block = np.arange(len(tr)) // a.block_size
    nb = int(block.max()) + 1

    # ---------------------------------------------------------------- A
    hdr("A. CLASS MIX PER BLOCK")
    A = pd.crosstab(block, pd.Series(y).map(dict(enumerate(classes))),
                    normalize="index").reindex(columns=classes).round(2)
    print(A.to_string())
    A.to_csv(f"{a.out}/A_class_mix_by_block.csv")
    glob = np.bincount(y, minlength=len(classes)) / len(y)
    tvd = 0.5 * np.abs(A.values - glob).sum(1)
    print(f"\nTotal-variation distance of each block's class mix from the global mix "
          f"(0 = same, 1 = totally different):\n{np.round(tvd, 2).tolist()}")
    print(f"mean = {tvd.mean():.2f}")

    # ---------------------------------------------------------------- B, C
    hdr("B/C. BLOCK-HELD-OUT VALIDATION (many splits) vs RANDOM CV")
    orig = tuple(int(b) for b in a.orig_blocks.split(","))
    splits = [("orig", orig)]
    seen = {tuple(sorted(orig))}
    while len(splits) < a.n_splits + 1:
        s = tuple(sorted(rng.choice(nb, a.hold, replace=False).tolist()))
        if s not in seen:
            seen.add(s)
            splits.append((f"rand{len(splits)}", s))

    def run_split(cols, held):
        te_mask = np.isin(block, held)
        pred = fit_predict(X.loc[~te_mask, cols], y[~te_mask], X.loc[te_mask, cols], a.seed, a.iters)
        return te_mask, pred

    rows_split, rows_block, rows_pr = [], [], []
    for name, held in splits:
        m, p = run_split(feats, held)
        yt = y[m]
        f1 = f1_score(yt, p, average="macro", labels=range(len(classes)))
        rows_split.append({"split": name, "held_blocks": str(held), "macro_f1": f1})
        for b in held:
            mb = block[m] == b
            rows_block.append({"split": name, "block": b,
                               "macro_f1_present_classes": f1_score(yt[mb], p[mb], average="macro")})
            pr, rc, f, sup = precision_recall_fscore_support(
                yt[mb], p[mb], labels=range(len(classes)), zero_division=0)
            for k, c in enumerate(classes):
                if sup[k] > 0:
                    rows_pr.append({"split": name, "block": b, "class": c, "support": int(sup[k]),
                                    "precision": round(pr[k], 3), "recall": round(rc[k], 3)})
        print(f"{name:7s} held={held}  macro F1 = {f1:.4f}")
    S = pd.DataFrame(rows_split)
    print(f"\nblock-held-out: mean={S.macro_f1.mean():.4f}  std={S.macro_f1.std():.4f}  "
          f"min={S.macro_f1.min():.4f}  max={S.macro_f1.max():.4f}")
    S.to_csv(f"{a.out}/B_split_scores.csv", index=False)
    pd.DataFrame(rows_block).to_csv(f"{a.out}/B_block_scores.csv", index=False)
    pd.DataFrame(rows_pr).to_csv(f"{a.out}/C_class_pr_by_block.csv", index=False)

    oof = np.zeros(len(y), int)
    for i, (tri, vai) in enumerate(StratifiedKFold(3, shuffle=True, random_state=a.seed).split(X, y)):
        oof[vai] = fit_predict(X.iloc[tri], y[tri], X.iloc[vai], a.seed, a.iters)
    rnd = f1_score(y, oof, average="macro")
    print(f"plain random 3-fold CV macro F1 = {rnd:.4f}  "
          f"(gap vs block-held-out mean = {rnd - S.macro_f1.mean():+.4f}; "
          f"big gap = random CV is leaking batch info)")

    P = pd.DataFrame(rows_pr)
    pv = P.groupby("class")[["precision", "recall"]].agg(["mean", "std"]).round(3)
    print("\nPer-class precision/recall across held-out blocks (std = how unstable):")
    print(pv.to_string())

    # ---------------------------------------------------------------- D
    hdr("D. SAME FEATURE, OPPOSITE MEANING IN DIFFERENT BLOCKS?")
    Xr = X.rank(pct=True)  # rank-transform so scale shifts don't matter
    out = []
    for k, c in enumerate(classes):
        ind = (y == k).astype(float)
        for f in feats:
            cors = []
            for b in range(nb):
                mb = block == b
                n1 = ind[mb].sum()
                if n1 >= 50 and (mb.sum() - n1) >= 50:
                    v = Xr.loc[mb, f]
                    if v.notna().sum() > 100 and v.nunique() > 1:
                        cors.append(np.corrcoef(v.fillna(v.mean()), ind[mb])[0, 1])
            if len(cors) >= 4:
                cors = np.array(cors)
                strong = np.abs(cors) > 0.1
                if strong.sum() >= 3:
                    pos, neg = (cors[strong] > 0).sum(), (cors[strong] < 0).sum()
                    out.append({"class": c, "feature": f, "blocks_used": len(cors),
                                "strong_pos": int(pos), "strong_neg": int(neg),
                                "flip_score": round(min(pos, neg) / max(pos, neg, 1), 2),
                                "mean_corr": round(cors.mean(), 3), "std_corr": round(cors.std(), 3)})
    D = pd.DataFrame(out)
    if len(D):
        D = D[(D.strong_pos > 0) & (D.strong_neg > 0)].sort_values(
            ["flip_score", "std_corr"], ascending=False)
        print(f"{len(D)} (class, feature) pairs push in opposite directions in different blocks. Top 15:")
        print(D.head(15).to_string(index=False))
        D.to_csv(f"{a.out}/D_sign_flip_features.csv", index=False)
    else:
        print("no sign-flipping (class, feature) pairs found -> relationship is fairly consistent.")

    # ---------------------------------------------------------------- E
    hdr("E. DOES DROPPING TRAIN-vs-TEST DRIFT FEATURES HELP BLOCK-HELD-OUT F1?")
    auc = {}
    zt = np.r_[np.zeros(len(tr)), np.ones(len(te))]
    for f in feats:
        v = np.r_[tr[f].values, te[f].values].astype(float)
        v = np.where(np.isnan(v), np.nanmedian(v), v)
        auc[f] = abs(roc_auc_score(zt, v) - 0.5) + 0.5
    drift = pd.Series(auc).sort_values(ascending=False)
    print("most drifting features (univariate train-vs-test AUC):")
    print(drift.head(10).round(3).to_string())
    drift.to_csv(f"{a.out}/E_feature_drift_auc.csv", header=["auc"])
    res = []
    for k in [int(v) for v in a.drop_k.split(",")]:
        cols = [f for f in feats if f not in set(drift.index[:k])]
        sc = []
        for name, held in splits:
            m, p = run_split(cols, held)
            sc.append(f1_score(y[m], p, average="macro", labels=range(len(classes))))
        res.append({"dropped_top_k": k, "n_features": len(cols), "mean_f1": np.mean(sc),
                    "std_f1": np.std(sc), "orig_split_f1": sc[0]})
        print(f"drop top {k:2d}: mean F1={np.mean(sc):.4f}  std={np.std(sc):.4f}  orig split={sc[0]:.4f}")
    pd.DataFrame(res).to_csv(f"{a.out}/E_drift_drop.csv", index=False)
    print(f"\nCSV outputs in ./{a.out}/")


if __name__ == "__main__":
    main()

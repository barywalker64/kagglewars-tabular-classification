"""
kw_diagnostics2.py -- Stage 0b: follow-up READ-ONLY diagnostics for Kaggle Wars.
New file. Does not import or modify train_kagglewars_v2.py or kw_diagnostics.py.

Run:
    python kw_diagnostics2.py --train Train.csv --test test__1_.csv --block-size 5000
Needs: numpy, pandas, scikit-learn. Expected runtime: a few minutes.

Questions it answers:
  1. What does the ID encode? (order, ranges, overlap between train and test)
  2. What are the NaN patterns, and how do train/test/class mixes differ per pattern?
  3. Do patterns / labels come in runs along file order (find real batch boundaries)?
  4. Are blocks identifiable from features even INSIDE one class (batch effect)?
  5. Is train-vs-test separable even INSIDE one NaN pattern?
  6. Does Z differ between train and test?
"""
import argparse
import os

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold


def hdr(t):
    print("\n" + "=" * 70 + f"\n{t}\n" + "=" * 70)


def oof_auc(X, z, seed, iters=50, folds=3):
    z = np.asarray(z).astype(int)
    p = np.zeros(len(z))
    for a, b in StratifiedKFold(folds, shuffle=True, random_state=seed).split(X, z):
        m = HistGradientBoostingClassifier(max_iter=iters, learning_rate=0.1,
                                           random_state=seed)
        m.fit(X.iloc[a], z[a])
        p[b] = m.predict_proba(X.iloc[b])[:, 1]
    return roc_auc_score(z, p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--test", required=True)
    ap.add_argument("--block-size", type=int, default=5000)
    ap.add_argument("--sample", type=int, default=12000)
    ap.add_argument("--out", default="kw_diag_out")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(a.seed)

    tr, te = pd.read_csv(a.train), pd.read_csv(a.test)
    target = [c for c in tr.columns if c not in te.columns][0]
    id_col = next((c for c in tr.columns if c.lower() == "id"), tr.columns[0])
    feats = [c for c in tr.columns if c not in (target, id_col)]
    cat = [c for c in feats if not pd.api.types.is_numeric_dtype(tr[c])]
    num = [c for c in feats if c not in cat]
    y = tr[target].astype(str).values
    classes = sorted(np.unique(y))
    block = np.arange(len(tr)) // a.block_size
    nb = block.max() + 1

    def encode(df):
        d = df[feats].copy()
        for c in cat:
            cats = sorted(set(tr[c].astype(str)) | set(te[c].astype(str)))
            d[c] = pd.Categorical(d[c].astype(str), categories=cats).codes
        return d

    Xtr, Xte = encode(tr), encode(te)

    # ------------------------------------------------------------- 1. ID
    hdr("1. WHAT DOES THE ID ENCODE?")
    print(f"dtype={tr[id_col].dtype}")
    print("train head:", tr[id_col].head(3).tolist(), " tail:", tr[id_col].tail(3).tolist())
    print("test  head:", te[id_col].head(3).tolist(), " tail:", te[id_col].tail(3).tolist())
    n_tr = pd.to_numeric(tr[id_col].astype(str).str.extract(r"(\d+)")[0], errors="coerce")
    n_te = pd.to_numeric(te[id_col].astype(str).str.extract(r"(\d+)")[0], errors="coerce")
    if n_tr.notna().mean() > 0.99 and n_te.notna().mean() > 0.99:
        print(f"numeric part: train [{n_tr.min():.0f}, {n_tr.max():.0f}]  "
              f"test [{n_te.min():.0f}, {n_te.max():.0f}]")
        print(f"ranges overlap: {max(n_tr.min(), n_te.min()) <= min(n_tr.max(), n_te.max())}")
        print(f"Spearman(row order, ID number) in train = "
              f"{pd.Series(np.arange(len(n_tr))).corr(n_tr, method='spearman'):.3f}")
        z = np.r_[np.zeros(len(n_tr)), np.ones(len(n_te))]
        print(f"ID-number-alone train-vs-test AUC = {roc_auc_score(z, np.r_[n_tr, n_te]):.4f}")
    else:
        print("could not extract a numeric part from the ID.")
    print(f"duplicate IDs: train={tr[id_col].duplicated().sum()}  test={te[id_col].duplicated().sum()}  "
          f"shared between train and test={len(set(tr[id_col]) & set(te[id_col]))}")

    # ------------------------------------------------------------- 2. patterns
    hdr("2. NaN PATTERNS")
    M_tr, M_te = tr[num].isna(), te[num].isna()
    h_tr = pd.util.hash_pandas_object(M_tr.astype(np.uint8), index=False).values
    h_te = pd.util.hash_pandas_object(M_te.astype(np.uint8), index=False).values
    order = pd.Series(np.r_[h_tr, h_te]).value_counts().index
    pid = {h: i for i, h in enumerate(order)}
    p_tr = pd.Series(h_tr).map(pid).values
    p_te = pd.Series(h_te).map(pid).values
    P = len(order)
    nn = np.r_[M_tr.values.sum(1), M_te.values.sum(1)]
    pp = np.r_[p_tr, p_te]
    tab = pd.DataFrame({
        "n_train": np.bincount(p_tr, minlength=P),
        "n_test": np.bincount(p_te, minlength=P),
        "n_missing_feats": pd.Series(nn).groupby(pp).mean().reindex(range(P)).round(1).values})
    tab["share_train"] = (tab.n_train / tab.n_train.sum()).round(3)
    tab["share_test"] = (tab.n_test / tab.n_test.sum()).round(3)
    print(tab.to_string())
    sc = (tab.share_test / (tab.share_train + tab.share_test).replace(0, np.nan)).fillna(0.5)
    zz = np.r_[np.zeros(len(p_tr)), np.ones(len(p_te))]
    print(f"AUC of NaN-pattern alone for train-vs-test = "
          f"{roc_auc_score(zz, sc.values[pp]):.4f}")
    mix = pd.crosstab(p_tr, y, normalize="index").reindex(columns=classes).fillna(0).round(2)
    print("\nclass mix inside each pattern (rows = pattern id, train only):")
    print(mix.to_string())
    sig = {}
    for c in num:
        sig.setdefault(M_tr[c].values.tobytes(), []).append(c)
    sizes = sorted((len(v) for v in sig.values()), reverse=True)
    print(f"\nfeatures grouped by identical missingness in train: {len(sig)} groups, sizes {sizes}")
    tab.to_csv(f"{a.out}/nan_pattern_table.csv")
    mix.to_csv(f"{a.out}/nan_pattern_class_mix.csv")

    # ------------------------------------------------------------- 3. order
    hdr("3. RUNS ALONG FILE ORDER (train)")
    q = np.bincount(p_tr) / len(p_tr)
    ch = int((p_tr[1:] != p_tr[:-1]).sum())
    exp = (len(p_tr) - 1) * (1 - (q ** 2).sum())
    print(f"pattern changes between adjacent rows: {ch}  (expected if shuffled ≈ {exp:.0f})")
    print(f"mean pattern run length = {len(p_tr) / (ch + 1):.1f} rows")
    bp = pd.crosstab(block, p_tr, normalize="index").round(2)
    print(f"\npattern mix per block (block = row//{a.block_size}):")
    print(bp.to_string())
    bp.to_csv(f"{a.out}/pattern_by_block.csv")

    # ------------------------------------------------------------- 4. block identifiability
    hdr("4. CAN FEATURES IDENTIFY THE BLOCK? (3-fold OOF AUC, block-vs-rest)")

    def block_scan(idx, label):
        idx = np.sort(rng.choice(idx, min(a.sample, len(idx)), replace=False))
        Xs, bs = Xtr.iloc[idx].reset_index(drop=True), block[idx]
        res = {}
        for b in range(nb):
            if 100 <= (bs == b).sum() <= len(bs) - 100:
                res[b] = oof_auc(Xs, bs == b, a.seed)
        s = pd.Series(res)
        print(f"{label}: mean AUC={s.mean():.3f}  min={s.min():.3f}  max={s.max():.3f}")
        print("  per block:", {int(k): round(float(v), 2) for k, v in s.items()})
        return s

    s_all = block_scan(np.arange(len(tr)), "all classes")
    big = pd.Series(y).value_counts().idxmax()
    s_in = block_scan(np.where(y == big)[0], f"inside largest class {big}")
    print("-> inside-class AUC well above 0.5 means batch effects exist beyond class mix.")
    pd.DataFrame({"all_classes": s_all, f"within_{big}": s_in}).to_csv(f"{a.out}/block_auc.csv")

    # ------------------------------------------------------------- 5. within-pattern adversarial
    hdr("5. TRAIN-vs-TEST SEPARABILITY INSIDE ONE NaN PATTERN")
    shared = [i for i in range(P) if tab.n_train[i] >= 200 and tab.n_test[i] >= 200]
    if shared:
        k = max(shared, key=lambda i: min(tab.n_train[i], tab.n_test[i]))
        i_tr, i_te = np.where(p_tr == k)[0], np.where(p_te == k)[0]
        m = min(a.sample // 2, len(i_tr), len(i_te))
        i_tr, i_te = rng.choice(i_tr, m, replace=False), rng.choice(i_te, m, replace=False)
        Xa = pd.concat([Xtr.iloc[i_tr], Xte.iloc[i_te]], ignore_index=True)
        za = np.r_[np.zeros(m), np.ones(m)]
        Xa = Xa.loc[:, Xa.notna().any()]  # features that are 100% NaN inside this pattern carry no signal
        print(f"pattern {k}: {m} train + {m} test rows -> AUC = "
              f"{oof_auc(Xa, za, a.seed):.4f}")
        print("-> still ~1.0 means the shift is not just the NaN-pattern mix.")
    else:
        print("no pattern has >=200 rows in both train and test.")

    # ------------------------------------------------------------- 6. Z
    hdr("6. CATEGORICAL Z: TRAIN vs TEST SHARES")
    for c in cat:
        d = pd.DataFrame({"train": tr[c].astype(str).value_counts(normalize=True),
                          "test": te[c].astype(str).value_counts(normalize=True)}).fillna(0)
        print(f"{c}: {len(d)} levels; levels only in test: {(d.train == 0).sum()}; "
              f"only in train: {(d.test == 0).sum()}")
        print(d.sort_values("train", ascending=False).head(12).round(3).to_string())
    print(f"\nCSV outputs written to ./{a.out}/")


if __name__ == "__main__":
    main()

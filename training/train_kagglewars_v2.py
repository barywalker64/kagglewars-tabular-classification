"""Reproduce the Kaggle Wars v2 submission from the three original CSVs.

Run: python train_kagglewars_v2.py
Optional score check: python train_kagglewars_v2.py --validate-only

Keep the original input row order; neighborhood features use 5,000-row batches.
Test features are used together within a batch. Target labels come only from Train.csv.
Tested with Python 3.14, numpy 2.5.4, pandas 3.1.1, scipy 1.18.1,
scikit-learn 1.9.1, lightgbm 4.7.0 and threadpoolctl 3.8.0.
"""

from tempfile import NamedTemporaryFile
from scipy import sparse
from scipy.optimize import nnls
from scipy.spatial import cKDTree
from scipy.stats import spearmanr
import argparse
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import QuantileTransformer, RobustScaler
from threadpoolctl import threadpool_limits

SIGNALS = [f"X{i:03d}" for i in range(60)]
ABSOLUTE_LEVEL = {"X000", "X008", "X020", "X051"}
CATEGORIES = [f"P{i:02d}" for i in range(5)]
FAMILIES = [[0], [1, 5, 9], [2, 4, 7, 8], [3], [6, 10]]
BLOCK_SIZE = 5000


def basic_features(frame):
    features = frame[[s for s in SIGNALS if s not in ABSOLUTE_LEVEL]].copy()
    features["n_missing"] = frame[SIGNALS].isna().sum(axis=1)
    category = pd.Categorical(frame.Z, categories=CATEGORIES)
    indicators = pd.get_dummies(category, prefix="Z")
    indicators.index = frame.index
    return pd.concat([features, indicators], axis=1)


def add_components(train, other, left, right):
    # Columns with the same missing-value pattern can be decomposed together.
    groups = {}
    for col in SIGNALS:
        pattern = train[col].isna().to_numpy().tobytes()
        groups.setdefault(pattern, []).append(col)
    for cols in groups.values():
        sample = train[cols].dropna()
        if len(cols) < 2 or len(sample) < len(cols):
            continue
        scaler = RobustScaler(quantile_range=(10, 90)).fit(sample)
        training_values = np.clip(scaler.transform(sample), -8, 8)
        pca = PCA(n_components=len(cols), svd_solver="full").fit(training_values)
        for frame, features in [(train, left), (other, right)]:
            values = np.clip(scaler.transform(frame[cols]), -8, 8)
            present = np.isfinite(values).all(axis=1)
            components = np.full((len(frame), len(cols)), np.nan)
            if present.any():
                components[present] = pca.transform(values[present])
            for i in range(len(cols)):
                features[f"pc_{cols[0]}_{i}"] = components[:, i]


def residual_features(train, other, left, right):
    # Fit rank mappings, correlated pairs and slopes using training features only.
    mapper = QuantileTransformer(n_quantiles=512, subsample=None, random_state=9)
    train_ranks = mapper.fit_transform(train[SIGNALS])
    other_ranks = mapper.transform(other[SIGNALS])
    correlations = pd.DataFrame(train_ranks).corr().abs().to_numpy()
    pairs = set()
    for i, row in enumerate(correlations):
        choices = np.flatnonzero((row > 0.70) & (np.arange(len(row)) != i))
        for j in choices[np.argsort(-row[choices])[:3]]:
            pairs.add(tuple(sorted((i, j))))

    train_extra, other_extra = {}, {}
    for i, j in sorted(pairs):
        center = (
            (train_ranks[:, i] > 0.05)
            & (train_ranks[:, i] < 0.95)
            & (train_ranks[:, j] > 0.05)
            & (train_ranks[:, j] < 0.95)
        )
        if center.sum() < 40:
            continue
        c1, c2 = SIGNALS[i], SIGNALS[j]
        cov = np.cov(train.loc[center, c1], train.loc[center, c2])
        slope = cov[0, 1] / max(cov[0, 0], 1e-12)
        for frame, ranks, extra in [
            (train, train_ranks, train_extra),
            (other, other_ranks, other_extra),
        ]:
            extra[f"res_{c1}_{c2}"] = (
                frame[c2].to_numpy() - slope * frame[c1].to_numpy()
            )
            extra[f"rank_{c1}_{c2}"] = ranks[:, j] - np.sign(slope) * ranks[:, i]
    return (
        pd.concat([left, pd.DataFrame(train_extra, index=left.index)], axis=1),
        pd.concat([right, pd.DataFrame(other_extra, index=right.index)], axis=1),
    )


def row_weights(train, labels, exponent):
    blocks = train.index.to_numpy() // BLOCK_SIZE
    counts = pd.Series(labels).groupby([blocks, labels]).transform("size").to_numpy()
    weights = counts.astype(float) ** -exponent
    return weights / weights.mean()


def boosting(seed, leaves, residual=False):
    return lgb.LGBMClassifier(
        n_estimators=260 if residual else 240,
        learning_rate=0.045,
        num_leaves=leaves,
        min_child_samples=45,
        colsample_bytree=0.6 if residual else 0.65,
        subsample=0.8,
        subsample_freq=1,
        reg_lambda=4,
        n_jobs=6,
        verbosity=-1,
        random_state=seed,
    )


def reference_probabilities(train, other, labels):
    print("Training randomized trees...", flush=True)
    basic_train, basic_other = basic_features(train), basic_features(other)
    forest = ExtraTreesClassifier(
        n_estimators=160,
        min_samples_leaf=3,
        max_features=0.65,
        n_jobs=5,
        random_state=51,
    )
    forest.fit(
        basic_train.fillna(-1e6), labels, sample_weight=row_weights(train, labels, 0.45)
    )
    forest_probs = forest.predict_proba(basic_other.fillna(-1e6))
    del forest

    left, right = basic_train.copy(), basic_other.copy()
    with threadpool_limits(limits=2):
        add_components(train, other, left, right)
    weights = row_weights(train, labels, 0.3)
    print("Training multiclass model and class-family specialists...", flush=True)
    flat = boosting(31, 47).fit(left, labels, sample_weight=weights)
    flat_probs = flat.predict_proba(right)
    families = np.empty_like(labels)
    for i, classes in enumerate(FAMILIES):
        families[np.isin(labels, classes)] = i
    parent = boosting(32, 47).fit(left, families, sample_weight=weights)
    family_probs = parent.predict_proba(right)
    hierarchical = np.zeros_like(flat_probs)
    for i, classes in enumerate(FAMILIES):
        rows = families == i
        if len(classes) == 1:
            hierarchical[:, classes] = family_probs[:, [i]]
        else:
            model = boosting(33 + i, 31).fit(
                left[rows], labels[rows], sample_weight=weights[rows]
            )
            hierarchical[:, model.classes_] = family_probs[
                :, [i]
            ] * model.predict_proba(right)

    print("Training model on differences between related measurements...", flush=True)
    left, right = residual_features(train, other, left, right)
    residual = boosting(75, 39, residual=True).fit(left, labels, sample_weight=weights)
    probabilities = (
        0.4 * hierarchical
        + 0.15 * flat_probs
        + 0.35 * residual.predict_proba(right)
        + 0.1 * forest_probs
    )
    if not np.isfinite(probabilities).all() or not np.allclose(
        probabilities.sum(axis=1), 1
    ):
        raise ValueError("Invalid prediction probabilities.")
    return probabilities


def labels(frame):
    return (
        frame["target"]
        .str.extract(r"^K([0-9]{2})$", expand=False)
        .astype(int)
        .to_numpy()
    )


AXES = [
    (
        [(26, 57, 24), (59, 56, 27), (40, 2, 29)],
        [(28, 34, 31), (22, 12, 23), (10, 54, 14)],
    ),
    ([(9, 6, 50), (47, 17, 33), (3, 43, 45)], [(38, 41, 49), (1, 53, 36), (25, 37, 4)]),
    (
        [(15, 39, 52), (58, 30, 16), (7, 5, 35)],
        [(13, 48, 44), (19, 21, 42), (18, 46, 55)],
    ),
]


def calibrate_axis(a, b, ids):
    cols = [f"X{i:03d}" for i in ids]
    v = a[cols].dropna().to_numpy()
    center = v.mean(0)
    scale = v.std(0)
    x = (v - center) / scale
    basis = np.column_stack([x, x * x])
    bs = basis.std(0)
    corr = np.corrcoef(basis.T)
    _, vec = np.linalg.eigh(corr)
    coef = vec[:, 0] / bs
    linear = coef[:3]
    quad = coef[3:]
    zero = -linear / (2 * quad)
    gains = np.sqrt(np.abs(quad / quad[0]))

    def conv(frame):
        values = (frame[cols].to_numpy() - center) / scale
        return (values - zero) * gains

    return conv(a), conv(b)


def axis_features(a, b):
    out = [{}, {}]
    for sensor, (axes, extrema) in enumerate(AXES):
        va = []
        vb = []
        for axis in axes:
            u, v = calibrate_axis(a, b, axis)
            va.append(u)
            vb.append(v)
        aa = np.stack(va, axis=1)
        bb = np.stack(vb, axis=1)
        good = np.isfinite(aa).all(axis=(1, 2))
        vals = aa[good]
        # Calibrate relative axis units using quiet observations; fallback uses robust scales.
        # The mean-channel scale of each triple is normalized during quadratic fitting.
        typical = np.maximum(np.percentile(np.abs(vals[:, :, 2]), 75, axis=0), 1e-6)
        units = 1 / typical
        if sensor == 0:
            quiet = np.linalg.norm(vals[:, :, 1] * units, axis=1)
            quietrows = quiet <= np.quantile(quiet, 0.25)
            base = vals[quietrows, :, 0] ** 2
            weights, _ = nnls(base, np.ones(len(base)))
            if np.all(weights > 1e-8):
                units = np.sqrt(weights)
        for df, raw, buf in zip([a, b], [aa, bb], out):
            name = f"s{sensor}"
            v = raw * units[None, :, None]
            mean = v[:, :, 0]
            std = np.abs(v[:, :, 1])
            rms = np.abs(v[:, :, 2])
            norm = np.linalg.norm(mean, axis=1)
            sd = np.linalg.norm(std, axis=1)
            energy = np.linalg.norm(rms, axis=1)
            buf[name + "_mean_norm"] = norm
            buf[name + "_std_norm"] = sd
            buf[name + "_rms_norm"] = energy
            buf[name + "_variation"] = sd / (energy + 1e-6)
            buf[name + "_axis_skew"] = std.max(axis=1) / (sd + 1e-6)
            buf[name + "_abs_mean_min"] = np.abs(mean).min(axis=1)
            buf[name + "_abs_mean_max"] = np.abs(mean).max(axis=1)
            denom = norm + 1e-6
            direction = mean / denom[:, None]
            buf[name + "_along"] = np.linalg.norm(direction * std, axis=1)
            for j in range(3):
                buf[f"{name}_tilt{j}"] = direction[:, j]
                buf[f"{name}_sdshare{j}"] = std[:, j] / (sd + 1e-6)
                buf[f"{name}_variation{j}"] = std[:, j] / (rms[:, j] + 1e-6)
        # Identify each axis's extrema triple and its range statistically, on training only.
        for axis in range(3):
            std = np.abs(aa[:, axis, 1])
            mean = aa[:, axis, 0]
            candidates = []
            for group in extrema:
                for ir in group:
                    sig = a[f"X{ir:03d}"].to_numpy()
                    valid = np.isfinite(sig) & np.isfinite(std)
                    coef = spearmanr(std[valid], sig[valid]).statistic
                    candidates.append((abs(coef), ir, group))
            _, rcol, group = max(candidates)
            levels = [c for c in group if c != rcol]
            quiet = np.isfinite(std) & (std < np.nanquantile(std, 0.23))
            # Estimate per-channel origin and units at low variance.
            rawlevel = a[[f"X{j:03d}" for j in levels]].to_numpy()
            calib = [np.polyfit(rawlevel[quiet, j], mean[quiet], 1) for j in range(2)]
            for df, raw, buf in zip([a, b], [aa, bb], out):
                vv = raw[:, axis, :]
                u = np.polyval(calib[0], df[f"X{levels[0]:03d}"].to_numpy())
                w = np.polyval(calib[1], df[f"X{levels[1]:03d}"].to_numpy())
                interval = np.abs(u - w)
                tag = f"s{sensor}a{axis}"
                buf[tag + "_position"] = (vv[:, 0] - (u + w) / 2) / (interval + 0.015)
                buf[tag + "_crest"] = interval / (np.abs(vv[:, 1]) + 0.015)
                buf[tag + "_span"] = interval * units[axis]
                buf[tag + "_offset"] = ((u + w) / 2 - vv[:, 0]) * units[axis]
        for buf in out:
            tilts = np.column_stack([buf[f"s{sensor}_tilt{k}"] for k in range(3)])
            spans = np.column_stack([buf[f"s{sensor}a{k}_span"] for k in range(3)])
            offsets = np.column_stack([buf[f"s{sensor}a{k}_offset"] for k in range(3)])
            scale = buf[f"s{sensor}_std_norm"] + 0.015
            buf[f"s{sensor}_range_norm"] = np.linalg.norm(spans, axis=1)
            buf[f"s{sensor}_asym"] = np.sum(tilts * offsets, axis=1) / scale
            buf[f"s{sensor}_peak"] = np.linalg.norm(offsets, axis=1) / scale
            buf[f"s{sensor}_vertical_span"] = (
                np.sum(np.abs(tilts) * spans, axis=1) / scale
            )
    for buf in out:
        for i, j in [(0, 1), (0, 2), (1, 2)]:
            buf[f"energy_ratio_{i}_{j}"] = buf[f"s{i}_std_norm"] / (
                buf[f"s{j}_std_norm"] + 0.01
            )
    return [pd.DataFrame(buf, index=df.index) for df, buf in zip([a, b], out)]


def make_graph(frame):
    n = len(frame)
    block = frame.index.to_numpy() // 5000
    groupid = pd.factorize(pd.MultiIndex.from_arrays([block, frame.Z]))[0]
    xs = frame[SIGNALS].to_numpy()
    graph = sparse.csr_matrix((n, n), dtype=np.float32)
    for col in range(xs.shape[1]):
        values = xs[:, col]
        valid = np.isfinite(values)
        rows = np.flatnonzero(valid)
        codes = pd.factorize(
            pd.MultiIndex.from_arrays([groupid[valid], values[valid]])
        )[0]
        counts = np.bincount(codes)
        keep = (counts[codes] >= 2) & (counts[codes] <= 95)
        if not keep.any():
            continue
        codes = codes[keep]
        weights = (np.log(100 / counts[codes]) / np.log(50)).astype(np.float32)
        indicators = sparse.csr_matrix(
            (np.sqrt(weights), (rows[keep], codes)), shape=(n, len(counts))
        )
        graph = graph + indicators @ indicators.T
    graph.setdiag(0)
    graph.eliminate_zeros()
    # Amplify several exact measurements shared by a pair of different windows.
    graph.data = np.maximum(0, graph.data - 0.8) ** 2
    graph.eliminate_zeros()
    return graph


def twins(frame):
    # Identify near-identical rows separately inside each observed batch.
    cols = [2, 10, 12, 14, 22, 23, 24, 26, 27, 28, 29, 31, 34, 40, 54, 56, 57, 59]
    xf = frame[[f"X{i:03d}" for i in cols]].to_numpy()
    median = np.nanmedian(xf, axis=0)
    scale = np.nanquantile(xf, 0.75, axis=0) - np.nanquantile(xf, 0.25, axis=0)
    mat = np.nan_to_num((xf - median) / np.maximum(1e-6, scale), nan=-50)
    block = frame.index.to_numpy() // 5000
    mate = np.arange(len(frame))
    for key, idx in frame.groupby([block, frame.Z], sort=False).indices.items():
        if len(idx) < 4:
            continue
        d, j = cKDTree(mat[idx]).query(mat[idx], k=3, workers=2)
        ok = (
            (d[:, 1] < 0.05)
            & (d[:, 1] < 0.35 * np.maximum(d[:, 2], 1e-10))
            & (j[j[:, 1], 1] == np.arange(len(idx)))
        )
        mate[idx[ok]] = idx[j[ok, 1]]
    return mate


def graph_context(frame):
    graph = make_graph(frame)
    mate = twins(frame)
    # Link the two augmented versions to the same neighboring observations.
    n = len(frame)
    ident = sparse.eye(n, dtype=np.float32, format="csr")
    transfer = (
        sparse.csr_matrix(
            (np.ones(n, dtype=np.float32), (np.arange(n), mate)), shape=(n, n)
        )
        + ident
    )
    transfer.data[:] = 1
    g = transfer @ graph @ transfer.T
    g.setdiag(0)
    g.eliminate_zeros()
    return g


def smooth(graph, pr, steps=4, restart=0.45):
    s = np.asarray(graph.sum(1)).ravel()
    weights = sparse.diags(1 / np.maximum(s, 0.001)) @ graph
    alpha = np.where(s > 0, restart, 1)[:, None]
    cur = pr
    for i in range(steps):
        cur = alpha * pr + (1 - alpha) * (weights @ cur)
    return cur


def neighborhoods(frame, ranked, signal_groups):
    output = {}
    block = frame.index.to_numpy() // 5000
    masks = frame[["X002", "X001", "X005", "X000"]].isna().to_numpy().dot([1, 2, 4, 8])
    target = ranked
    for view, cols in signal_groups.items():
        n = len(frame)
        ncol = len(SIGNALS)
        avg = np.zeros((n, ncol), np.float32)
        spread = np.zeros((n, ncol), np.float32)
        for key, positions in frame.groupby(
            [block, frame.Z, masks], sort=False
        ).indices.items():
            idx = np.asarray(positions)
            active = np.array(
                [i for i in cols if np.isfinite(ranked[idx[0], i])], dtype=int
            )
            vals = np.nan_to_num(target[idx], nan=0.5)
            if not len(active) or len(idx) < 6:
                avg[idx] = vals
                continue
            x = ranked[np.ix_(idx, active)]
            k = min(26, len(idx))
            distances, ids = cKDTree(x).query(x, k=k, workers=2)
            # Use multiple neighbours; do not let augmented twin rows dominate training.
            d = distances[:, 2:]
            nbr = ids[:, 2:]
            weights = 1 / (0.02 + np.maximum(d, d[:, [min(4, d.shape[1] - 1)]]))
            weights /= weights.sum(axis=1, keepdims=True)
            selected = vals[nbr]
            mean = np.einsum("ij,ijk->ik", weights, selected)
            avg[idx] = mean
            spread[idx] = np.sqrt(
                np.maximum(0, np.einsum("ij,ijk->ik", weights, selected**2) - mean**2)
            )
        for col in [
            2,
            3,
            5,
            6,
            7,
            9,
            10,
            11,
            12,
            14,
            16,
            19,
            21,
            22,
            24,
            26,
            27,
            28,
            29,
            31,
            32,
            34,
            36,
            40,
            41,
            43,
            46,
            47,
            52,
            53,
            55,
            56,
            57,
            59,
        ]:
            output[f"{view}_mean{col}"] = avg[:, col]
            if col in [2, 7, 11, 16, 24, 31, 32, 40, 46, 57]:
                output[f"{view}_std{col}"] = spread[:, col]
    return pd.DataFrame(output, index=frame.index)


def neighborhood_design(a, b):
    mapper = QuantileTransformer(n_quantiles=700, subsample=None, random_state=19)
    qa = mapper.fit_transform(a[SIGNALS])
    qb = mapper.transform(b[SIGNALS])
    views = {
        "level": [20, 31, 28, 40, 59],
        "shape": [2, 14, 22, 24, 27, 29, 56, 57],
        "dynamic": [1, 5, 6, 9, 11, 16, 19, 32, 41, 46, 47, 52, 53],
    }
    fa = basic_features(a)
    fb = basic_features(b)
    with threadpool_limits(limits=2):
        add_components(a, b, fa, fb)
    return (
        pd.concat([fa, neighborhoods(a, qa, views)], axis=1),
        pd.concat([fb, neighborhoods(b, qb, views)], axis=1),
    )


def neighborhood_probabilities(a, b):
    x, t = neighborhood_design(a, b)
    y = labels(a)
    params = dict(
        n_estimators=265,
        num_leaves=31,
        learning_rate=0.045,
        min_child_samples=50,
        colsample_bytree=0.55,
        subsample=0.8,
        subsample_freq=1,
        reg_lambda=5,
        n_jobs=5,
        verbosity=-1,
        random_state=65,
    )
    m = lgb.LGBMClassifier(**params)
    m.fit(x, y, sample_weight=row_weights(a, y, 0.32))
    return m.predict_proba(t)


def contextual(df, ph, mapper, fit):
    ph = ph.copy()
    for c in [
        "X020",
        "X031",
        "X040",
        "X011",
        "X032",
        "X059",
        "X028",
        "X029",
        "X019",
        "X007",
        "X052",
        "X053",
    ]:
        ph[c] = df[c]
    vals = mapper.fit_transform(ph) if fit else mapper.transform(ph)
    ranked = pd.DataFrame(vals, index=df.index, columns=ph.columns)
    groups = df.groupby(
        [
            df.index.to_numpy() // 5000,
            df.Z,
            df[["X000", "X001", "X002", "X005"]].isna().to_numpy().dot([1, 2, 4, 8]),
        ],
        sort=False,
    ).indices
    out = {}
    targets = [
        "s0_std_norm",
        "s0_mean_norm",
        "s0_rms_norm",
        "s0_variation",
        "s0_along",
        "s0_asym",
        "s0_peak",
        "s0_tilt0",
        "s0_tilt1",
        "s0_tilt2",
        "s1_std_norm",
        "s1_mean_norm",
        "s1_asym",
        "s2_std_norm",
        "s2_mean_norm",
        "s2_asym",
        "s0a0_position",
        "s0a1_position",
        "s0a2_position",
        "X011",
        "X032",
        "X031",
        "X029",
        "X059",
        "X007",
        "X019",
        "X052",
        "X053",
    ]
    views = [
        ["s0_tilt0", "s0_tilt1", "s0_tilt2", "X020"],
        [
            "s0_std_norm",
            "s0_mean_norm",
            "s0_along",
            "s1_std_norm",
            "s2_std_norm",
            "X032",
        ],
        ["X020", "X031", "X028", "X040", "X059"],
    ]
    values = np.nan_to_num(ranked[targets].to_numpy(), nan=0.5)
    for v, cols in enumerate(views):
        avg = values.copy()
        inp = ranked[cols].to_numpy()
        for idx in groups.values():
            active = np.isfinite(inp[idx]).all(axis=0)
            if len(idx) < 9 or not active.any():
                continue
            xx = inp[idx][:, active]
            d, j = cKDTree(xx).query(xx, k=min(33, len(idx)), workers=2)
            w = 1 / (0.015 + np.maximum(d[:, 2:], d[:, [6]]))
            w /= w.sum(1, keepdims=True)
            avg[idx] = np.einsum("ij,ijk->ik", w, values[idx][j[:, 2:]])
        for j, c in enumerate(targets):
            out[f"neigh{v}_{c}"] = avg[:, j]
    return pd.concat([ph, pd.DataFrame(out, index=df.index)], axis=1).drop(
        columns=[c for c in ph if c.startswith("X")]
    )


def axis_probabilities(a, b):
    x, t = basic_features(a), basic_features(b)
    with threadpool_limits(limits=2):
        add_components(a, b, x, t)
        fa, fb = axis_features(a, b)
    mapper = QuantileTransformer(n_quantiles=600, subsample=None, random_state=7)
    x = pd.concat([x, contextual(a, fa, mapper, True)], axis=1)
    t = pd.concat([t, contextual(b, fb, mapper, False)], axis=1)
    y = labels(a)
    w = row_weights(a, y, 0.34)

    def fit(rows, lab, seed):
        m = lgb.LGBMClassifier(
            n_estimators=260,
            num_leaves=35,
            learning_rate=0.045,
            min_child_samples=55,
            colsample_bytree=0.58,
            subsample=0.8,
            subsample_freq=1,
            reg_lambda=5,
            n_jobs=5,
            verbosity=-1,
            random_state=seed,
        )
        m.fit(x[rows], lab, sample_weight=w[rows])
        return m.predict_proba(t)

    allrows = np.ones(len(y), bool)
    families = [[0], [1, 5, 9], [2, 4, 7, 8], [3], [6, 10]]
    coarse = np.empty_like(y)
    for i, classes in enumerate(families):
        coarse[np.isin(y, classes)] = i
    top = fit(allrows, coarse, 56)
    hier = np.zeros((len(b), 11))
    for i, classes in enumerate(families):
        rows = coarse == i
        within = fit(rows, y[rows], 57 + i) if len(classes) > 1 else 1
        hier[:, classes] = top[:, [i]] * within
    return hier


def neighborhood_features(frame, values):
    graph = graph_context(frame)
    # For each row keep only high-evidence edges. A single popular value can create spurious links.
    graph = sparse.csr_matrix(graph)
    peak = graph.max(axis=1).toarray().ravel()
    rowwise = np.repeat(peak, np.diff(graph.indptr))
    graph.data[graph.data < np.maximum(1.2, 0.15 * rowwise)] = 0
    graph.eliminate_zeros()
    numeric = np.nan_to_num(values, nan=0.5).astype(np.float32)
    m = smooth(graph, numeric, 8, 0.25)
    sd = np.sqrt(np.maximum(0, smooth(graph, numeric**2, 8, 0.25) - m**2))
    out = {}
    for i in range(values.shape[1]):
        out[f"linkmean{i}"] = m[:, i]
        if i in [2, 5, 6, 9, 11, 14, 16, 24, 27, 29, 31, 32, 40, 46, 47, 57]:
            out[f"linkstd{i}"] = sd[:, i]
    return pd.DataFrame(out, index=frame.index)


def graph_probabilities(a, b):
    x, t = neighborhood_design(a, b)
    mapper = QuantileTransformer(n_quantiles=700, subsample=None, random_state=19)
    qa = mapper.fit_transform(a[SIGNALS])
    qb = mapper.transform(b[SIGNALS])
    x = pd.concat([x, neighborhood_features(a, qa)], axis=1)
    t = pd.concat([t, neighborhood_features(b, qb)], axis=1)
    y = labels(a)
    params = dict(
        n_estimators=265,
        num_leaves=31,
        learning_rate=0.045,
        min_child_samples=50,
        colsample_bytree=0.55,
        subsample=0.8,
        subsample_freq=1,
        reg_lambda=5,
        n_jobs=5,
        verbosity=-1,
        random_state=65,
    )
    w = row_weights(a, y, 0.32)

    def fit_one(rows, lab):
        m = lgb.LGBMClassifier(**params)
        m.fit(x[rows], lab, sample_weight=w[rows])
        return m.predict_proba(t)

    all_rows = np.ones(len(y), bool)
    families = [[0], [1, 5, 9], [2, 4, 7, 8], [3], [6, 10]]
    coarse = np.empty_like(y)
    for i, classes in enumerate(families):
        coarse[np.isin(y, classes)] = i
    base = fit_one(all_rows, coarse)
    hier = np.zeros((len(b), 11))
    for i, classes in enumerate(families):
        use = coarse == i
        cond = fit_one(use, y[use]) if len(classes) > 1 else 1
        hier[:, classes] = base[:, [i]] * cond
    return hier


def level_features(train, other):
    base = train[["X008", "X020", "X000", "X011", "X032"]].dropna()
    small = base.X011 <= base.X011.quantile(0.04)
    scales = [
        np.polyfit(base.loc[small, c], base.loc[small, "X008"], 1)
        for c in ["X000", "X020"]
    ]
    floor = base.X011.quantile(0.001)
    ceiling = base.X032.quantile(0.999)

    def enrich(df):
        lo = np.polyval(scales[0], df.X000)
        hi = np.polyval(scales[1], df.X020)
        mean = df.X008.to_numpy()
        width = np.abs(hi - lo)
        std = abs(ceiling - df.X032.to_numpy())
        dyn = np.maximum(0, df.X011.to_numpy() - floor)
        data = {
            "level_asym": (mean - 0.5 * (lo + hi)) / (width + 0.018),
            "level_mid": mean - 0.5 * (lo + hi),
            "level_sharp": dyn / (std + 0.001),
            "level_width": width,
            "level_peak": np.maximum(abs(mean - lo), abs(mean - hi)) / (std + 0.002),
        }
        for c in ["X000", "X008", "X020", "X051"]:
            s = df[c]
            sub = s.groupby([df.index.to_numpy() // 5000, df.Z], sort=False)
            data["batch_rank" + c] = sub.rank(pct=True)
            data["batch_center" + c] = s - sub.transform("median")
        return pd.DataFrame(data, index=df.index)

    return enrich(train), enrich(other)


def pair_probabilities(a, b):
    xa, xb = basic_features(a), basic_features(b)
    with threadpool_limits(limits=2):
        add_components(a, b, xa, xb)
        fa, fb = axis_features(a, b)
    ga, gb = level_features(a, b)
    for f in [fa, fb]:
        for i in range(3):
            for j in range(3):
                f[f"relative_tilt{i}_{j}"] = f[f"s0_tilt{i}"] * f[f"s2_tilt{j}"]
    xa = pd.concat([xa, fa, ga], axis=1)
    xb = pd.concat([xb, fb, gb], axis=1)
    y = labels(a)
    w = row_weights(a, y, 0.37)

    def fit_in(rows, lab, seed):
        m = lgb.LGBMClassifier(
            n_estimators=235,
            num_leaves=31,
            learning_rate=0.045,
            min_child_samples=35,
            colsample_bytree=0.72,
            subsample=0.85,
            subsample_freq=1,
            reg_lambda=4,
            n_jobs=5,
            verbosity=-1,
            random_state=seed,
        )
        m.fit(xa[rows], lab, sample_weight=w[rows])
        return m.predict_proba(xb)

    allrows = np.ones(len(y), bool)
    # Factor nearby motion classes twice so the model can learn the contrasts within each pair.
    families = [[0, 3], [1, 5, 9], [2, 8], [4, 7], [6, 10]]
    coarse = np.empty_like(y)
    for i, cc in enumerate(families):
        coarse[np.isin(y, cc)] = i
    top = fit_in(allrows, coarse, 98)
    out = np.zeros((len(b), 11))
    for i, cc in enumerate(families):
        use = coarse == i
        out[:, cc] = top[:, [i]] * fit_in(use, y[use], 110 + i)
    return out



def predict_probabilities(train, other):
    """Fit the five v2 models and return their blended probabilities."""
    print("[1/5] Fitting the axis specialists", flush=True)
    probabilities = 4 * axis_probabilities(train, other)

    print("[2/5] Fitting the graph specialists", flush=True)
    probabilities += graph_probabilities(train, other)

    print("[3/5] Fitting the neighborhood model", flush=True)
    probabilities += neighborhood_probabilities(train, other)

    print("[4/5] Fitting the reference ensemble", flush=True)
    target = labels(train)
    probabilities += 2 * reference_probabilities(train, other, target)

    print("[5/5] Fitting the paired-class specialists", flush=True)
    probabilities += 2 * pair_probabilities(train, other)

    probabilities /= 10

    if not np.isfinite(probabilities).all() or not np.allclose(
        probabilities.sum(axis=1), 1
    ):
        raise ValueError("The ensemble returned invalid probabilities.")

    return probabilities


def predict_classes(train, other):
    """Return the original v2 predicted classes."""
    probabilities = predict_probabilities(train, other)

    prevalence = np.bincount(labels(train), minlength=11) / len(train)

    return (probabilities / prevalence**0.15).argmax(axis=1)



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
    "--data-dir",
    type=Path,
    default=Path(__file__).resolve().parents[2],
    help="Folder containing the original Kaggle CSVs",
)
    parser.add_argument(
        "--output", type=Path, help="Destination for the submission CSV"
    )
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Reproduce the 15,000-row holdout score and exit",
    )
    args = parser.parse_args()
    train = pd.read_csv(args.data_dir / "Train.csv", dtype={"id": str})
    if (
        not train.id.is_unique
        or not train.Z.isin(CATEGORIES).all()
        or set(labels(train)) != set(range(11))
    ):
        raise ValueError("Unexpected train IDs, categories, or target classes.")
    if args.validate_only:
        held = np.isin(train.index.to_numpy() // BLOCK_SIZE, [2, 7, 16])
        truth = labels(train.loc[held])
        predicted = predict_classes(
            train.loc[~held], train.loc[held].drop(columns="target")
        )
        print(
            f"Holdout rows: {len(truth):,}  Macro-F1: {f1_score(truth, predicted, average='macro'):.5f}  Accuracy: {accuracy_score(truth, predicted):.5f}"
        )
        return
    test = pd.read_csv(args.data_dir / "test (1).csv", dtype={"id": str})
    sample = pd.read_csv(args.data_dir / "sample_submission (4).csv", dtype={"id": str})
    if (
        list(sample.columns) != ["id", "target"]
        or not test.id.equals(sample.id)
        or not test.id.is_unique
    ):
        raise ValueError(
            "The test IDs or their order differ from the expected submission format."
        )
    if not test.Z.isin(CATEGORIES).all() or set(test.id).intersection(train.id):
        raise ValueError("Unexpected test categories or IDs shared with training data.")
    predicted = predict_classes(train, test)
    result = pd.DataFrame({"id": test.id, "target": predicted})
    path = args.output or args.data_dir / "submission_kagglewars_v2.csv"
    with NamedTemporaryFile(
        dir=path.parent, prefix=".kagglewars-", suffix=".csv", delete=False
    ) as tmp:
        temporary = Path(tmp.name)
    try:
        result.to_csv(temporary, index=False)
        saved = pd.read_csv(temporary, dtype={"id": str})
        if not saved.id.equals(sample.id) or not np.array_equal(
            saved.target, predicted
        ):
            raise ValueError("Verification of the saved submission failed.")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    print(f"Wrote {len(result):,} predictions to {path.resolve()}")


if __name__ == "__main__":
    main()

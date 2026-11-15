"""Baselines b[i,t] for the horizon-curve estimator (paper, Section 4).

B0, B1 and B2 depend only on H_t (B2 also on other persons' data), so they keep the
estimator unbiased. B3 uses outcomes after the window and is valid only if effects
vanish beyond m; it is a sensitivity analysis.
"""
import hashlib

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def _window_sums(Y, m):
    n, T = Y.shape
    obs = ~np.isnan(Y)
    cy = np.concatenate([np.zeros((n, 1)), np.cumsum(np.where(obs, Y, 0.0), 1)], axis=1)
    co = np.concatenate([np.zeros((n, 1)), np.cumsum(obs, 1)], axis=1)
    t = np.arange(T)
    end = np.minimum(T - 1, t + m)
    return cy[:, end + 1] - cy[:, t], co[:, end + 1] - co[:, t], cy[:, -1:], co[:, -1:]


def b0(Y):
    return np.zeros(Y.shape)


def b1(Y, pre=0.0):
    """Mean of the person's observed outcomes before t; `pre` where none are observed."""
    n, T = Y.shape
    obs = ~np.isnan(Y)
    cy = np.cumsum(np.where(obs, Y, 0.0), 1)
    co = np.cumsum(obs, 1)
    b = np.full((n, T), float(pre))
    past_sum, past_cnt = cy[:, :-1], co[:, :-1]
    have = past_cnt > 0
    b[:, 1:][have] = past_sum[have] / past_cnt[have]
    return b


def history_features(Y, A, weekday=None, pre=0.0):
    """H_t-measurable features, shape (n, T, F): running mean, last outcome, t,
    treatments before t, and weekday indicators if weekday (n, T) in 0..6 is given."""
    n, T = Y.shape
    run = b1(Y, pre)
    last = np.full((n, T), np.nan)
    last[:, 1:] = Y[:, :-1]
    last = np.where(np.isnan(last), run, last)
    cum_a = np.zeros((n, T))
    cum_a[:, 1:] = np.cumsum(A, 1)[:, :-1]
    t = np.broadcast_to(np.arange(T, dtype=float), (n, T))
    feats = [run, last, t, cum_a]
    if weekday is not None:
        feats += [(weekday == d).astype(float) for d in range(6)]
    return np.stack(feats, axis=-1)


def person_folds(ids, n_folds=5, seed=20261115):
    """Deterministic, balanced person folds: persons ordered by SHA-256 of "seed:id", then
    assigned round-robin. Depends only on the IDs and the seed, not on row order."""
    ids = [str(i) for i in ids]
    h = [hashlib.sha256(f"{seed}:{i}".encode()).hexdigest() for i in ids]
    fold = np.empty(len(ids), int)
    fold[np.argsort(h, kind="stable")] = np.arange(len(ids)) % n_folds
    return fold


def b2(Y, A, I, m, n_folds=5, seed=0, weekday=None, alpha=1.0, pre=0.0, fold=None):
    """Cross-fitted ridge prediction of the window mean from H_t features.
    Persons are split into folds; each fold is predicted by a model fit on the others,
    using decision points with I = 1 and at least one observed outcome in the window."""
    n, T = Y.shape
    X = history_features(Y, A, weekday, pre)
    wsum, wcnt, _, _ = _window_sums(Y, m)
    target = np.where(wcnt > 0, wsum / np.maximum(wcnt, 1), np.nan)
    if fold is None:
        fold = np.random.default_rng(seed).permutation(n) % n_folds
    b = np.zeros((n, T))
    for f in range(n_folds):
        train, test = fold != f, fold == f
        rows = (I[train] == 1) & ~np.isnan(target[train])
        model = make_pipeline(StandardScaler(), Ridge(alpha=alpha))
        model.fit(X[train][rows], target[train][rows])
        b[test] = model.predict(X[test].reshape(-1, X.shape[-1])).reshape(-1, T)
    return b


def b3(Y, m):
    """Mean of the person's observed outcomes outside [t, t+m]; 0 if there are none."""
    wsum, wcnt, tot, cnt = _window_sums(Y, m)
    out_cnt = cnt - wcnt
    return np.where(out_cnt > 0, (tot - wsum) / np.maximum(out_cnt, 1), 0.0)


def make_baseline(name, Y, A=None, I=None, **kw):
    """Return what the estimator accepts: None, an (n, T) array, or a callable m -> array."""
    if name == "B0":
        return None
    if name == "B1":
        return b1(Y, kw.get("pre", 0.0))
    if name == "B2":
        cache = {}

        def get(m):
            if m not in cache:
                cache[m] = b2(Y, A, I, m, **kw)
            return cache[m]
        return get
    if name == "B3":
        return lambda m: b3(Y, m)
    raise ValueError(name)

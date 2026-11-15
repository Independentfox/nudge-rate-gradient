"""FIN-011: B2 vs dcee under a re-randomized sharp null (HeartSteps distal cross-check).

Outcomes and availability are kept; A_t is redrawn ~ Bernoulli(0.6) at available decisions,
so the true distal gradient is 0 for both estimators. On each draw: score B2 (fixed person
folds, features recomputed from the redrawn A) and the lm-nuisance dcee equivalent (in-sample
OLS, as MRTAnalysis::dcee), and the paired person-bootstrap 95% CI of their difference with the
pre-set convention (B2 contributions resampled; dcee nuisance refitted on every resample).
Also: measurability sensitivity of the B2 running-mean feature (lag 2 instead of 1).
Output: results/rev2/b2_dcee_coverage.json
"""
import time

import numpy as np
import pandas as pd
from common_rev2 import MASTER_SEED, load_config, save
from scipy import stats
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from expF_score import DATA as F_DATA
from pgrad.baselines import person_folds

P = 0.6


def setup(cfg):
    df = pd.read_csv(F_DATA / "decisions.csv")
    ids_order = np.sort(df.id.unique())
    pos = df.id.map({u: k for k, u in enumerate(ids_order)}).to_numpy()
    g = df.groupby("id", sort=False)
    run1 = g.y30.transform(lambda v: v.shift().expanding().mean()).fillna(0.0).to_numpy()
    run2 = g.y30.transform(lambda v: v.shift(2).expanding().mean()).fillna(0.0).to_numpy()
    cum_av = g.avail.transform(lambda v: v.shift().expanding().mean()).fillna(1.0).to_numpy()
    first = np.r_[True, df.id.to_numpy()[1:] != df.id.to_numpy()[:-1]]
    fold = person_folds(ids_order, cfg["n_folds"], cfg["fold_seed"])[pos]
    Xd = np.column_stack([np.ones(len(df)), df.dec, df.prev_log30])
    return dict(df=df, ids_order=ids_order, pos=pos, run1=run1, run2=run2, cum_av=cum_av, first=first,
                fold=fold, Xd=Xd, y=df.Y_dist.to_numpy(), av=df.avail.to_numpy(), n=len(ids_order))


def cum_a_shifted(A, first):
    c = np.cumsum(A) - A                      # sends strictly before t, over the whole array
    start = np.maximum.accumulate(np.where(first, np.arange(len(A)), 0))
    return c - c[start]


def b2_contrib(D, A, cfg, run):
    X = np.column_stack([D["df"].dec, D["df"].prev_log30, run, cum_a_shifted(A, D["first"]), D["cum_av"]])
    b = np.zeros(len(A))
    av = D["av"] == 1
    for f in range(cfg["n_folds"]):
        tr, te = (D["fold"] != f) & av, D["fold"] == f
        model = make_pipeline(StandardScaler(), Ridge(alpha=cfg["ridge_alpha"]))
        model.fit(X[tr], D["y"][tr])
        b[te] = model.predict(X[te])
    s = D["av"] * (A - P) / (P * (1 - P))
    return np.bincount(D["pos"], s * (D["y"] - b), minlength=D["n"])


def dcee_parts(D, A):
    """Per-person sufficient statistics: XtX and Xty by arm, and sum s*y, sum s*X."""
    n, X, y, pos = D["n"], D["Xd"], D["y"], D["pos"]
    s = D["av"] * (A - P) / (P * (1 - P))
    out = {}
    for a in (0, 1):
        w = (A == a).astype(float)
        out[f"XtX{a}"] = np.stack([np.bincount(pos, w * X[:, j] * X[:, k], minlength=n)
                                   for j in range(3) for k in range(3)], 1)
        out[f"Xty{a}"] = np.stack([np.bincount(pos, w * X[:, j] * y, minlength=n) for j in range(3)], 1)
    out["Sy"] = np.bincount(pos, s * y, minlength=n)
    out["SX"] = np.stack([np.bincount(pos, s * X[:, j], minlength=n) for j in range(3)], 1)
    return out


def dcee_from_weights(parts, W):
    """W: (B, n) person resampling counts -> dcee-equivalent V' estimates (B,)."""
    th = []
    for a in (0, 1):
        M = (W @ parts[f"XtX{a}"]).reshape(-1, 3, 3)
        v = W @ parts[f"Xty{a}"]
        th.append(np.linalg.solve(M, v[..., None])[..., 0])
    theta = (1 - P) * th[1] + P * th[0]
    return ((W @ parts["Sy"]) - np.einsum("bj,bj->b", W @ parts["SX"], theta)) / W.sum(1)


def main():
    t0 = time.time()
    cfg = load_config("b2_dcee_coverage")
    D = setup(cfg)
    n = D["n"]
    A_obs = D["df"].A.to_numpy().astype(float)

    # observed data: run-feature measurability sensitivity and dcee reproduction
    obs = {}
    for lab, run in (("run_lag1", D["run1"]), ("run_lag2", D["run2"])):
        g = b2_contrib(D, A_obs, cfg, run)
        obs[lab] = dict(estimate=float(g.mean()), se_t=float(g.std(ddof=1) / np.sqrt(n)))
    obs["dcee_equivalent"] = float(dcee_from_weights(dcee_parts(D, A_obs), np.ones((1, n)))[0])

    rng = np.random.default_rng(np.random.SeedSequence(MASTER_SEED).spawn(cfg["seed_index"] + 1)[cfg["seed_index"]])
    crit = stats.t.ppf(0.975, n - 1)
    rows = []
    for _ in range(cfg["draws"]):
        A = np.where(D["av"] == 1, rng.random(len(A_obs)) < P, 0).astype(float)
        g2 = b2_contrib(D, A, cfg, D["run1"])
        parts = dcee_parts(D, A)
        est_d = dcee_from_weights(parts, np.ones((1, n)))[0]
        W = np.stack([np.bincount(rng.integers(0, n, n), minlength=n) for _ in range(cfg["n_boot"])]).astype(float)
        d_boot = (W @ g2) / n - dcee_from_weights(parts, W)
        lo, hi = np.quantile(d_boot, [0.025, 0.975])
        se2 = g2.std(ddof=1) / np.sqrt(n)
        rows.append(dict(b2=g2.mean(), dcee=est_d, diff=g2.mean() - est_d, lo=lo, hi=hi,
                         b2_covers=abs(g2.mean()) <= crit * se2))
    r = pd.DataFrame(rows)
    cover = float(((r.lo <= 0) & (0 <= r.hi)).mean())
    res = dict(
        observed=obs,
        draws=cfg["draws"], n_boot=cfg["n_boot"], n=n,
        diff_ci_coverage_of_0=cover,
        diff_mean=float(r["diff"].mean()), diff_sd=float(r["diff"].std(ddof=1)),
        diff_mean_mc_se=float(r["diff"].std(ddof=1) / np.sqrt(len(r))),
        b2_mean=float(r.b2.mean()), b2_sd=float(r.b2.std(ddof=1)), b2_t_ci_coverage=float(r.b2_covers.mean()),
        dcee_mean=float(r.dcee.mean()), dcee_sd=float(r.dcee.std(ddof=1)),
        mean_boot_ci_width=float((r.hi - r.lo).mean()),
        rule="coverage < 0.90 -> 'the paired bootstrap under-covers, weak evidence'; >= 0.90 and audit clean -> keep wording")
    print(save("b2_dcee_coverage", cfg, res, t0))


if __name__ == "__main__":
    main()

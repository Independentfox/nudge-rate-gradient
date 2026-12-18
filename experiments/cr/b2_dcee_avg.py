"""Camera-ready: is the B2 - dcee offset in the HeartSteps distal cross-check beyond chance?

Both are valid baselines for the same V'(p), so their difference has mean ~0 under any truth; a
single 5-fold split adds split noise. Averaging B2 over 21 fold splits (repeated cross-fitting)
removes that noise. Reports the averaged difference with a paired person-bootstrap CI and a
re-randomization (sharp-null) p-value for its size.
Output: results/cr/b2_dcee_avg.json
"""
import time

import numpy as np
from common_cr import MASTER_SEED, load_config, save

from b2_dcee_coverage import P, b2_contrib, dcee_from_weights, dcee_parts, setup
from pgrad.baselines import person_folds


def averaged_b2(D, A, cfg, fold_maps):
    g = np.zeros(D["n"])
    for fold in fold_maps:
        D["fold"] = fold
        g += b2_contrib(D, A, cfg, D["run1"])
    return g / len(fold_maps)


def main():
    t0 = time.time()
    cfg = load_config("b2_dcee_avg")
    D = setup(cfg)
    n = D["n"]
    seeds = [cfg["fold_seed"] + k for k in range(cfg["n_fold_seeds"])]
    fold_maps = [person_folds(D["ids_order"], cfg["n_folds"], s)[D["pos"]] for s in seeds]
    A_obs = D["df"].A.to_numpy().astype(float)
    rng = np.random.default_rng(np.random.SeedSequence(MASTER_SEED).spawn(2)[cfg["seed_index"]])

    per_split = []
    for fold in fold_maps:
        D["fold"] = fold
        per_split.append(b2_contrib(D, A_obs, cfg, D["run1"]).mean())
    g = averaged_b2(D, A_obs, cfg, fold_maps)
    parts = dcee_parts(D, A_obs)
    dcee = float(dcee_from_weights(parts, np.ones((1, n)))[0])
    W = np.stack([np.bincount(rng.integers(0, n, n), minlength=n) for _ in range(cfg["n_boot"])]).astype(float)
    d_boot = (W @ g) / n - dcee_from_weights(parts, W)
    diff = float(g.mean() - dcee)
    lo, hi = np.quantile(d_boot, [0.025, 0.975])

    null = []
    for _ in range(cfg["null_draws"]):
        A = np.where(D["av"] == 1, rng.random(len(A_obs)) < P, 0).astype(float)
        null.append(averaged_b2(D, A, cfg, fold_maps).mean() - dcee_from_weights(dcee_parts(D, A), np.ones((1, n)))[0])
    null = np.array(null)
    res = dict(n=n, fold_seeds=seeds,
               b2_averaged=dict(estimate=float(g.mean()), se_t=float(g.std(ddof=1) / np.sqrt(n))),
               b2_single_splits=dict(min=float(min(per_split)), max=float(max(per_split)),
                                     mean=float(np.mean(per_split)), fixed_seed=float(per_split[0])),
               dcee_equivalent=dcee,
               difference=dict(estimate=diff, se_boot=float(d_boot.std(ddof=1)), lo=float(lo), hi=float(hi),
                               ci_excludes_0=bool(not lo <= 0 <= hi),
                               z=float(diff / d_boot.std(ddof=1))),
               null=dict(draws=int(len(null)), mean=float(null.mean()), sd=float(null.std(ddof=1)),
                         p_two_sided=float((np.abs(null) >= abs(diff)).mean())))
    print(save("b2_dcee_avg", cfg, res, t0))


if __name__ == "__main__":
    main()

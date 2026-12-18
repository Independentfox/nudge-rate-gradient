"""Camera-ready: randomization test for the HeartSteps horizon curve, zero-imputed vs drop rule.

The person-level t-interval assumes approximately normal means of n = 37 contributions. Under the
sharp null (A_t redrawn at available decisions, outcomes kept), the studentized randomization
distribution gives an exact test and the actual coverage of the nominal 95% t-interval.
Output: results/cr/hs_randomization.json
"""
import time

import numpy as np
from common_cr import MASTER_SEED, load_config, save
from scipy import stats

from pgrad.baselines import make_baseline
from pgrad.estimator import contribution_matrix
from pgrad.io_heartsteps import load
from pgrad.scores import rate_score


def early_share(S, Y, b, t_cut):
    """Share of the full-horizon estimate contributed by decisions t < t_cut."""
    obs = ~np.isnan(Y)
    tail = np.cumsum(np.where(obs, Y, 0.0)[:, ::-1], 1)[:, ::-1]
    k = np.cumsum(obs[:, ::-1], 1)[:, ::-1]
    term = S * (tail - k * b)
    return float(term[:, :t_cut].sum() / term.sum()), float(term[:, :t_cut].sum() / len(Y))


def tstat(G):
    n = G.shape[0]
    est = G.mean(0)
    return est, G.std(0, ddof=1) / np.sqrt(n)


def main():
    t0 = time.time()
    cfg = load_config("hs_randomization")
    rng = np.random.default_rng(np.random.SeedSequence(MASTER_SEED).spawn(2)[cfg["seed_index"]])
    res = {}
    for out in cfg["outcomes"]:
        I, A, P, Y, _ = load(out)
        n, T = Y.shape
        ms = cfg["windows"] + [T - 1]
        b = make_baseline("B1", Y)
        cols = [(m, 0) for m in ms] + [(T - 1, c) for c in cfg["runin_decisions"]]
        labels = [str(m) for m in ms] + [f"{T - 1}_score_from_{c}" for c in cfg["runin_decisions"]]

        def est_se(Aa):
            S = rate_score(I, Aa, P)
            G = np.column_stack([contribution_matrix(np.where(np.arange(T) >= c, S, 0.0), Y, [m], b)[:, 0]
                                 for m, c in cols])
            return tstat(G)

        est, se = est_se(A)
        t_obs = est / se
        crit = stats.t.ppf(0.975, n - 1)
        t_null, e_null = [], []
        for _ in range(cfg["draws"]):
            Astar = np.where(I == 1, rng.random(I.shape) < P, 0).astype(float)
            e, s = est_se(Astar)
            t_null.append(e / s)
            e_null.append(e)
        t_null, e_null = np.array(t_null), np.array(e_null)
        res[out] = {lab: dict(
            estimate=float(est[j]), se_t=float(se[j]), t=float(t_obs[j]),
            p_t_dist=float(2 * stats.t.sf(abs(t_obs[j]), n - 1)),
            p_randomization_studentized=float((np.abs(t_null[:, j]) >= abs(t_obs[j])).mean()),
            p_randomization_raw=float((np.abs(e_null[:, j]) >= abs(est[j])).mean()),
            null_t_interval_coverage=float((np.abs(t_null[:, j]) <= crit).mean()),
            null_t_quantile_975=float(np.quantile(np.abs(t_null[:, j]), 0.95)),
            null_estimate_sd=float(e_null[:, j].std(ddof=1)),
            null_estimate_mean=float(e_null[:, j].mean())) for j, lab in enumerate(labels)}
        res[out]["n"] = int(n)
        S_obs = rate_score(I, A, P)
        res[out]["full_horizon_share_from_first_decisions"] = {
            str(c): dict(zip(("share", "contribution"), early_share(S_obs, Y, b, c))) for c in cfg["runin_decisions"]}
    res["mc_se_of_p_at_0.05"] = float(np.sqrt(0.05 * 0.95 / cfg["draws"]))
    print(save("hs_randomization", cfg, res, t0))


if __name__ == "__main__":
    main()

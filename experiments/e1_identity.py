"""E1: the score estimator recovers the true horizon curve Gamma(m) and V'(p) in W0-W3.

Truth: lag-effect matrix by forced excursions with common random numbers (exact up to MC),
cross-checked against central finite differences of V(p) at h = 0.02 and 0.01.
Replications: bias, MC SE, 95% CI coverage, and SE calibration for B0, B1, B2.
"""
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from common import checkpoint, child_seeds, load_config
from pgrad.baselines import make_baseline
from pgrad.estimator import person_contributions
from pgrad.results import get_logger, write_results
from pgrad.scores import rate_score
from pgrad.sim import WORLDS, gamma_truth, lag_effects, simulate, true_gradient
from scipy import stats

NAME = "e1_identity"


def windows(cfg, T):
    return [T - 1 if w == "last" else int(w) for w in cfg["windows"]]


def cell(args):
    cfg, world, n, T, seeds = args
    p, wd = cfg["p"], WORLDS[world]
    ms = windows(cfg, T)
    s_lag, s_fd, s_reps = seeds.spawn(3)
    L = lag_effects(p, cfg["truth"]["n_lag"][T], T, s_lag, **wd)
    truth = gamma_truth(L, ms)
    fd = {str(h): float(true_gradient(p, cfg["truth"]["n_fd"][T], T, s_fd, h=h, **wd))
          for h in cfg["truth"]["fd_h"]}
    crit = stats.t.ppf(0.975, n - 1)
    est = {b: np.zeros((cfg["reps"], len(ms))) for b in cfg["baselines"]}
    se = {b: np.zeros((cfg["reps"], len(ms))) for b in cfg["baselines"]}
    for r, ss in enumerate(s_reps.spawn(cfg["reps"])):
        sim_seed, fold_seed = ss.spawn(2)
        I, A, Y = simulate(p, n, T, sim_seed, **wd)
        S = rate_score(I, A, p)
        for b in cfg["baselines"]:
            base = make_baseline(b, Y, A, I, seed=fold_seed) if b == "B2" else make_baseline(b, Y)
            for j, m in enumerate(ms):
                g = person_contributions(S, Y, m, base)
                est[b][r, j], se[b][r, j] = g.mean(), g.std(ddof=1) / np.sqrt(n)
        if (r + 1) % 100 == 0:
            checkpoint(f"{NAME}_{world}_{n}x{T}", dict(done=r + 1))
    out = dict(world=world, n=n, T=T, windows=ms, truth=truth.tolist(), fd=fd,
               lag_matrix_diag0=np.nan_to_num(L[:, 0]).tolist(), by_baseline={})
    R = cfg["reps"]
    for b in cfg["baselines"]:
        e, s = est[b], se[b]
        cover = ((e - crit * s <= truth) & (truth <= e + crit * s)).mean(0)
        out["by_baseline"][b] = dict(
            mean=e.mean(0).tolist(), bias=(e.mean(0) - truth).tolist(),
            mc_se=(e.std(0, ddof=1) / np.sqrt(R)).tolist(),
            bias_z=((e.mean(0) - truth) / (e.std(0, ddof=1) / np.sqrt(R))).tolist(),
            coverage=cover.tolist(), coverage_mc_se=np.sqrt(cover * (1 - cover) / R).tolist(),
            emp_sd=e.std(0, ddof=1).tolist(), mean_se=s.mean(0).tolist())
    return out


def main():
    cfg = load_config(NAME)
    log = get_logger(NAME)
    cells = [(w, n, T) for (n, T) in cfg["sizes"] for w in cfg["worlds"]]
    seeds = child_seeds(cfg["seed"], len(cells))
    with ProcessPoolExecutor(4) as ex:
        res = list(ex.map(cell, [(cfg, w, n, T, s) for (w, n, T), s in zip(cells, seeds)]))
    for r in res:
        log.info("%s n=%d T=%d truth=%s B1 bias_z=%s cover=%s", r["world"], r["n"], r["T"],
                 np.round(r["truth"], 3), np.round(r["by_baseline"]["B1"]["bias_z"], 2),
                 r["by_baseline"]["B1"]["coverage"])
    print(write_results(NAME, cfg, res))


if __name__ == "__main__":
    main()

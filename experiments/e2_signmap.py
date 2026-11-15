"""E2: where the proximal (myopic) term and the total gradient disagree in sign.

Grid over burden kappa and memory lambda in W3 (T = 30, p = 0.6). Truth from the
lag-effect matrix; detectability at the Drink Less size from per-person SDs.
Also checks Proposition 2's two-period example analytically and by simulation.
"""
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from common import child_seeds, load_config
from pgrad.estimator import contribution_matrix
from pgrad.results import write_results
from pgrad.baselines import b1
from pgrad.scores import rate_score
from pgrad.sim import WORLDS, gamma_truth, lag_effects, simulate

NAME = "e2_signmap"


def cell(args):
    cfg, kappa, lam, seed = args
    T, p = cfg["T"], cfg["p"]
    world = dict(WORLDS[cfg["base_world"]], kappa=kappa, lam=lam)
    s1, s2 = seed.spawn(2)
    L = lag_effects(p, cfg["n_truth"], T, s1, **world)
    M, G7, V = gamma_truth(L, [0, 7, T - 1])
    I, A, Y = simulate(p, cfg["n_truth"], T, s2, **world)
    G = contribution_matrix(rate_score(I, A, p), Y, [0, 7, T - 1], b1(Y))
    sd = G.std(0, ddof=1)
    se_trial = sd / np.sqrt(cfg["trial_n"])
    return dict(kappa=kappa, lam=lam, M=M, G7=G7, V=V, sign_reversal=bool(M > 0 > V),
                se_trial=se_trial.tolist(),
                detect_V_negative=bool(V + 1.96 * se_trial[2] < 0),
                detect_M_positive=bool(M - 1.96 * se_trial[0] > 0))


def prop2_example(a=1.0, c=3.0, n=400_000, seed=0):
    rng = np.random.default_rng(seed)
    out = {}
    for p in (0.4, 0.6):
        A = (rng.random((n, 2)) < p).astype(float)
        Y = np.column_stack([a * A[:, 0], a * A[:, 1] - c * A[:, 0]])
        S = (A - p) / (p * (1 - p))
        g0 = (S * Y).sum(1)
        gT = S[:, 0] * Y.sum(1) + S[:, 1] * Y[:, 1]
        out[str(p)] = dict(M=float(g0.mean()), V=float(gT.mean()),
                           analytic_M=2 * a, analytic_V=2 * a - c)
    return out


def main():
    cfg = load_config(NAME)
    grid = [(k, l) for k in cfg["kappa"] for l in cfg["lam"]]
    seeds = child_seeds(cfg["seed"], len(grid))
    with ProcessPoolExecutor(4) as ex:
        res = list(ex.map(cell, [(cfg, k, l, s) for (k, l), s in zip(grid, seeds)]))
    summary = dict(n_cells=len(res), n_reversal=sum(r["sign_reversal"] for r in res),
                   n_reversal_detectable=sum(r["sign_reversal"] and r["detect_V_negative"] and r["detect_M_positive"] for r in res))
    print(write_results(NAME, cfg, dict(grid=res, summary=summary, prop2=prop2_example())))


if __name__ == "__main__":
    main()

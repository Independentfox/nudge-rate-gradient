"""FIN-010: leave-one-person-out influence for the HeartSteps horizon curve (baseline B1).

Gamma_hat(m) is a mean of independent person contributions g_i (B1 uses only the person's own
past), so the jackknife SE equals sd(g)/sqrt(n) exactly; the informative quantities are the
influence of single persons and how many persons carry the estimate.
Output: results/rev2/hs_jackknife.json
"""
import time

import numpy as np
from common_rev2 import load_config, save
from scipy import stats

from pgrad.baselines import make_baseline
from pgrad.estimator import person_contributions
from pgrad.io_heartsteps import load
from pgrad.scores import rate_score


def influence(g):
    n = len(g)
    est = g.mean()
    loo = (g.sum() - g) / (n - 1)
    jk_se = np.sqrt((n - 1) / n * ((loo - loo.mean()) ** 2).sum())
    crit = stats.t.ppf(0.975, n - 1)
    shift = np.abs(est - loo) / abs(est)
    order = np.argsort(-np.sign(est) * g)          # persons pushing the estimate furthest from 0 first
    k_half = None
    for k in range(1, n):
        if abs(np.delete(g, order[:k]).mean()) <= abs(est) / 2 or np.sign(np.delete(g, order[:k]).mean()) != np.sign(est):
            k_half = k
            break
    srt = np.sort(np.abs(g))[::-1]
    return dict(estimate=float(est), se_t=float(g.std(ddof=1) / np.sqrt(n)), jackknife_se=float(jk_se),
                jackknife_ci=[float(est - crit * jk_se), float(est + crit * jk_se)],
                loo_min=float(loo.min()), loo_max=float(loo.max()),
                max_single_person_shift_fraction=float(shift.max()),
                persons_to_halve=k_half, n=int(n),
                top3_abs_share=float(srt[:3].sum() / np.abs(g).sum()),
                skewness=float(stats.skew(g)), excess_kurtosis=float(stats.kurtosis(g)))


def main():
    t0 = time.time()
    cfg = load_config("hs_jackknife")
    res = {}
    for out, label in (("log_steps30", "zero_imputed"), ("log_steps30_na", "drop_rule")):
        I, A, P, Y, _ = load(out)
        S, b = rate_score(I, A, P), make_baseline("B1", Y)
        res[label] = {}
        for m in cfg["windows"] + [Y.shape[1] - 1]:
            res[label][str(m)] = influence(person_contributions(S, Y, m, b))
    print(save("hs_jackknife", cfg, res, t0))


if __name__ == "__main__":
    main()

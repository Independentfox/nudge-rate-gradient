"""Horizon curve Gamma(m): person contributions, estimates, paired carryover, sup-t band.

Y may contain NaN for missing outcomes: window sums run over observed entries and the
window length k counts observed entries only (the primary missing-data rule).
A baseline is either None (B0), an (n, T) array used for every m, or a callable m -> (n, T).
"""
import numpy as np
from scipy import stats


def _baseline_for(baseline, m, shape):
    if baseline is None:
        return np.zeros(shape)
    return baseline(m) if callable(baseline) else baseline


def person_contributions(S, Y, m, baseline=None):
    """g[i] = sum_t S[i,t] * (sum_{u=t}^{min(T-1,t+m)} Y[i,u] - k[i,t] * b[i,t])."""
    n, T = Y.shape
    obs = ~np.isnan(Y)
    cy = np.concatenate([np.zeros((n, 1)), np.cumsum(np.where(obs, Y, 0.0), 1)], axis=1)
    co = np.concatenate([np.zeros((n, 1)), np.cumsum(obs, 1)], axis=1)
    t = np.arange(T)
    end = np.minimum(T - 1, t + m)
    window = cy[:, end + 1] - cy[:, t]
    k = co[:, end + 1] - co[:, t]
    b = _baseline_for(baseline, m, Y.shape)
    return (S * (window - k * b)).sum(1)


def contribution_matrix(S, Y, ms, baseline=None):
    """Columns g[:, j] = person_contributions(..., ms[j], ...)."""
    return np.column_stack([person_contributions(S, Y, m, baseline) for m in ms])


def _summary(g, level):
    n = len(g)
    est, se = g.mean(), g.std(ddof=1) / np.sqrt(n)
    crit = stats.t.ppf(0.5 + level / 2, n - 1)
    return dict(estimate=float(est), se=float(se), lo=float(est - crit * se),
                hi=float(est + crit * se), n=int(n))


def gamma_hat(S, Y, m, baseline=None, level=0.95):
    return dict(m=int(m), **_summary(person_contributions(S, Y, m, baseline), level))


def carryover(S, Y, m, baseline=None, level=0.95):
    """C_m = Gamma(m) - Gamma(0), with a paired (person-level difference) standard error."""
    d = person_contributions(S, Y, m, baseline) - person_contributions(S, Y, 0, baseline)
    return dict(m=int(m), **_summary(d, level))


def sup_t_band(G, n_boot=2000, level=0.95, seed=0, chunk=250):
    """Simultaneous band over the columns of G (persons x windows) by person bootstrap.
    Critical value = level-quantile of max_j |mean*_j - mean_j| / se_j."""
    n = G.shape[0]
    est = G.mean(0)
    se = G.std(0, ddof=1) / np.sqrt(n)
    rng = np.random.default_rng(seed)
    stat = []
    for start in range(0, n_boot, chunk):
        b = min(chunk, n_boot - start)
        counts = rng.multinomial(n, np.full(n, 1.0 / n), size=b)
        stat.append(np.max(np.abs(counts @ G / n - est) / se, axis=1))
    crit = float(np.quantile(np.concatenate(stat), level))
    return dict(estimate=est.tolist(), se=se.tolist(), crit=crit,
                lo=(est - crit * se).tolist(), hi=(est + crit * se).tolist())


def gamma_curve(S, Y, ms, baseline=None, level=0.95, n_boot=2000, seed=0):
    """Pointwise and simultaneous inference for Gamma(m) over a grid of windows."""
    G = contribution_matrix(S, Y, ms, baseline)
    point = [dict(m=int(m), **_summary(G[:, j], level)) for j, m in enumerate(ms)]
    band = sup_t_band(G, n_boot=n_boot, level=level, seed=seed) if n_boot else None
    return dict(ms=[int(m) for m in ms], pointwise=point, band=band)

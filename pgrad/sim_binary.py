"""Binary-outcome world calibrated to Drink Less (revision experiments EXP-A, EXP-B).

Linear-probability model, one decision per day, I = 1, A_t ~ Bernoulli(p):
    pi_it = expit(a_i + c (t - 1)) + A_it (beta0 - beta1 B_it) - kappa B_it - D_it,
    Y_it ~ Bernoulli(clip(pi_it, 0.001, 0.999)),  a_i ~ N(a0, sa^2),
    burden B_{i,t+1} = lam B_it + A_it, B_i1 = 0,
    displacement D_it = delta * sum_{d=1..L} w_d A_{i,t-d},  w_d proportional to rho^(d-1), sum w_d = 1.
Mechanism B (burden): delta = 0, kappa free. Mechanism D (displacement in time): kappa = 0, delta free.

Outcomes do not feed back into later actions, so given (a_i, the action path) the outcome
probabilities are known exactly. Lag effects are therefore computed from probabilities along
common action paths (forced excursions with common random numbers), with no outcome noise.
"""
from dataclasses import asdict, dataclass

import numpy as np

CLIP = (0.001, 0.999)


@dataclass
class Params:
    a0: float
    sa: float
    c: float
    b0: float
    b1: float
    lam: float = 0.9
    kappa: float = 0.0
    delta: float = 0.0
    rho: float = 0.5
    L: int = 14

    def to_dict(self):
        return asdict(self)


def expit(x):
    return 1.0 / (1.0 + np.exp(-x))


def lag_matrices(T, lam, rho, L):
    """(A @ Lb)[:, t] = sum_{s<t} lam^(t-1-s) A_s;  (A @ Wd)[:, t] = sum_{d=1..L} w_d A_{t-d}."""
    s, t = np.arange(T)[:, None], np.arange(T)[None, :]
    d = t - s
    Lb = np.where(d >= 1, float(lam) ** np.clip(d - 1, 0, None), 0.0)
    w = float(rho) ** np.arange(L)
    w = w / w.sum()
    Wd = np.zeros((T, T))
    for k in range(1, L + 1):
        Wd += np.eye(T, k=k) * w[k - 1]
    return Lb, Wd


def raw_prob(A, z, prm, T):
    Lb, Wd = lag_matrices(T, prm.lam, prm.rho, prm.L)
    base = expit(prm.a0 + prm.sa * z[:, None] + prm.c * np.arange(T)[None, :])
    B = A @ Lb
    out = base + A * (prm.b0 - prm.b1 * B) - prm.kappa * B
    if prm.delta:
        out = out - prm.delta * (A @ Wd)
    return out


def prob(A, z, prm, T):
    return np.clip(raw_prob(A, z, prm, T), *CLIP)


def draws(n, T, seed):
    rng = np.random.default_rng(seed)
    return rng.normal(size=n), rng.random((n, T)), rng.random((n, T))


def simulate(prm, n, T, p, seed):
    """I, A, Y (n, T) and the fraction of person-days whose probability was clipped."""
    z, u_a, u_y = draws(n, T, seed)
    A = (u_a < p).astype(float)
    raw = raw_prob(A, z, prm, T)
    pi = np.clip(raw, *CLIP)
    Y = (u_y < pi).astype(float)
    clipped = float(((raw < CLIP[0]) | (raw > CLIP[1])).mean())
    return np.ones((n, T)), A, Y, clipped


def truth(prm, n, T, p, seed, ms):
    """Forced excursions: per person, sum_t sum_{D<=m} [pi_{t+D}(A_t=1) - pi_{t+D}(A_t=0)],
    later actions from the trial policy on common random numbers. Returns Gamma(m) and MC SE."""
    z, u_a, _ = draws(n, T, seed)
    A = (u_a < p).astype(float)
    ms = list(ms)
    G = np.zeros((n, len(ms)))
    for t in range(T):
        A1, A0 = A.copy(), A.copy()
        A1[:, t], A0[:, t] = 1.0, 0.0
        diff = (prob(A1, z, prm, T) - prob(A0, z, prm, T))[:, t:]
        cum = np.cumsum(diff, 1)
        for j, m in enumerate(ms):
            G[:, j] += cum[:, min(m, T - 1 - t)]
    return G.mean(0), G.std(0, ddof=1) / np.sqrt(n)


def finite_difference(prm, n, T, p, h, seed):
    """Central finite difference of V(p) = E[sum_t pi_t] with common random numbers; MC SE."""
    z, u_a, _ = draws(n, T, seed)
    up = prob((u_a < p + h).astype(float), z, prm, T).sum(1)
    dn = prob((u_a < p - h).astype(float), z, prm, T).sum(1)
    d = (up - dn) / (2 * h)
    return float(d.mean()), float(d.std(ddof=1) / np.sqrt(n))


def smooth_moments(prm, n, T, p, seed):
    """Calibration statistics from outcome probabilities (smooth in the parameters):
    mean and day-slope of pi on A = 0 decisions, mean and day-slope of the daily proximal
    difference in means, and the between-person share of variance on A = 0 decisions."""
    z, u_a, _ = draws(n, T, seed)
    A = (u_a < p).astype(float)
    pi = prob(A, z, prm, T)
    return _moments(A, pi, pi_for_icc=pi)


def data_moments(A, Y):
    """The same statistics computed from observed binary outcomes (Drink Less or simulated)."""
    return _moments(A, Y, pi_for_icc=None)


def _moments(A, Y, pi_for_icc=None):
    T = Y.shape[1]
    days = np.arange(1, T + 1)
    m0 = np.array([Y[A[:, j] == 0, j].mean() for j in range(T)])
    m1 = np.array([Y[A[:, j] == 1, j].mean() for j in range(T)])
    eff = m1 - m0
    zero = A == 0
    cnt = zero.sum(1)
    ok = cnt >= 2
    ybar = np.where(zero, Y, 0).sum(1)[ok] / cnt[ok]
    if pi_for_icc is None:
        s2 = np.array([Y[i, zero[i]].var(ddof=1) for i in np.flatnonzero(ok)])
        tau2 = ybar.var(ddof=1) - np.mean(s2 / cnt[ok])
        sig2 = s2.mean()
    else:
        pi = pi_for_icc
        tau2 = ybar.var(ddof=1)
        sig2 = _within_fast(pi, zero, ok).mean()
    return dict(mean_y_a0=float(Y[zero].mean()), slope_y_a0=float(np.polyfit(days, m0, 1)[0]),
                prox_mean=float(eff.mean()), prox_slope=float(np.polyfit(days, eff, 1)[0]),
                icc=float(tau2 / (tau2 + sig2)))


def _within_fast(pi, zero, ok):
    pz = np.where(zero, pi, 0.0)
    cnt = zero.sum(1).astype(float)
    mean = pz.sum(1) / np.maximum(cnt, 1)
    bern = np.where(zero, pi * (1 - pi), 0.0).sum(1) / np.maximum(cnt, 1)
    var = (np.where(zero, (pi - mean[:, None]) ** 2, 0.0).sum(1)) / np.maximum(cnt - 1, 1)
    return (bern + var)[ok]

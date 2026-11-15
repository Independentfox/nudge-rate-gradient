"""Design study: constant-rate MRT, person-level rate arms, within-person rate blocks,
and the hybrid rate-randomised MRT; variance formulas (Proposition 3 and its refinement).

Null-effect outcome model: Y_it = mu_i + eps_it, mu ~ N(0, tau2), eps ~ N(0, sigma2),
with an optional run-in of T0 unrandomised outcomes before the trial.
"""
import numpy as np

from .estimator import person_contributions
from .scores import rate_score


def null_outcomes(n, T, T0, tau2, sigma2, rng):
    mu = rng.normal(0, np.sqrt(tau2), n)
    pre = mu[:, None] + rng.normal(0, np.sqrt(sigma2), (n, T0))
    Y = mu[:, None] + rng.normal(0, np.sqrt(sigma2), (n, T))
    return pre, Y


def runin_b1(pre, Y):
    """Running mean over run-in plus trial outcomes before t (H_t-measurable)."""
    n, T = Y.shape
    T0 = pre.shape[1]
    c = np.concatenate([pre.sum(1, keepdims=True), pre.sum(1, keepdims=True) + np.cumsum(Y, 1)[:, :-1]], axis=1)
    cnt = T0 + np.arange(T)
    b = np.zeros((n, T))
    ok = cnt > 0
    b[:, ok] = c[:, ok] / cnt[ok]
    return b


def window_lengths(T, m):
    t = np.arange(T)
    return np.minimum(T - 1, t + m) - t + 1


def var_formula_prop3(n, T, m, p, sigma2):
    """Proposition 3 (working assumptions): Var(Gamma_hat(m)/T) ~ sigma2 (m+1) / (n T p(1-p))."""
    return sigma2 * (m + 1) / (n * T * p * (1 - p))


def var_formula_exact(n, T, m, p, sigma2, tau2, T0, baseline):
    """Exact null variance of Gamma_hat(m)/T: sum_t E[(W_t - k_t b_t)^2] / (n T^2 p(1-p)),
    W_t the window sum. Baselines: 'oracle' (b = mu), 'B0' (b = 0), 'B1' (running mean
    including T0 run-in outcomes; b = 0 when no past outcome exists)."""
    k = window_lengths(T, m).astype(float)
    t = np.arange(T)
    past = T0 + t
    if baseline == "oracle":
        e = k * sigma2
    elif baseline == "B0":
        e = k * sigma2 + k ** 2 * tau2
    elif baseline == "B1":
        e = np.where(past > 0, k * sigma2 + k ** 2 * sigma2 / np.maximum(past, 1), k * sigma2 + k ** 2 * tau2)
    else:
        raise ValueError(baseline)
    return e.sum() / (n * T ** 2 * p * (1 - p))


def kappa_bar(T, m, T0=None, tau2_over_sigma2=0.0):
    """Average per-decision variance multiplier in eq. (3): T^-1 sum_t k_t (1 + k_t / (T0+t-1)).
    T0 = None means a known baseline (no baseline error). With T0 = 0 the first decision has
    b_1 = 0 and contributes k_1 (1 + k_1 tau2/sigma2)."""
    k = window_lengths(T, m).astype(float)
    if T0 is None:
        return k.mean()
    past = T0 + np.arange(T)
    extra = np.where(past > 0, k / np.maximum(past, 1), k * tau2_over_sigma2)
    return (k * (1 + extra)).mean()


def delta_eff(p, m, T=None, T0=None, tau2_over_sigma2=0.0, arms_heterogeneity=False):
    """Rate-arm separation giving the same variance as micro-randomisation.
    Default: arms whose person effects are removed exactly (Var = sigma2/(n T delta^2)).
    arms_heterogeneity=True: arms without baseline correction (Var = (sigma2/T + tau2)/(n delta^2)).
    Without T: the known-baseline approximation sqrt(p(1-p)/(m+1))."""
    if T is None:
        return float(np.sqrt(p * (1 - p) / (m + 1)))
    kb = kappa_bar(T, m, T0, tau2_over_sigma2)
    factor = (1 + T * tau2_over_sigma2) if arms_heterogeneity else 1.0
    return float(np.sqrt(p * (1 - p) * factor / kb))


def arm_estimate(Y_pos, Y_neg, delta, pre_pos=None, pre_neg=None):
    """(Ybar+ - Ybar-) / (2 delta) per decision; run-in means subtracted when given."""
    a = Y_pos.mean(1) - (pre_pos.mean(1) if pre_pos is not None and pre_pos.shape[1] else 0)
    b = Y_neg.mean(1) - (pre_neg.mean(1) if pre_neg is not None and pre_neg.shape[1] else 0)
    est = (a.mean() - b.mean()) / (2 * delta)
    se = np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b)) / (2 * delta)
    return est, se


def var_formula_arms(n, T, delta, sigma2, tau2, T0):
    """Var of the arm estimator: (sigma2/T + tau2)/(n delta^2) without run-in;
    (sigma2/T + sigma2/T0)/(n delta^2) when run-in means are subtracted."""
    between = tau2 if T0 == 0 else sigma2 / T0
    return (sigma2 / T + between) / (n * delta ** 2)


def block_estimate(Y, rates, block):
    """Within-person block design: slope of block-mean outcome on block rate with
    person fixed effects (demeaned), per decision."""
    n, T = Y.shape
    nb = T // block
    Yb = Y[:, :nb * block].reshape(n, nb, block).mean(2)
    Rb = rates[:, :nb * block].reshape(n, nb, block)[:, :, 0]
    Yd, Rd = Yb - Yb.mean(1, keepdims=True), Rb - Rb.mean(1, keepdims=True)
    den = (Rd ** 2).sum()
    est = (Rd * Yd).sum() / den
    resid = Yd - est * Rd
    u = (Rd * resid).sum(1)
    return est, np.sqrt((u ** 2).sum()) / den


def within_estimate(A, Y, P, m, baseline):
    """Gamma_hat(m)/T from micro-randomisation (rate score at each person's P)."""
    I = np.ones(Y.shape)
    g = person_contributions(rate_score(I, A, P), Y, m, baseline) / Y.shape[1]
    return g.mean(), g.std(ddof=1) / np.sqrt(len(g))


def inverse_variance(est_a, se_a, est_b, se_b):
    w = 1 / se_a ** 2 / (1 / se_a ** 2 + 1 / se_b ** 2)
    return w * est_a + (1 - w) * est_b, 1 / np.sqrt(1 / se_a ** 2 + 1 / se_b ** 2)

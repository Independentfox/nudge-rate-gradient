"""Marginal proximal and lag-D causal excursion effects by centred, weighted regression
(Boruvka et al. 2018), as a cross-check on the horizon curve.

With a constant numerator probability equal to the design probability the WCLS weights
are 1. Lagged effects average over later treatments as assigned by the trial policy.
"""
import numpy as np


def _lagged(Y, D):
    n, T = Y.shape
    out = np.full((n, T), np.nan)
    out[:, :T - D] = Y[:, D:]
    return out


def lag_sum_contributions(I, A, P, Y, D, baseline=None):
    """Per-person sum_t s_t (Y_{t+D} - b_t) over pairs with Y_{t+D} observed.
    Summing over D <= m reproduces person_contributions(..., m, baseline) exactly."""
    from .scores import rate_score
    S = rate_score(I, A, P)
    YD = _lagged(Y, D)
    b = np.zeros(Y.shape) if baseline is None else (baseline(D) if callable(baseline) else baseline)
    term = np.where(np.isnan(YD), 0.0, S * (YD - b))
    return term.sum(1)


def wcls(I, A, P, Y, D=0, controls=None, ptilde=None, small_sample=True):
    """Marginal lag-D excursion effect beta_D on the difference scale.

    Regression over available decisions with Y_{t+D} observed:
        Y_{t+D} ~ controls(H_t)' alpha + (A_t - ptilde) beta,
    weights W_t = (ptilde/P)^A ((1-ptilde)/(1-P))^(1-A). Person-clustered sandwich SE,
    with the Mancl-DeRouen-type correction (Liao et al. 2016) if small_sample.
    Returns beta, se, and the implied availability-weighted sum (beta * sum of E[I_t])."""
    n, T = Y.shape
    P = np.broadcast_to(np.asarray(P, float), (n, T))
    pt = P if ptilde is None else np.broadcast_to(np.asarray(ptilde, float), (n, T))
    YD = _lagged(Y, D)
    use = (I == 1) & ~np.isnan(YD)
    with np.errstate(invalid="ignore", divide="ignore"):
        W = np.where(A == 1, pt / P, (1 - pt) / (1 - P))
    ctrl = [np.ones((n, T))] if controls is None else [np.ones((n, T))] + list(controls)
    X = np.stack(ctrl + [A - pt], axis=-1)
    q = X.shape[-1]
    Xu, Yu, Wu = X[use], YD[use], W[use]
    pid = np.broadcast_to(np.arange(n)[:, None], (n, T))[use]
    bread = (Xu * Wu[:, None]).T @ Xu
    coef = np.linalg.solve(bread, (Xu * Wu[:, None]).T @ Yu)
    resid = Yu - Xu @ coef
    binv = np.linalg.inv(bread)
    meat = np.zeros((q, q))
    if not small_sample:
        U = np.zeros((n, q))
        np.add.at(U, pid, Xu * (Wu * resid)[:, None])
        meat = U.T @ U
    for i in (np.unique(pid) if small_sample else []):
        r = pid == i
        Xi, ei, wi = Xu[r], resid[r], Wu[r]
        if small_sample:
            Hi = (Xi * wi[:, None]) @ binv @ Xi.T
            ei = np.linalg.solve(np.eye(len(ei)) - Hi.T, ei)
        u = (Xi * wi[:, None]).T @ ei
        meat += np.outer(u, u)
    cov = binv @ meat @ binv
    beta, se = coef[-1], np.sqrt(cov[-1, -1])
    avail_total = float(((I == 1) & ~np.isnan(YD)).sum() / n)
    return dict(lag=int(D), beta=float(beta), se=float(se), avail_per_person=avail_total,
                implied_sum=float(beta * avail_total), implied_sum_se=float(se * avail_total))


def wcls_controls(Y, A, T_scale=None):
    """Pre-specified H_t controls for summed lagged WCLS (revision EXP-B), fixed before any
    comparison: [1, t/T, (t/T)^2, running mean of past Y (0 at t = 1), Y_{t-1} (0 at t = 1),
    A_{t-1} (0 at t = 1), sends in the previous 7 decisions]. Missing past Y are skipped."""
    n, T = Y.shape
    T_scale = T if T_scale is None else T_scale
    obs = ~np.isnan(Y)
    y0 = np.where(obs, Y, 0.0)
    cs, cc = np.cumsum(y0, 1), np.cumsum(obs, 1)
    run = np.zeros((n, T))
    run[:, 1:] = np.where(cc[:, :-1] > 0, cs[:, :-1] / np.maximum(cc[:, :-1], 1), 0.0)
    last = np.zeros((n, T))
    last[:, 1:] = y0[:, :-1]
    a_last = np.zeros((n, T))
    a_last[:, 1:] = A[:, :-1]
    ca = np.concatenate([np.zeros((n, 1)), np.cumsum(A, 1)], axis=1)
    t = np.arange(T)
    sends7 = ca[:, t] - ca[:, np.maximum(t - 7, 0)]
    tt = np.broadcast_to((t + 1) / T_scale, (n, T))
    return np.stack([np.ones((n, T)), tt, tt ** 2, run, last, a_last, sends7], axis=-1)


def summed_lagged_wcls(I, A, P, Y, m_max, controls=None, n_boot=0, seed=0, chunk=500):
    """Gamma_W(m) = sum_{D<=m} Nbar_D beta_D for m = 0..m_max, where beta_D is the coefficient
    on (A_t - p_t) in the OLS of Y_{t+D} on [controls(H_t), A_t - p_t] over available decisions
    with t + D <= T and Y_{t+D} observed (weights 1: numerator probability = design probability),
    and Nbar_D = n^-1 sum_i sum_{t: t+D<=T} I_it.  `controls` is an (n, T, q) array or None
    (intercept only). Person bootstrap by multinomial reweighting of per-person normal equations.
    Returns dict(gamma (m_max+1,), boot (n_boot, m_max+1) or None)."""
    n, T = Y.shape
    P = np.broadcast_to(np.asarray(P, float), (n, T))
    Xc = np.ones((n, T, 1)) if controls is None else controls
    q = Xc.shape[-1] + 1
    X = np.concatenate([Xc, ((A - P) * (I == 1))[..., None]], axis=-1)
    XtX = np.zeros((m_max + 1, n, q, q))
    Xty = np.zeros((m_max + 1, n, q))
    Ncnt = np.zeros((m_max + 1, n))
    for D in range(m_max + 1):
        YD = np.full((n, T), np.nan)
        YD[:, :T - D] = Y[:, D:]
        use = (I == 1) & ~np.isnan(YD)
        Xu = X * use[..., None]
        XtX[D] = np.einsum("ntk,ntl->nkl", Xu, X)
        Xty[D] = np.einsum("ntk,nt->nk", Xu, np.where(use, YD, 0.0))
        Ncnt[D] = ((I == 1)[:, :T - D]).sum(1)

    def gam(w):
        """w: (B, n) person weights summing to n."""
        G = np.einsum("bn,dnkl->bdkl", w, XtX)
        g = np.einsum("bn,dnk->bdk", w, Xty)
        beta = (np.linalg.pinv(G, hermitian=True) @ g[..., None])[..., -1, 0]  # controls can be collinear at long lags
        Nbar = w @ Ncnt.T / n
        return np.cumsum(Nbar * beta, axis=1)
    est = gam(np.ones((1, n)))[0]
    boot = None
    if n_boot:
        rng = np.random.default_rng(seed)
        boot = np.concatenate([gam(rng.multinomial(n, np.full(n, 1.0 / n), size=min(chunk, n_boot - s)).astype(float))
                               for s in range(0, n_boot, chunk)])
    return dict(gamma=est, boot=boot)

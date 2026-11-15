"""Simulator worlds W0-W3 (paper, Section 5)."""
import numpy as np

WORLDS = {
    "W0": dict(b0=0.0, b1=0.0, kappa=0.0, lam=0.9, gate=False, trend=0.0),
    "W1": dict(b0=1.0, b1=0.0, kappa=0.0, lam=0.9, gate=False, trend=0.0),
    "W2": dict(b0=1.0, b1=0.25, kappa=0.12, lam=0.9, gate=False, trend=0.0),
    "W3": dict(b0=1.0, b1=0.25, kappa=0.12, lam=0.9, gate=True, trend=0.02),
}

def _draws(n, T, seed):
    rng = np.random.default_rng(seed)
    u_a, u_i, eps = rng.random((n, T)), rng.random((n, T)), rng.normal(size=(n, T))
    mu = rng.normal(0.0, 1.0, size=n)
    return u_a, u_i, eps, mu


def _run(p, d, t0, state, I, A, Y, b0, b1, kappa, lam, gate, trend, force=None, t1=None):
    """Advance the world from decision t0 with state (burden, y_prev), filling I, A, Y
    in place. p is a scalar or an (n, T) array. force = (t, a) sets A_t = a * I_t."""
    u_a, u_i, eps, mu = d
    n, T = u_a.shape
    burden, y_prev = state[0].copy(), state[1].copy()
    for t in range(t0, T if t1 is None else t1):
        avail = 1.0 / (1.0 + np.exp(-(1.5 - 0.5 * burden + 0.4 * y_prev))) if gate else np.ones(n)
        I[:, t] = u_i[:, t] < avail
        pt = p if np.ndim(p) == 0 else p[:, t]
        if force is not None and t == force[0]:
            A[:, t] = I[:, t] * force[1]
        else:
            A[:, t] = I[:, t] * (u_a[:, t] < pt)
        Y[:, t] = mu + trend * t + A[:, t] * (b0 - b1 * burden) - kappa * burden + eps[:, t]
        y_prev = Y[:, t] - mu
        burden = lam * burden + A[:, t]
    return I, A, Y


def _rate_matrix(p, n, T):
    p = np.asarray(p, float)
    if p.ndim == 0:
        return float(p)
    return np.broadcast_to(p[:, None] if p.ndim == 1 else p, (n, T))


def simulate(p, n, T, seed, b0, b1, kappa, lam, gate, trend):
    """Return availability I, action A, outcome Y, each of shape (n, T).
    p is a scalar, a per-person (n,) vector, or an (n, T) array of sending probabilities.
    All randomness is pre-drawn from `seed`, so two calls with the same seed and
    different p share random streams (common random numbers)."""
    d = _draws(n, T, seed)
    I, A, Y = np.zeros((n, T)), np.zeros((n, T)), np.zeros((n, T))
    return _run(_rate_matrix(p, n, T), d, 0, (np.zeros(n), np.zeros(n)), I, A, Y,
                b0, b1, kappa, lam, gate, trend)


def lag_effects(p, n, T, seed, **world):
    """Exact-by-simulation truth L[t, D] = E[I_t * beta_{t,D}] (D = lag), by forcing
    A_t = 1 and A_t = 0 from the same history with common random numbers.
    Gamma(m) = sum over t and D <= m of L[t, D]; V'(p) = Gamma(T - 1)."""
    d = _draws(n, T, seed)
    I, A, Y = np.zeros((n, T)), np.zeros((n, T)), np.zeros((n, T))
    pm = _rate_matrix(p, n, T)
    burden, y_prev = np.zeros(n), np.zeros(n)
    L = np.full((T, T), np.nan)
    mu = d[3]
    bufs = [tuple(np.empty((n, T)) for _ in range(3)) for _ in range(2)]
    for t in range(T):
        for a, (I1, A1, Y1) in zip((1.0, 0.0), bufs):
            _run(pm, d, t, (burden, y_prev), I1, A1, Y1, force=(t, a), **world)
        (I1, _, Y1), (_, _, Y0) = bufs
        diff = (I1[:, t][:, None] * (Y1[:, t:] - Y0[:, t:])).mean(0)
        L[t, :T - t] = diff
        _run(pm, d, t, (burden, y_prev), I, A, Y, t1=t + 1, **world)
        burden = world["lam"] * burden + A[:, t]
        y_prev = Y[:, t] - mu
    return L


def gamma_truth(L, ms):
    """Gamma(m) from the lag-effect matrix L (nan beyond the horizon)."""
    T = L.shape[0]
    return np.array([np.nansum(L[:, :min(m, T - 1) + 1]) for m in ms])


def simulate_content(n, T, seed, K=3, send=0.6, theta=(0.0, 0.3, -0.3), pen=0.5, lam=0.8):
    """Content logs for score tests: when available, send with probability `send`, and
    choose arm k ~ q_t(k) ∝ exp(theta_k - pen * r_{k,t}), where the recency r_{k,t} is an
    exponentially decayed count of past sends of arm k. Availability falls with total
    recency, so opportunities respond to history. Arm 0 is 'none' in the categorical
    family (A = 0 when not sent); its recency r_0 stays 0, so the softmax family can use
    all K arms.
    Returns I, A (arm index, 0 = none), Q (n, T, K) over all arms, R (n, T, K)."""
    rng = np.random.default_rng(seed)
    u_i, u_k = rng.random((n, T)), rng.random((n, T))
    r = np.zeros((n, K))
    I, A = np.zeros((n, T)), np.zeros((n, T), int)
    Q, R = np.zeros((n, T, K)), np.zeros((n, T, K))
    th = np.asarray(theta, float)
    for t in range(T):
        I[:, t] = u_i[:, t] < 1.0 / (1.0 + np.exp(-(1.5 - 0.4 * r[:, 1:].sum(1))))
        w = np.exp(th[1:] - pen * r[:, 1:])
        within = w / w.sum(1, keepdims=True)
        Q[:, t, 0] = 1.0 - send
        Q[:, t, 1:] = send * within
        R[:, t] = r
        cum = np.cumsum(Q[:, t], 1)
        arm = (u_k[:, t][:, None] > cum).sum(1)
        A[:, t] = np.where(I[:, t] == 1, np.minimum(arm, K - 1), 0)
        r = lam * r + np.eye(K)[A[:, t]] * (A[:, t] > 0)[:, None]
    return I, A, Q, R


def true_gradient(p, n, T, seed, h=0.02, **world):
    """Central finite difference of E[sum_t Y_t] in p, with common random numbers."""
    up = simulate(p + h, n, T, seed, **world)[2].sum(1).mean()
    dn = simulate(p - h, n, T, seed, **world)[2].sum(1).mean()
    return (up - dn) / (2 * h)

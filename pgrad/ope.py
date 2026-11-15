"""Incremental-intervention value by trajectory weights (Kennedy 2019), a non-local check.

The incremental policy multiplies the odds of sending by delta when available:
    q_delta = delta p / (delta p + 1 - p).
V(delta) = E[ prod_t w_t(delta) * G ], w_t = q/p if A_t = 1 and (1-q)/(1-p) if A_t = 0 (I_t = 1).
"""
import numpy as np


def incremental_prob(P, delta):
    P = np.asarray(P, float)
    return delta * P / (delta * P + 1.0 - P)


def trajectory_weights(I, A, P, delta):
    n, T = I.shape
    P = np.broadcast_to(np.asarray(P, float), (n, T))
    on = I == 1
    q = np.where(on, incremental_prob(np.where(on, P, 0.5), delta), 0.5)
    Pc = np.where(on, P, 0.5)
    w = np.where(on, np.where(A == 1, q / Pc, (1 - q) / (1 - Pc)), 1.0)
    return np.exp(np.log(w).sum(1))


def incremental_value(I, A, P, Y, delta):
    """Person-level IPW values, their mean and SE."""
    v = trajectory_weights(I, A, P, delta) * np.nansum(Y, 1)
    return dict(delta=float(delta), estimate=float(v.mean()),
                se=float(v.std(ddof=1) / np.sqrt(len(v))))


def incremental_derivative(I, A, P, Y, delta=1.1, p_ref=None):
    """Symmetric finite difference of V in the sending rate:
        [V(delta) - V(1/delta)] / [q(delta) - q(1/delta)],
    with q evaluated at p_ref (the constant design probability). A mean-return control
    variate is subtracted (E[w] = 1); SE from the paired person-level differences."""
    n, T = I.shape
    p = float(np.nanmean(np.where(I == 1, np.broadcast_to(P, (n, T)), np.nan))) if p_ref is None else p_ref
    dq = incremental_prob(p, delta) - incremental_prob(p, 1.0 / delta)
    G = np.nansum(Y, 1)
    dw = trajectory_weights(I, A, P, delta) - trajectory_weights(I, A, P, 1.0 / delta)
    h = dw * (G - G.mean()) / dq
    return dict(delta=float(delta), estimate=float(h.mean()), se=float(h.std(ddof=1) / np.sqrt(n)))

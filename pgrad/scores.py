"""Score functions s_t = d/d(eta) log pi_eta(A_t | H_t) at the logging policy."""
import numpy as np


def rate_score(I, A, P):
    """Binary rate family: A ~ Bernoulli(P) when available (I = 1), A = 0 otherwise.
    P may be a scalar or an array; it is ignored where I = 0, so it may be NaN there."""
    I, A = np.asarray(I, float), np.asarray(A, float)
    P = np.broadcast_to(np.asarray(P, float), I.shape)
    out = np.zeros(I.shape)
    on = I == 1
    out[on] = (A[on] - P[on]) / (P[on] * (1.0 - P[on]))
    return out


def categorical_score(I, A, Q, k):
    """K-arm family: perturb arm k, shrink the other arms in proportion.
    A holds arm indices 0..K-1; Q holds logging probabilities, shape (K,) or (..., K)."""
    I, A = np.asarray(I, float), np.asarray(A)
    q = np.broadcast_to(np.asarray(Q, float), I.shape + (np.shape(Q)[-1],))[..., k]
    out = np.zeros(I.shape)
    on = I == 1
    out[on] = ((A[on] == k) - q[on]) / (q[on] * (1.0 - q[on]))
    return out


def softmax_penalty_score(I, A, Q, R):
    """Recency-penalised softmax pi_gamma(k) ∝ q(k) exp(-gamma r_k) around gamma = 0:
    s = -(r[A] - sum_k q(k) r_k). Q and R have shape (..., K); A holds arm indices."""
    I, A = np.asarray(I, float), np.asarray(A)
    Q, R = np.asarray(Q, float), np.asarray(R, float)
    on = I == 1
    a = np.where(on, A, 0).astype(int)
    r_chosen = np.take_along_axis(R, a[..., None], axis=-1)[..., 0]
    return np.where(on, -(r_chosen - (Q * R).sum(-1)), 0.0)

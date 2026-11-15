"""Test 1: each score family has mean zero given simulated (history-responsive) logs."""
import numpy as np

from pgrad.scores import categorical_score, rate_score, softmax_penalty_score
from pgrad.sim import WORLDS, simulate, simulate_content

N, T = 50_000, 30


def _mean_zero(s):
    tot = s.sum(1)
    return abs(tot.mean()) < 3 * tot.std(ddof=1) / np.sqrt(len(tot))


def test1_rate_score_mean_zero():
    I, A, _ = simulate(0.6, N, T, seed=11, **WORLDS["W3"])
    assert _mean_zero(rate_score(I, A, 0.6))


def test1_categorical_score_mean_zero_every_arm():
    I, A, Q, _ = simulate_content(N, T, seed=12)
    for k in range(Q.shape[-1]):
        assert _mean_zero(categorical_score(I, A, Q, k))


def test1_softmax_penalty_score_mean_zero():
    I, A, Q, R = simulate_content(N, T, seed=13)
    s = softmax_penalty_score(I, A, Q, R)
    assert s.std() > 0.1
    assert _mean_zero(s)


def test_scores_zero_when_unavailable():
    I, A, Q, R = simulate_content(1_000, T, seed=14)
    off = I == 0
    assert np.all(rate_score(I, (A > 0).astype(float), np.where(off, np.nan, 0.6))[off] == 0)
    assert np.all(categorical_score(I, A, Q, 1)[off] == 0)
    assert np.all(softmax_penalty_score(I, A, Q, R)[off] == 0)


def test_categorical_score_is_derivative_of_log_policy():
    q, k, eps = np.array([0.4, 0.3, 0.3]), 1, 1e-6

    def logpi(eta, a):
        pert = np.where(np.arange(3) == k, q + eta, q * (1 - (q[k] + eta)) / (1 - q[k]))
        return np.log(pert[a])

    for a in range(3):
        num = (logpi(eps, a) - logpi(-eps, a)) / (2 * eps)
        assert np.isclose(categorical_score(np.ones(1), np.array([a]), q, k)[0], num, atol=1e-6)

"""Gradient identity: reference values, IPW equivalence, and estimator unit checks."""
import numpy as np
import pytest

from pgrad.baselines import b1
from pgrad.estimator import carryover, gamma_hat, person_contributions
from pgrad.scores import rate_score
from pgrad.sim import WORLDS, simulate, true_gradient

P, T = 0.6, 40
REF = dict(fd=-15.754, total=-16.197, total_se=0.251, myopic=9.246, myopic_se=0.017)


@pytest.mark.slow
def test2_reference_values_w3():
    """Reference run (n = 400,000), reproduced within 2 SE."""
    n = 400_000
    truth = true_gradient(P, n, T, seed=1, **WORLDS["W3"])
    I, A, Y = simulate(P, n, T, seed=2, **WORLDS["W3"])
    S, b = rate_score(I, A, P), b1(Y)
    total, myopic = gamma_hat(S, Y, T - 1, b), gamma_hat(S, Y, 0, b)
    assert abs(truth - REF["fd"]) < 1e-3
    assert abs(total["estimate"] - truth) < 2 * total["se"]
    assert abs(total["estimate"] - REF["total"]) < 2 * REF["total_se"]
    assert abs(myopic["estimate"] - REF["myopic"]) < 2 * REF["myopic_se"]
    assert myopic["lo"] > 0 and total["hi"] < 0


def test_total_gradient_matches_finite_difference_under_gating():
    n = 100_000
    truth = true_gradient(P, n, T, seed=1, **WORLDS["W3"])
    I, A, Y = simulate(P, n, T, seed=2, **WORLDS["W3"])
    S, b = rate_score(I, A, P), b1(Y)
    total = gamma_hat(S, Y, T - 1, b)
    myopic = gamma_hat(S, Y, 0, b)
    assert abs(total["estimate"] - truth) < 3 * total["se"] + 0.6   # 0.6 covers finite-difference noise
    assert myopic["lo"] > 0 and total["hi"] < 0                     # proximal and total disagree in sign


def test3_gamma0_equals_ipw_difference_in_means():
    I, A, Y = simulate(P, 2_000, T, seed=5, **WORLDS["W2"])
    g = person_contributions(rate_score(I, A, P), Y, 0)
    ipw = (I * (A / P - (1 - A) / (1 - P)) * Y).sum(1)
    assert np.allclose(g, ipw, atol=1e-10, rtol=0)
    assert abs(g.mean() - ipw.mean()) < 1e-10


def _loop_contributions(S, Y, m, b):
    n, T = Y.shape
    g = np.zeros(n)
    for t in range(T):
        win = Y[:, t:min(T, t + m + 1)]
        obs = ~np.isnan(win)
        g += S[:, t] * (np.where(obs, win, 0).sum(1) - obs.sum(1) * b[:, t])
    return g


@pytest.mark.parametrize("m", [0, 3, 39])
def test_vectorised_contributions_match_loop_with_missing(m):
    rng = np.random.default_rng(0)
    I, A, Y = simulate(P, 300, T, seed=6, **WORLDS["W3"])
    Y[rng.random(Y.shape) < 0.15] = np.nan
    S, b = rate_score(I, A, P), b1(Y)
    assert np.allclose(person_contributions(S, Y, m, b), _loop_contributions(S, Y, m, b))


def test_carryover_is_paired_difference():
    I, A, Y = simulate(P, 1_000, T, seed=7, **WORLDS["W2"])
    S, b = rate_score(I, A, P), b1(Y)
    c = carryover(S, Y, 7, b)
    assert np.isclose(c["estimate"], gamma_hat(S, Y, 7, b)["estimate"] - gamma_hat(S, Y, 0, b)["estimate"])

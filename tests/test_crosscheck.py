"""Tests 4 and 7: agreement with lagged WCLS effects and with incremental interventions;
and the simulated lag-effect truth against finite differences."""
import numpy as np
import pytest

from pgrad.baselines import b1
from pgrad.estimator import gamma_hat, person_contributions
from pgrad.ope import incremental_derivative
from pgrad.scores import rate_score
from pgrad.sim import WORLDS, gamma_truth, lag_effects, simulate, true_gradient
from pgrad.wcls import lag_sum_contributions, wcls

P = 0.6


@pytest.mark.parametrize("m", [0, 4, 19])
def test4_lag_sums_reproduce_gamma_exactly(m):
    I, A, Y = simulate(P, 2_000, 20, seed=31, **WORLDS["W3"])
    Y[np.random.default_rng(1).random(Y.shape) < 0.1] = np.nan
    b = b1(Y)
    lag_sum = sum(lag_sum_contributions(I, A, P, Y, D, b) for D in range(m + 1))
    assert np.allclose(lag_sum, person_contributions(rate_score(I, A, P), Y, m, b), atol=1e-9)


def test4_wcls_regression_sum_matches_gamma():
    n, T, m = 20_000, 20, 4
    I, A, Y = simulate(P, n, T, seed=32, **WORLDS["W3"])
    g = gamma_hat(rate_score(I, A, P), Y, m, b1(Y))
    reg = [wcls(I, A, P, Y, D, controls=[b1(Y)], small_sample=False) for D in range(m + 1)]
    total = sum(r["implied_sum"] for r in reg)
    assert abs(total - g["estimate"]) < 2 * g["se"], (total, g)


def test_wcls_proximal_equals_gamma0_per_available_decision():
    I, A, Y = simulate(P, 349, 30, seed=33, **WORLDS["W1"])
    r = wcls(I, A, P, Y, 0)
    assert abs(r["beta"] - 1.0) < 3 * r["se"]


@pytest.mark.slow
def test7_incremental_intervention_agrees_with_total_gradient_w2():
    n, T = 200_000, 30
    I, A, Y = simulate(P, n, T, seed=34, **WORLDS["W2"])
    g = gamma_hat(rate_score(I, A, P), Y, T - 1, b1(Y))
    inc = incremental_derivative(I, A, P, Y, delta=1.1, p_ref=P)
    assert abs(inc["estimate"] - g["estimate"]) < 2 * np.hypot(inc["se"], g["se"]), (inc, g)


def test_lag_truth_matches_finite_difference_w3():
    n, T = 50_000, 30
    L = lag_effects(P, n, T, seed=35, **WORLDS["W3"])
    fd = true_gradient(P, n, T, seed=35, **WORLDS["W3"])
    assert abs(gamma_truth(L, [T - 1])[0] - fd) < 0.6
    assert np.isclose(gamma_truth(lag_effects(P, 2_000, T, seed=36, **WORLDS["W1"]), [T - 1])[0], T)

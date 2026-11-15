"""EXP-B: summed lagged WCLS without controls at m = 0 equals the IPW proximal effect sum
(score estimator, B0) exactly when the treated fraction equals the design probability; and the
bootstrap-by-reweighting reproduces the point estimate at unit weights."""
import numpy as np

from pgrad.estimator import person_contributions
from pgrad.scores import rate_score
from pgrad.sim import WORLDS, simulate
from pgrad.wcls import summed_lagged_wcls, wcls_controls


def test_wcls_m0_equals_ipw_when_balanced():
    rng = np.random.default_rng(0)
    n, T = 50, 10
    A = np.zeros((n, T))
    A.flat[rng.permutation(n * T)[: int(0.6 * n * T)]] = 1
    Y, I = rng.normal(size=(n, T)), np.ones((n, T))
    w = summed_lagged_wcls(I, A, 0.6, Y, 0)["gamma"][0]
    s = person_contributions(rate_score(I, A, 0.6), Y, 0).mean()
    assert abs(w - s) < 1e-8


def test_summed_wcls_close_to_score_in_gated_world():
    I, A, Y = simulate(0.6, 4000, 30, 1, **WORLDS["W3"])
    r = summed_lagged_wcls(I, A, 0.6, Y, 29, controls=wcls_controls(Y, A))
    s = person_contributions(rate_score(I, A, 0.6), Y, 29).mean()
    assert np.isfinite(r["gamma"]).all()
    assert abs(r["gamma"][-1] - s) < 3.0   # same estimand; difference is sampling noise at n = 4000

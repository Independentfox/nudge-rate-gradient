"""The exact null-variance law (paper Prop. 3) against simulation, with and without run-in."""
import numpy as np
import pytest

from pgrad import design as D


@pytest.mark.parametrize("T0", [0, 5])
def test_exact_variance_law_b1(T0):
    rng = np.random.default_rng(0)
    n, T, m, p, reps = 300, 20, 19, 0.6, 400
    est = []
    for _ in range(reps):
        pre, Y = D.null_outcomes(n, T, T0, 0.5, 1.0, rng)
        A = (rng.random((n, T)) < p).astype(float)
        est.append(D.within_estimate(A, Y, p, m, D.runin_b1(pre, Y))[0])
    ratio = np.var(est, ddof=1) / D.var_formula_exact(n, T, m, p, 1.0, 0.5, T0, "B1")
    assert 0.8 < ratio < 1.25, ratio


def test_oracle_formula_reduces_to_naive_for_m0():
    assert np.isclose(D.var_formula_exact(100, 30, 0, 0.6, 1.0, 0.5, 0, "oracle"),
                      D.var_formula_prop3(100, 30, 0, 0.6, 1.0))

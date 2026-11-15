"""EXP-C: the general null-variance display of Proposition 3 matches the simulated
person-level variance under AR(1) noise with the B1 baseline (an identity under the null)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "experiments" / "rev"))
from expC_variance_robustness import contrib, design_draw, outcomes, window_sums  # noqa: E402
from pgrad.design import runin_b1  # noqa: E402


def test_general_display_matches_simulated_variance_ar06_b1():
    rng = np.random.default_rng(7)
    N, T, p = 20_000, 12, 0.6
    pre, Y = outcomes(rng, N, T, 0, 0.5, "ar0.6", 0.6, 0.5)
    I, A, S = design_draw(rng, N, T, p, 1.0)
    b = runin_b1(pre, Y)
    for m, (W, k) in window_sums(Y, [0, 4, T - 1]).items():
        g, q = contrib(S, I, W, k, b, p)
        assert abs(q.mean() / g.var(ddof=1) - 1) < 0.10, m

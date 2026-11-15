"""Tests 5, 6 and 8: null coverage, baseline validity, determinism."""
import numpy as np
import pytest

from pgrad.baselines import make_baseline
from pgrad.estimator import gamma_curve, gamma_hat, person_contributions
from pgrad.results import write_results
from pgrad.scores import rate_score
from pgrad.sim import WORLDS, simulate

P = 0.6


@pytest.mark.slow
def test5_null_coverage_w0():
    n, T, reps = 349, 30, 1000
    ms = (0, 7, T - 1)
    hits = np.zeros(len(ms))
    for ss in np.random.SeedSequence(2026).spawn(reps):
        I, A, Y = simulate(P, n, T, seed=ss, **WORLDS["W0"])
        S, b = rate_score(I, A, P), make_baseline("B1", Y)
        for j, m in enumerate(ms):
            r = gamma_hat(S, Y, m, b)
            hits[j] += r["lo"] <= 0.0 <= r["hi"]
    cover = hits / reps
    assert np.all((cover >= 0.93) & (cover <= 0.97)), cover


@pytest.mark.slow
def test6_baseline_validity_w3():
    """B1, B2: paired difference from B0 (always valid) has mean zero.
    B3 at m = 7, shorter than W3's memory (lambda = 0.9), is biased: asserted."""
    n, T, m = 100_000, 40, 7
    I, A, Y = simulate(P, n, T, seed=21, **WORLDS["W3"])
    S = rate_score(I, A, P)
    g0 = person_contributions(S, Y, m, None)
    z = {}
    for name in ("B1", "B2", "B3"):
        d = person_contributions(S, Y, m, make_baseline(name, Y, A, I)) - g0
        z[name] = d.mean() / (d.std(ddof=1) / np.sqrt(n))
    assert abs(z["B1"]) < 3 and abs(z["B2"]) < 3, z
    assert abs(z["B3"]) > 5, z


def test6_baselines_reduce_variance_w3():
    n, T, m = 20_000, 40, 7
    I, A, Y = simulate(P, n, T, seed=22, **WORLDS["W3"])
    S = rate_score(I, A, P)
    se = {k: gamma_hat(S, Y, m, make_baseline(k, Y, A, I))["se"] for k in ("B0", "B1", "B2")}
    assert se["B1"] < se["B0"] and se["B2"] < se["B0"], se


def _run(outdir, seed):
    ss = np.random.SeedSequence(seed)
    sim_seed, boot_seed = ss.spawn(2)
    I, A, Y = simulate(P, 400, 20, seed=sim_seed, **WORLDS["W3"])
    S = rate_score(I, A, P)
    res = gamma_curve(S, Y, [0, 3, 19], make_baseline("B2", Y, A, I), n_boot=200,
                      seed=boot_seed)
    return write_results("det_check", dict(seed=seed, n=400, T=20), res, outdir)


def test8_determinism(tmp_path):
    a = _run(tmp_path / "a", 99).read_bytes()
    b = _run(tmp_path / "b", 99).read_bytes()
    c = _run(tmp_path / "c", 100).read_bytes()
    assert a == b
    assert a != c

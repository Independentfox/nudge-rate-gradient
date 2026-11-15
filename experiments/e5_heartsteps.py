"""E5 (exploratory): horizon curve on HeartSteps V1."""
import numpy as np

from common import load_config
from pgrad.baselines import make_baseline
from pgrad.estimator import carryover, gamma_curve, gamma_hat
from pgrad.io_heartsteps import load
from pgrad.ope import incremental_derivative
from pgrad.results import get_logger, write_results
from pgrad.scores import rate_score
from pgrad.wcls import wcls

NAME = "e5_heartsteps"
P = 0.6


def block(I, A, Y, ms, cfg, seed, baseline="B1"):
    S = rate_score(I, A, P)
    base = make_baseline(baseline, Y, A, I, seed=seed) if baseline == "B2" else make_baseline(baseline, Y)
    cur = gamma_curve(S, Y, ms, base, n_boot=cfg["n_boot"], seed=seed)
    return dict(curve=cur, M=cur["pointwise"][0],
                C={str(m): carryover(S, Y, m, base) for m in cfg["carry_windows"]})


def main():
    cfg = load_config(NAME)
    log = get_logger(NAME)
    ms = list(range(cfg["m_max"] + 1))
    res = {}
    for out in ("log_steps30", "log_steps30_na", "avail", "log_steps30_120"):
        I, A, _, Y, meta = load(out)
        res[out] = block(I, A, Y, ms, cfg, cfg["seed"])
        res[out]["n"], res[out]["missing_rate"] = int(Y.shape[0]), float(np.isnan(Y[meta["observed"]]).mean())
        res[out]["availability_rate"] = float(I[meta["observed"]].mean())
        res[out]["total_full_horizon"] = gamma_hat(rate_score(I, A, P), Y, Y.shape[1] - 1, make_baseline("B1", Y))
        log.info("%s M=%.3f G(25)=%.3f", out, res[out]["M"]["estimate"], res[out]["curve"]["pointwise"][-1]["estimate"])
    I, A, _, Y, meta = load("log_steps30")
    res["B2_log_steps30"] = block(I, A, Y, ms, cfg, cfg["seed"], baseline="B2")
    res["wcls_proximal"] = wcls(I, A, P, np.nan_to_num(Y), 0, controls=[make_baseline("B1", Y)])
    res["incremental"] = incremental_derivative(I, A, P, np.nan_to_num(Y), delta=1.1, p_ref=P)
    res["deviations_sent_while_unavailable"] = meta["n_deviations"]
    # leave-one-person-out range of M and Gamma(25)
    S, b = rate_score(I, A, P), make_baseline("B1", Y)
    from pgrad.estimator import contribution_matrix
    G = contribution_matrix(S, Y, [0, cfg["m_max"]], b)
    n = len(G)
    loo = (G.sum(0) - G) / (n - 1)
    res["leave_one_out"] = dict(M_min=float(loo[:, 0].min()), M_max=float(loo[:, 0].max()),
                                G_min=float(loo[:, 1].min()), G_max=float(loo[:, 1].max()))
    print(write_results(NAME, cfg, res))


if __name__ == "__main__":
    main()

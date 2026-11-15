"""EXP-D (REV-023): HeartSteps treatment-dependent observation of the 30-minute step count.

R_t = 1{30-minute step count observed} on every decision point present in the loader
(study day <= 42, travel excluded; sends while unavailable treated as A = 0, as in the
paper). Gamma_hat(m) for R with B0 and B1, m in {0, 7, 25} decisions, person-level t
(36 df); proximal WCLS on R; observation rates by A and by availability.
"""
import logging
import time

import numpy as np
from scipy import stats

from common_rev import ROOT, load_config, save
from pgrad.baselines import make_baseline
from pgrad.estimator import contribution_matrix
from pgrad.io_heartsteps import load
from pgrad.scores import rate_score
from pgrad.wcls import wcls

NAME = "expD"


def summarize(g):
    n = len(g)
    est, se = float(g.mean()), float(g.std(ddof=1) / np.sqrt(n))
    crit = stats.t.ppf(0.975, n - 1)
    return dict(estimate=est, se=se, lo=est - crit * se, hi=est + crit * se, n=n, df=n - 1,
                p_value=float(2 * stats.t.sf(abs(est / se), n - 1)))


def main():
    t0 = time.time()
    cfg = load_config(NAME)
    logging.basicConfig(filename=ROOT / "logs" / "rev" / f"{NAME}.log", level=logging.INFO, filemode="w",
                        format="%(asctime)s %(message)s")
    I, A, _, Yna, meta = load("log_steps30_na")
    obs = meta["observed"]
    R = np.where(obs, (~np.isnan(Yna)).astype(float), np.nan)
    p = cfg["p"]
    S = rate_score(I, A, p)
    res = dict(n=int(R.shape[0]), T=int(R.shape[1]), n_decisions=int(obs.sum()),
               deviations_sent_while_unavailable_treated_as_A0=meta["n_deviations"])
    res["gamma_R"] = {}
    for b in cfg["baselines"]:
        base = make_baseline(b, R)
        G = contribution_matrix(S, R, cfg["windows"], base)
        res["gamma_R"][b] = {str(m): summarize(G[:, j]) for j, m in enumerate(cfg["windows"])}
        Gd = G[:, 1:] - G[:, [0]]
        res["gamma_R"][b].update({f"C{m}": summarize(Gd[:, j]) for j, m in enumerate(cfg["windows"][1:])})
    res["wcls_R_proximal"] = wcls(I, A, p, R, 0, controls=None)
    avail = (I == 1) & obs
    res["observation_rate"] = dict(
        available_sent=float(R[avail & (A == 1)].mean()),
        available_not_sent=float(R[avail & (A == 0)].mean()),
        unavailable=float(R[obs & (I == 0)].mean()),
        overall=float(np.nanmean(R)),
        n_available_sent=int((avail & (A == 1)).sum()),
        n_available_not_sent=int((avail & (A == 0)).sum()),
        n_unavailable=int((obs & (I == 0)).sum()))
    # person-level paired difference in observation rate (sent - not sent), available decisions
    d = []
    for i in range(R.shape[0]):
        a1, a0 = avail[i] & (A[i] == 1), avail[i] & (A[i] == 0)
        if a1.any() and a0.any():
            d.append(R[i, a1].mean() - R[i, a0].mean())
    res["person_paired_rate_difference"] = summarize(np.array(d))
    res["baselines_used_in_submitted_paper"] = {
        "M, Gamma(25), C_m, curves (log_steps30 zero-imputed, log_steps30_na, avail, log_steps30_120)": "B1 (running mean of the person's past outcomes, 0 before the first)",
        "full-horizon totals HSfull, HSfullNA": "B1",
        "WCLS proximal beta (HSwclsBeta)": "WCLS with intercept and the B1 running mean as control (not a score baseline)",
        "incremental finite difference": "no baseline (trajectory-weight IPW)",
        "B2_log_steps30 (in JSON, not printed in the paper)": "B2 cross-fitted ridge",
        "source": "experiments/e5_heartsteps.py block(..., baseline='B1') and main()"}
    sig = [k for b in res["gamma_R"] for k, v in res["gamma_R"][b].items()
           if not k.startswith("C") and (v["lo"] > 0 or v["hi"] < 0)]
    res["gamma_R_ci_excluding_zero"] = sig
    if sig:
        res["interpretation_rule"] = "some Gamma_hat(m) for R has CI excluding 0"
        res["interpretation"] = ("Suggestions change whether steps are recorded; under this, dropping missing counts "
                                 "is not valid (Section 4), so we report only the zero-imputed analysis and show the "
                                 "drop-rule estimate as a failure case (appendix).")
    else:
        res["interpretation_rule"] = "no Gamma_hat(m) for R has CI excluding 0"
        res["interpretation"] = ("We do not detect treatment-dependent recording; the implausible drop-rule estimate "
                                 "remains unexplained and we do not interpret it.")
    res["zero_imputed_note"] = ("The zero-imputed outcome is a well-defined recorded outcome, so Proposition 1 applies "
                                "to it; its interpretation mixes activity and non-wear.")
    logging.info("gamma_R %s", res["gamma_R"])
    logging.info("wcls %s rates %s", res["wcls_R_proximal"], res["observation_rate"])
    print(save(NAME, cfg, res, t0))


if __name__ == "__main__":
    main()

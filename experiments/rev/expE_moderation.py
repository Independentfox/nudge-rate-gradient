"""EXP-E (REV-025, exploratory): myopic M and Gamma(7) by baseline AUDIT stratum in Drink Less.

x = 1{AUDIT_score >= median} (median over all 349 MRT persons, computed without outcomes).
Per stratum: Gamma_hat(0), Gamma_hat(7) with B1 and person-bootstrap SEs (B = 2,000,
resampling within stratum); difference between strata with bootstrap SE. No tests.
"""
import time

import numpy as np

from common_rev import exp_seed, load_config, save
from pgrad.baselines import make_baseline
from pgrad.estimator import contribution_matrix
from pgrad.io_drinkless import load_mrt
from pgrad.scores import rate_score

NAME = "expE"


def main():
    t0 = time.time()
    cfg = load_config(NAME)
    I, A, P, Y, meta = load_mrt("primary_outcome")
    frame = meta["frame"]
    audit = frame.groupby("ID").AUDIT_score.first().reindex(meta["ids"]).to_numpy(float)
    med = float(np.median(audit))
    x = audit >= med
    G = contribution_matrix(rate_score(I, A, P), Y, cfg["windows"], make_baseline(cfg["baseline"], Y))
    G = np.column_stack([G, G[:, 1] - G[:, 0]])
    labels = ["M", "Gamma7", "C7"]
    rng = np.random.default_rng(exp_seed("expE"))
    boot = {}
    out = dict(audit_median=med, n_high=int(x.sum()), n_low=int((~x).sum()))
    for name, mask in (("high", x), ("low", ~x)):
        g = G[mask]
        idx = rng.integers(0, len(g), size=(cfg["n_boot"], len(g)))
        boot[name] = g[idx].mean(1)
        out[name] = {lab: dict(estimate=float(g[:, j].mean()), se_boot=float(boot[name][:, j].std(ddof=1)),
                               se_t=float(g[:, j].std(ddof=1) / np.sqrt(len(g))))
                     for j, lab in enumerate(labels)}
    diff = boot["high"] - boot["low"]
    out["difference_high_minus_low"] = {
        lab: dict(estimate=out["high"][lab]["estimate"] - out["low"][lab]["estimate"],
                  se_boot=float(diff[:, j].std(ddof=1)),
                  lo_pct=float(np.quantile(diff[:, j], 0.025)), hi_pct=float(np.quantile(diff[:, j], 0.975)))
        for j, lab in enumerate(labels)}
    out["label"] = "exploratory; not in ANALYSIS_PLAN.md; no confirmatory claim"
    out["units"] = "per unit sending probability, summed over the 30 days (as Table 2)"
    print(save(NAME, cfg, out, t0))


if __name__ == "__main__":
    main()

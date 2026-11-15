"""EXP-B (REV-021): summed lagged WCLS (with and without pre-specified controls) versus the
score estimator Gamma_hat(m) with baselines B0/B1/B2, on Drink Less and in simulation.

Usage: expB_estimators.py drinkless   -> results/rev/expB_drinkless.json
       expB_estimators.py sim         -> results/rev/expB_sim.json (needs results/rev/expA_calibrated.json)
"""
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.rev.common_rev import RES_REV, exp_seed, load_config, save  # noqa: E402
from pgrad.baselines import make_baseline  # noqa: E402
from pgrad.estimator import person_contributions  # noqa: E402
from pgrad.io_drinkless import load_mrt  # noqa: E402
from pgrad.scores import rate_score  # noqa: E402
from pgrad.sim import WORLDS, gamma_truth, lag_effects, simulate  # noqa: E402
from pgrad.sim_binary import Params  # noqa: E402
from pgrad.sim_binary import simulate as simulate_binary  # noqa: E402
from pgrad.wcls import summed_lagged_wcls, wcls_controls  # noqa: E402

TARGETS = ("M", "G7", "C7", "V")


def score_estimates(I, A, P, Y, baseline, seed=0):
    T = Y.shape[1]
    S = rate_score(I, A, P)
    base = make_baseline(baseline, Y, A, I, **({"seed": seed} if baseline == "B2" else {}))
    g = {m: person_contributions(S, Y, m, base) for m in (0, 7, T - 1)}
    cols = dict(M=g[0], G7=g[7], C7=g[7] - g[0], V=g[T - 1])
    n = len(g[0])
    return {k: dict(estimate=float(v.mean()), se=float(v.std(ddof=1) / np.sqrt(n))) for k, v in cols.items()}


def wcls_estimates(I, A, P, Y, controls, n_boot, seed):
    T = Y.shape[1]
    X = wcls_controls(Y, A) if controls else None
    r = summed_lagged_wcls(I, A, P, Y, T - 1, controls=X, n_boot=n_boot, seed=seed)
    g, b = r["gamma"], r["boot"]
    pick = dict(M=(g[0], b[:, 0]), G7=(g[7], b[:, 7]), C7=(g[7] - g[0], b[:, 7] - b[:, 0]), V=(g[T - 1], b[:, T - 1]))
    return {k: dict(estimate=float(e), se=float(bb.std(ddof=1))) for k, (e, bb) in pick.items()}


ESTIMATORS = ("score_B0", "score_B1", "score_B2", "wcls_none", "wcls_controls")


def all_estimates(I, A, P, Y, n_boot, seed):
    out = {f"score_{b}": score_estimates(I, A, P, Y, b, seed) for b in ("B0", "B1", "B2")}
    out["wcls_none"] = wcls_estimates(I, A, P, Y, False, n_boot, seed)
    out["wcls_controls"] = wcls_estimates(I, A, P, Y, True, n_boot, seed + 1)
    return out


# ------------------------------------------------------------------ Drink Less
def drinkless(cfg, t0):
    res = {}
    for outcome in cfg["drinkless_outcomes"]:
        I, A, P, Y, _ = load_mrt(outcome)
        res[outcome] = all_estimates(I, A, P, Y, cfg["n_boot_data"], int(exp_seed("expB").generate_state(1)[0]))
    res["decision"] = decision_rule_data(res, cfg)
    res["note"] = "primary test unchanged (score_B1); this table is an estimator comparison added in revision"
    print(save("expB_drinkless", cfg, res, t0))


def decision_rule_data(res, cfg):
    out = {}
    for outcome in cfg["drinkless_outcomes"]:
        r = res[outcome]
        row = {}
        for k in ("C7", "V"):
            se_star = min(r[f"score_{b}"][k]["se"] for b in ("B0", "B1", "B2"))
            se_w = r["wcls_controls"][k]["se"]
            row[k] = dict(se_star=se_star, se_wcls_controls=se_w, ratio=se_w / se_star)
        out[outcome] = row
    return out


# ------------------------------------------------------------------ simulation
def sim_job(args):
    world, rep_seeds, cfg = args
    n, T, p = cfg["n"], cfg["T"], cfg["p"]
    rows = []
    for s in rep_seeds:
        if world["kind"] == "linear":
            I, A, Y = simulate(p, n, T, s, **world["params"])
        else:
            I, A, Y, _ = simulate_binary(Params(**world["params"]), n, T, p, s)
        rows.append(all_estimates(I, A, p, Y, cfg["n_boot_sim"], int(s.generate_state(1)[0])))
    return rows


def summarize(rows, truth, n):
    crit = stats.t.ppf(0.975, n - 1)
    out = {}
    for e in ESTIMATORS:
        out[e] = {}
        for k in TARGETS:
            est = np.array([r[e][k]["estimate"] for r in rows])
            se = np.array([r[e][k]["se"] for r in rows])
            cov = np.abs(est - truth[k]) <= crit * se
            R = len(est)
            out[e][k] = dict(bias=float(est.mean() - truth[k]), bias_over_sd=float((est.mean() - truth[k]) / est.std(ddof=1)),
                             bias_mcse=float(est.std(ddof=1) / np.sqrt(R)), emp_sd=float(est.std(ddof=1)),
                             mean_se=float(se.mean()), coverage=float(cov.mean()),
                             coverage_mcse=float(np.sqrt(cov.mean() * (1 - cov.mean()) / R)))
    return out


def sim(cfg, t0):
    root = exp_seed("expB")
    s_truth, s_reps = root.spawn(2)
    expA = json.loads((RES_REV / "expA_calibrated.json").read_text())["results"]
    worlds = {}
    for w in cfg["linear_worlds"]:
        worlds[w] = dict(kind="linear", params=WORLDS[w])
    for c in expA["cells"]:
        for want in cfg["calibrated_cells"]:
            if c["mechanism"] == want["mechanism"] and c["memory"] == want["memory"] and c["r"] == want["r"] and "params" in c:
                worlds[f"cal_{want['mechanism']}_lam{want['memory']}_r{want['r']}"] = dict(kind="binary", params=c["params"], truth=c["truth"])
    T, p = cfg["T"], cfg["p"]
    truths = {}
    ts = s_truth.spawn(len(worlds))
    for (name, w), s in zip(worlds.items(), ts):
        if w["kind"] == "linear":
            g = gamma_truth(lag_effects(p, cfg["n_truth"], T, s, **w["params"]), [0, 7, T - 1])
            truths[name] = dict(M=float(g[0]), G7=float(g[1]), C7=float(g[1] - g[0]), V=float(g[2]))
        else:
            truths[name] = w["truth"]
    rs = s_reps.spawn(len(worlds))
    jobs, owners = [], []
    for (name, w), s in zip(worlds.items(), rs):
        reps = s.spawn(cfg["reps"])
        for j in range(0, cfg["reps"], cfg["chunk"]):
            jobs.append((w, reps[j:j + cfg["chunk"]], cfg))
            owners.append(name)
    with ProcessPoolExecutor(cfg["processes"]) as ex:
        parts = list(ex.map(sim_job, jobs))
    out = {}
    for name in worlds:
        rows = [r for o, part in zip(owners, parts) if o == name for r in part]
        out[name] = dict(truth=truths[name], summary=summarize(rows, truths[name], cfg["n"]))
    res = dict(worlds=out, decision=decision_rule_sim(out, cfg))
    print(save("expB_sim", cfg, res, t0))


def decision_rule_sim(out, cfg):
    ok = {}
    for name, w in out.items():
        s = w["summary"]["wcls_controls"]
        ok[name] = {k: dict(abs_bias_lt_0p1_sd=abs(s[k]["bias_over_sd"]) < 0.1,
                            coverage_in_93_97=0.93 <= s[k]["coverage"] <= 0.97) for k in TARGETS}
    return ok


if __name__ == "__main__":
    t0 = time.time()
    cfg = load_config("expB")
    {"drinkless": drinkless, "sim": sim}[sys.argv[1]](cfg, t0)

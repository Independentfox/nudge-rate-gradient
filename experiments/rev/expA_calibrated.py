"""EXP-A (REV-020): world specification of E1-E3, and a Drink-Less-calibrated
reversal-detectability experiment (revision plan, section 11).

Part 1 writes results/rev/expA_world_spec.json from the original simulator and configs.
Part 2 calibrates pgrad.sim_binary to descriptive Drink Less targets, then for each
mechanism x memory x carryover ratio r (true C_29 = -r M) estimates bias, coverage and power
of Gamma_hat at n = 349, T = 30 over 1,000 replications with baselines B0, B1, B2.
"""
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import yaml
from scipy import stats
from scipy.optimize import brentq, least_squares

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.rev.common_rev import ROOT, exp_seed, load_config, save  # noqa: E402
from pgrad.baselines import make_baseline  # noqa: E402
from pgrad.estimator import person_contributions  # noqa: E402
from pgrad.io_drinkless import load_mrt  # noqa: E402
from pgrad.scores import rate_score  # noqa: E402
from pgrad.sim import WORLDS  # noqa: E402
from pgrad.sim_binary import (Params, data_moments, finite_difference, simulate,  # noqa: E402
                              smooth_moments, truth)

NAME = "expA_calibrated"
KEYS = ["mean_y_a0", "slope_y_a0", "prox_mean", "prox_slope", "icc"]
TARGETS = ["M", "G7", "C7", "V"]


# ------------------------------------------------------------------ part 1
def world_spec():
    cfg = {k: yaml.safe_load((ROOT / "configs" / f"{k}.yaml").read_text())
           for k in ("e1_identity", "e2_signmap", "e3_design")}
    common = dict(
        outcome="Y_t = mu_i + trend*(t-1) + A_t*(beta0 - beta1*B_t) - kappa*B_t + eps_t",
        person_intercept="mu_i ~ N(0, 1)  (tau^2 = 1)",
        noise="eps_t ~ N(0, 1) iid  (sigma^2 = 1)",
        burden="B_{t+1} = lam*B_t + A_t, B_1 = 0",
        gating_W3="I_t ~ Bernoulli(expit(1.5 - 0.5*B_t + 0.4*(Y_{t-1} - mu_i))), Y_0 - mu = 0; ungated worlds: I_t = 1",
        action="A_t = I_t * Bernoulli(p), p = 0.6",
        truth="forced excursions with common random numbers (pgrad.sim.lag_effects); central finite difference of V(p) at h = 0.02 as a check",
        reason="chosen for illustration in the planning documents (W0 null; W1 proximal effect only; W2 habituation + burden; W3 = W2 + outcome-gated availability + time trend); no further justification was recorded",
    )
    worlds = {w: dict(beta0=v["b0"], beta1=v["b1"], kappa=v["kappa"], lam=v["lam"], gated=v["gate"],
                      trend=v["trend"]) for w, v in WORLDS.items()}
    e1 = cfg["e1_identity"]
    e2 = cfg["e2_signmap"]
    e3 = cfg["e3_design"]
    return dict(
        common=common, worlds=worlds,
        E1=dict(sizes=e1["sizes"], reps=e1["reps"], baselines=e1["baselines"], windows=e1["windows"],
                p=e1["p"], seed=e1["seed"], truth_persons=e1["truth"]),
        E2=dict(base_world=e2["base_world"], kappa=e2["kappa"], lam=e2["lam"], T=e2["T"], p=e2["p"],
                truth_persons=e2["n_truth"], trial_n=e2["trial_n"], seed=e2["seed"],
                note="other parameters as in the base world; detectability uses the per-person SD from n_truth simulated persons scaled to trial_n"),
        E3=dict(model="null: Y = mu_i + eps, mu ~ N(0, tau2), eps ~ N(0, sigma2) iid; run-in outcomes from the same model",
                sigma2=e3["sigma2"], tau2=e3["tau2"], sizes=e3["sizes"], reps=e3["reps"], runin_frac=e3["runin_frac"],
                windows=e3["windows"], deltas=e3["deltas"], hybrid_delta=e3["hybrid_delta"], p=e3["p"], seed=e3["seed"]),
    )


# ------------------------------------------------------------------ part 2
def targets_from_data():
    _, A, _, Y, _ = load_mrt()
    return data_moments(A, Y)


def calibrate(tgt, lam, cfg, seed):
    def res(x):
        m = smooth_moments(Params(*x, lam=lam), cfg["n_calib"], cfg["T"], cfg["p"], seed)
        return [(m[k] - tgt[k]) / abs(tgt[k]) for k in KEYS]
    r = least_squares(res, cfg["calib_start"], bounds=(cfg["calib_lower"], cfg["calib_upper"]),
                      x_scale=cfg["calib_xscale"])
    return Params(*r.x, lam=lam)


def solve_cell(base, mech, r, cfg, seed):
    """Choose kappa (mechanism B) or delta (D) so that true C_29 = -r * M."""
    def with_x(x):
        return Params(**dict(base.to_dict(), **({"kappa": x} if mech == "B" else {"delta": x})))

    def crit(x):
        g, _ = truth(with_x(x), cfg["n_solve"], cfg["T"], cfg["p"], seed, [0, cfg["T"] - 1])
        return (g[1] - g[0]) + r * g[0]
    grid = np.linspace(*cfg["search"][mech], cfg["search_points"])
    vals = np.array([crit(x) for x in grid])
    sign = np.flatnonzero(np.sign(vals[:-1]) * np.sign(vals[1:]) <= 0)
    if len(sign) == 0:
        g, _ = truth(with_x(grid[np.argmax(-vals)]), cfg["n_solve"], cfg["T"], cfg["p"], seed, [0, cfg["T"] - 1])
        return None, dict(reachable=False, max_r=float(-(g[1] - g[0]) / g[0]), grid=[float(grid[0]), float(grid[-1])])
    j = sign[0]
    x = brentq(crit, grid[j], grid[j + 1], xtol=1e-7)
    return with_x(x), dict(reachable=True, x=float(x))


def replicate(prm, cfg, seed):
    """1,000 replications of the trial: estimates and SEs of M, Gamma(7), C7, Gamma(29) per baseline."""
    n, T, p, R, chunk = cfg["n_trial"], cfg["T"], cfg["p"], cfg["reps"], cfg["rep_chunk"]
    ms = [0, 7, T - 1]
    out = {b: {k: dict(est=[], se=[]) for k in TARGETS} for b in cfg["baselines"]}
    clipped = []
    for s in seed.spawn(R // chunk):
        I, A, Y, cl = simulate(prm, n * chunk, T, p, s)
        clipped.append(cl)
        S = rate_score(I, A, p)
        for b in cfg["baselines"]:
            if b == "B2":
                G = np.zeros((n * chunk, 3))
                for r in range(chunk):
                    sl = slice(r * n, (r + 1) * n)
                    base = make_baseline("B2", Y[sl], A[sl], I[sl], seed=int(s.generate_state(1)[0]) + r)
                    G[sl] = np.column_stack([person_contributions(S[sl], Y[sl], m, base) for m in ms])
            else:
                base = make_baseline(b, Y)
                G = np.column_stack([person_contributions(S, Y, m, base) for m in ms])
            G = G.reshape(chunk, n, 3)
            cols = dict(M=G[..., 0], G7=G[..., 1], C7=G[..., 1] - G[..., 0], V=G[..., 2])
            for k, g in cols.items():
                out[b][k]["est"] += g.mean(1).tolist()
                out[b][k]["se"] += (g.std(1, ddof=1) / np.sqrt(n)).tolist()
    return out, float(np.mean(clipped))


def metrics(rep, tru, cfg, dl_c7_lo):
    n = cfg["n_trial"]
    t2, t1 = stats.t.ppf(0.975, n - 1), stats.t.ppf(0.95, n - 1)
    z = stats.norm.ppf(0.95) + stats.norm.ppf(0.80)
    res = {}
    for b, d in rep.items():
        e = {k: np.array(v["est"]) for k, v in ((k, d[k]) for k in TARGETS)}
        s = {k: np.array(d[k]["se"]) for k in TARGETS}
        R = len(e["M"])
        row = {}
        for k in TARGETS:
            cover = np.abs(e[k] - tru[k]) <= t2 * s[k]
            row[k] = dict(bias=float(e[k].mean() - tru[k]), bias_mcse=float(e[k].std(ddof=1) / np.sqrt(R)),
                          emp_sd=float(e[k].std(ddof=1)), mean_se=float(s[k].mean()),
                          coverage=float(cover.mean()), coverage_mcse=float(np.sqrt(cover.mean() * (1 - cover.mean()) / R)))
        rej_c7 = np.abs(e["C7"] / s["C7"]) > t2
        rej_v = e["V"] + t1 * s["V"] < 0
        mis7 = e["G7"] - t2 * s["G7"] > 0
        prop = lambda x: dict(rate=float(x.mean()), mcse=float(np.sqrt(x.mean() * (1 - x.mean()) / R)))  # noqa: E731
        row["power_C7_two_sided"] = prop(rej_c7)
        row["power_V_negative_one_sided"] = prop(rej_v)
        row["prob_G7_ci_above_zero"] = prop(mis7)
        row["n80_V_negative"] = (float(n * (z * row["V"]["emp_sd"] / abs(tru["V"])) ** 2) if tru["V"] < 0 else None)
        res[b] = row
    return res


def run_cell(args):
    mech, memory, r, base, cfg, seeds_, dl_c7_lo = args
    s_solve, s_truth, s_fd, s_rep = seeds_
    t0 = time.time()
    prm, solve = solve_cell(base, mech, r, cfg, s_solve)
    cell = dict(mechanism=mech, memory=memory, r=r, solve=solve)
    if prm is None:
        return cell
    T = cfg["T"]
    g, se = truth(prm, cfg["n_truth"], T, cfg["p"], s_truth, [0, 7, T - 1])
    fd, fd_se = finite_difference(prm, cfg["n_fd"], T, cfg["p"], cfg["fd_h"], s_fd)
    tru = dict(M=float(g[0]), G7=float(g[1]), C7=float(g[1] - g[0]), V=float(g[2]))
    rep, clipped = replicate(prm, cfg, s_rep)
    cell.update(params=prm.to_dict(), truth=tru, truth_mcse=dict(M=float(se[0]), G7=float(se[1]), V=float(se[2])),
                fd=dict(estimate=fd, mcse=fd_se, z_vs_truth=float((fd - tru["V"]) / np.hypot(fd_se, se[2])),
                        within_3_mcse=bool(abs(fd - tru["V"]) <= 3 * np.hypot(fd_se, se[2]))),
                reversal=bool(tru["M"] > 0 > tru["V"]), clipped_fraction=clipped,
                excluded_by_drinkless_7day=bool(tru["C7"] < dl_c7_lo),
                results=metrics(rep, tru, cfg, dl_c7_lo), seconds=round(time.time() - t0, 1))
    return cell


def main():
    t_start = time.time()
    cfg = load_config("expA")
    root = exp_seed("expA")
    s_calib, s_cells = root.spawn(2)
    spec = world_spec()
    save("expA_world_spec", dict(source="configs/e1_identity.yaml, e2_signmap.yaml, e3_design.yaml; pgrad/sim.py"),
         spec, t_start)

    tgt = targets_from_data()
    calib = {}
    for lam in sorted(set(cfg["lam"]) | {cfg["lam_for_D"]}):
        prm = calibrate(tgt, lam, cfg, s_calib)
        _, A, Y, cl = simulate(prm, cfg["n_calib"], cfg["T"], cfg["p"], s_calib.spawn(1)[0])
        ach = data_moments(A, Y)
        ok = {k: bool(abs(ach[k] - tgt[k]) <= max(0.10 * abs(tgt[k]), 0.005)) for k in KEYS}
        calib[str(lam)] = dict(params=prm.to_dict(), achieved_binary=ach, achieved_smooth=smooth_moments(prm, cfg["n_calib"], cfg["T"], cfg["p"], s_calib),
                               within_tolerance=ok, all_within=all(ok.values()), clipped_fraction=cl)
    dl = json.loads((ROOT / "results" / "e4_drinkless.json").read_text())["results"]["primary"]["C7"]
    dl_c7_lo = dl["lo"]

    jobs = []
    for mech, mems in (("B", cfg["lam"]), ("D", cfg["rho"])):
        for mem in mems:
            for r in cfg["r"]:
                lam = mem if mech == "B" else cfg["lam_for_D"]
                base = Params(**calib[str(lam)]["params"])
                if mech == "D":
                    base = Params(**dict(base.to_dict(), rho=mem, L=cfg["L"]))
                jobs.append((mech, mem, r, base))
    cell_seeds = s_cells.spawn(len(jobs))
    args = [(m, mem, r, base, cfg, cs.spawn(4), dl_c7_lo) for (m, mem, r, base), cs in zip(jobs, cell_seeds)]
    with ProcessPoolExecutor(cfg["processes"]) as ex:
        cells = list(ex.map(run_cell, args))
    results = dict(targets=tgt, calibration=calib, drinkless_C7=dl, cells=cells,
                   seed_order="SeedSequence(20261115).spawn(6)[0] -> spawn(2) = [calibration, cells]; cells -> spawn(len(cells)) in job order (mechanism B over lam then r; D over rho then r); each cell -> spawn(4) = [solve, truth, fd, replications]")
    print(save(NAME, cfg, results, t_start))


if __name__ == "__main__":
    main()

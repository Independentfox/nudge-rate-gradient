"""EXP-C (REV-022): robustness of the null-variance law, cost of a run-in, coverage.

Sharp null: Y_it = mu_i + e_it (+ slope_i * t), mu_i ~ N(0, tau2), stationary noise
variance sigma2 = 1, iid / AR(1) / iid plus person-specific linear drift. Treatment and
availability have no effect on outcomes. For each cell and window m:

  (a) simulated Var(Gamma_hat(m)/T): across the replicate means, and pooled over all
      simulated persons as Var(g_i)/(n T^2) (persons are iid for B0/B1 baselines);
  (b) the general display of Proposition 3 on the same paths:
      mean_i sum_t I_t (W_t - k_t b_t)^2 / (p(1-p)), divided by n T^2;
  (c) the closed form (3) (pgrad.design.var_formula_exact) with sigma2 = the average
      within-person sample variance of the trial outcomes, times P(I = 1);
  (d) eq. (2) (pgrad.design.var_formula_prop3) with sigma2 = 1;
  (e) coverage of the 95% person-level t interval for the true value 0.

Run-in cost: B1 with T0 in {0, T/8, T/4, T/2, T} pre-trial outcomes continuing the same
process; F = V(0)/V(T0), R = (T + T0)/T person-time, net benefit F/R.
"""
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common_rev import ROOT, exp_seed, load_config, save  # noqa: E402

from pgrad.baselines import b2  # noqa: E402
from pgrad.design import runin_b1, var_formula_exact, var_formula_prop3  # noqa: E402

NAME = "expC"
LOG = ROOT / "logs" / "rev" / "expC.log"


# ------------------------------------------------------------------ simulation pieces
def noise(rng, N, L, kind, phi):
    z = rng.normal(size=(N, L))
    if kind in ("iid", "drift"):
        return z
    e = np.empty((N, L))
    e[:, 0] = z[:, 0]
    c = np.sqrt(1 - phi ** 2)
    for t in range(1, L):
        e[:, t] = phi * e[:, t - 1] + c * z[:, t]
    return e


def outcomes(rng, N, T, Tpre, tau2, kind, phi, drift_sd):
    """(pre (N, Tpre), Y (N, T)): pre-trial outcomes immediately precede the trial."""
    L = Tpre + T
    mu = rng.normal(0.0, np.sqrt(tau2), N)
    Yall = mu[:, None] + noise(rng, N, L, kind, phi)
    if kind == "drift":
        slope = rng.normal(0.0, drift_sd / (T - 1), N)
        Yall += slope[:, None] * np.arange(-Tpre, T, dtype=float)[None, :]
    return Yall[:, :Tpre], Yall[:, Tpre:]


def window_sums(Y, ms):
    N, T = Y.shape
    cy = np.concatenate([np.zeros((N, 1)), np.cumsum(Y, 1)], axis=1)
    t = np.arange(T)
    out = {}
    for m in ms:
        end = np.minimum(T - 1, t + m)
        out[m] = (cy[:, end + 1] - cy[:, t], (end - t + 1).astype(float))
    return out


def contrib(S, I, W, k, b, p):
    X = W - k[None, :] * b
    return (S * X).sum(1), (I * X ** 2).sum(1) / (p * (1 - p))


def design_draw(rng, N, T, p, avail):
    I = np.ones((N, T)) if avail >= 1 else (rng.random((N, T)) < avail).astype(float)
    A = I * (rng.random((N, T)) < p)
    S = I * (A - p) / (p * (1 - p))
    return I, A, S


# ------------------------------------------------------------------ one cell
def windows_for(T, cfg):
    main = sorted({m if m != "last" else T - 1 for m in cfg["windows"]} & set(range(T)))
    extra = {T - 1} | ({7} if T > 7 else set())
    return main, sorted(set(main) | extra)


def runin_list(T, cfg):
    return sorted({int(round(f * T)) for f in cfg["runin_cost"]["T0_fracs"]})


class Acc:
    """Accumulates pooled person moments, replicate means/SDs and the Prop-3 display."""

    def __init__(self, R):
        self.sg = self.sg2 = self.sq = 0.0
        self.N = 0
        self.rep_mean, self.rep_sd = np.full(R, np.nan), np.full(R, np.nan)

    def add(self, g, q, r0, n):
        self.sg += g.sum(); self.sg2 += (g ** 2).sum(); self.sq += q.sum(); self.N += len(g)
        G = g.reshape(-1, n)
        self.rep_mean[r0:r0 + len(G)] = G.mean(1)
        self.rep_sd[r0:r0 + len(G)] = G.std(1, ddof=1)


def summarize(acc, n, T, p, tcrit, c=None, d=None, pooled_valid=True):
    R = np.isfinite(acc.rep_mean).sum()
    var_g = (acc.sg2 - acc.sg ** 2 / acc.N) / (acc.N - 1)
    a_pool = var_g / (n * T ** 2)
    a_rep = float(np.nanvar(acc.rep_mean / T, ddof=1))
    b = acc.sq / acc.N / (n * T ** 2)
    cover = np.abs(acc.rep_mean) <= tcrit * acc.rep_sd / np.sqrt(n)
    cov = float(cover[np.isfinite(acc.rep_mean)].mean())
    a = a_pool if pooled_valid else a_rep
    out = dict(a_rep=a_rep, a_pool=float(a_pool), b=float(b), reps=int(R),
               b_over_a_pool=float(b / a_pool), b_over_a_rep=float(b / a_rep),
               b_over_a_rep_mcse=float(np.sqrt(2 / (R - 1)) * b / a_rep),
               coverage=cov, coverage_mcse=float(np.sqrt(cov * (1 - cov) / R)),
               a_used="pooled" if pooled_valid else "across_replicates")
    if c is not None:
        out.update(c=float(c), a_over_c=float(a / c))
    if d is not None:
        out.update(d=float(d), a_over_d=float(a / d))
    return out


def run_cell(args):
    cfg, cell, ss = args
    t0 = time.time()
    n, T, tau2, kind, avail = cell["n"], cell["T"], cell["tau2"], cell["noise"], cell["avail"]
    p, phi = cfg["p"], cfg["ar_phi"].get(kind, 0.0)
    R, R2, chunk = cfg["reps"], cfg["b2_reps"], cfg["chunk_reps"]
    main, ms = windows_for(T, cfg)
    T0s = runin_list(T, cfg)
    T0_main = int(round(cfg["runin_frac"] * T))
    tcrit = stats.t.ppf(0.975, n - 1)
    n_chunks = -(-R // chunk)
    kids = ss.spawn(n_chunks + 1)
    bases = ["B0"] + [f"B1_T0={x}" for x in T0s]
    acc = {(bn, m): Acc(R) for bn in bases for m in ms}
    s2_sum, s2_N = 0.0, 0
    for c_i in range(n_chunks):
        rng = np.random.default_rng(kids[c_i])
        r0 = c_i * chunk
        Rc = min(chunk, R - r0)
        N = Rc * n
        pre, Y = outcomes(rng, N, T, max(T0s), tau2, kind, phi, cfg["drift_total_sd"])
        I, A, S = design_draw(rng, N, T, p, avail)
        s2_sum += Y.var(1, ddof=1).sum(); s2_N += N
        Ws = window_sums(Y, ms)
        blist = {"B0": np.zeros((N, T))}
        for x in T0s:
            blist[f"B1_T0={x}"] = runin_b1(pre[:, pre.shape[1] - x:], Y)
        for bn, b in blist.items():
            for m in ms:
                g, q = contrib(S, I, *Ws[m], b, p)
                acc[(bn, m)].add(g, q, r0, n)
    sigma2_hat = s2_sum / s2_N
    # B2 (cross-fitted across persons): one replication = one trial of n persons
    rng = np.random.default_rng(kids[-1])
    accb2 = {m: Acc(R2) for m in ms}
    for r in range(R2):
        _, Y = outcomes(rng, n, T, 0, tau2, kind, phi, cfg["drift_total_sd"])
        I, A, S = design_draw(rng, n, T, p, avail)
        Ws = window_sums(Y, ms)
        fold_seed = int(rng.integers(2 ** 31))
        for m in ms:
            b = b2(Y, A, I, m, seed=fold_seed)
            g, q = contrib(S, I, *Ws[m], b, p)
            accb2[m].add(g, q, r, n)
    res = dict(cell, sigma2_hat=float(sigma2_hat), windows=main, runin_T0s=T0s, T0_main=T0_main,
               baselines={}, runin_cost={})
    for m in ms:
        d = var_formula_prop3(n, T, m, p, cfg["sigma2"])
        cB0 = avail * var_formula_exact(n, T, m, p, sigma2_hat, tau2, 0, "B0")
        res["baselines"].setdefault("B0", {})[str(m)] = summarize(acc[("B0", m)], n, T, p, tcrit, cB0, d)
        cB1 = avail * var_formula_exact(n, T, m, p, sigma2_hat, tau2, 0, "B1")
        res["baselines"].setdefault("B1", {})[str(m)] = summarize(acc[("B1_T0=0", m)], n, T, p, tcrit, cB1, d)
        cR = avail * var_formula_exact(n, T, m, p, sigma2_hat, tau2, T0_main, "B1")
        res["baselines"].setdefault("B1_runin", {})[str(m)] = summarize(
            acc[(f"B1_T0={T0_main}", m)], n, T, p, tcrit, cR, d)
        res["baselines"].setdefault("B2", {})[str(m)] = summarize(accb2[m], n, T, p, tcrit, None, d,
                                                                   pooled_valid=False)
        for x in T0s:
            s = summarize(acc[(f"B1_T0={x}", m)], n, T, p, tcrit)
            res["runin_identity"] = res.get("runin_identity", []) + [dict(m=m, T0=x, b_over_a_pool=s["b_over_a_pool"])]
    for m in sorted({T - 1} | ({7} if T > 7 else set())):
        V = {x: summarize(acc[(f"B1_T0={x}", m)], n, T, p, tcrit)["a_pool"] for x in T0s}
        Vf = {x: avail * var_formula_exact(n, T, m, p, 1.0, tau2, x, "B1") for x in T0s}
        rows = []
        for x in T0s:
            F, Rt = V[T0s[0]] / V[x], (T + x) / T
            rows.append(dict(T0=x, V_sim=V[x], V_formula_iid=Vf[x], F=F, R=Rt, net=F / Rt,
                             F_formula_iid=Vf[T0s[0]] / Vf[x], net_formula_iid=Vf[T0s[0]] / Vf[x] / Rt))
        best = max(rows, key=lambda r: r["net"])
        res["runin_cost"][str(m)] = dict(rows=rows, best_T0=best["T0"], best_net=best["net"],
                                         T0_net_below_1=[r["T0"] for r in rows if r["net"] < 1])
    res["seconds"] = round(time.time() - t0, 1)
    return res


# ------------------------------------------------------------------ cells, main, table
def cells(cfg):
    out = []
    for avail, sizes in ((cfg["availability"]["base"], cfg["sizes"]),
                         (cfg["availability"]["variant_prob"], cfg["availability"]["variant_sizes"])):
        for n, T in sizes:
            for ratio in cfg["tau2_over_sigma2"]:
                for kind in cfg["noise"]:
                    out.append(dict(n=n, T=T, tau2=ratio * cfg["sigma2"], noise=kind, avail=avail))
    return out


def summary(cell_results, cfg):
    """Ranges by noise type x baseline, the identity acceptance, and run-in findings."""
    def rng_(vals):
        return [float(min(vals)), float(max(vals))] if vals else None
    out = {}
    for kind in cfg["noise"]:
        for bn in ("B0", "B1", "B1_runin", "B2"):
            recs = [(c, v) for c in cell_results if c["noise"] == kind
                    for m, v in c["baselines"][bn].items() if int(m) in c["windows"]]
            key = f"{kind}|{bn}"
            out[key] = dict(
                identity=rng_([v["b_over_a_pool"] if v["a_used"] == "pooled" else v["b_over_a_rep"] for _, v in recs]),
                identity_across_reps=rng_([v["b_over_a_rep"] for _, v in recs]),
                a_over_c=rng_([v["a_over_c"] for _, v in recs if "a_over_c" in v]),
                a_over_d=rng_([v["a_over_d"] for _, v in recs]),
                coverage=rng_([v["coverage"] for _, v in recs]))
    ident = [v["b_over_a_pool"] for c in cell_results for bn in ("B0", "B1", "B1_runin")
             for v in c["baselines"][bn].values()]
    ident += [r["b_over_a_pool"] for c in cell_results for r in c["runin_identity"]]
    b2rep = [(v["b_over_a_rep"], v["b_over_a_rep_mcse"]) for c in cell_results for v in c["baselines"]["B2"].values()]
    acceptance = dict(rule="b/a_pooled in [0.9, 1.1] for every B0/B1/B1-run-in cell",
                      range=rng_(ident), passed=bool(min(ident) >= 0.9 and max(ident) <= 1.1),
                      b2_b_over_a_rep_range=rng_([x for x, _ in b2rep]),
                      b2_max_abs_z=float(max(abs(x - 1) / s for x, s in b2rep)))
    runin = []
    for c in cell_results:
        if c["avail"] < 1 or c["noise"] not in cfg["runin_cost"]["report_noise"]:
            continue
        for m, rc in c["runin_cost"].items():
            q = next(r for r in rc["rows"] if r["T0"] == c["T0_main"])
            runin.append(dict(n=c["n"], T=c["T"], tau2=c["tau2"], noise=c["noise"], m=int(m),
                              full_horizon=int(m) == c["T"] - 1, T0_quarter=c["T0_main"],
                              F_quarter=q["F"], net_quarter=q["net"], best_T0=rc["best_T0"],
                              best_net=rc["best_net"], T0_net_below_1=rc["T0_net_below_1"]))
    return dict(by_noise_baseline=out, identity_acceptance=acceptance, runin=runin)


def fmt_range(r, nd=2):
    return "--" if r is None else (f"{r[0]:.{nd}f}" if abs(r[0] - r[1]) < 10 ** -nd else f"{r[0]:.{nd}f}--{r[1]:.{nd}f}")


def make_table(doc, path=ROOT / "paper" / "tables" / "rev" / "expC.tex"):
    s = doc["results"]["summary"]
    names = {"iid": "iid", "ar0.3": "AR(0.3)", "ar0.6": "AR(0.6)", "drift": "drift"}
    bnames = {"B0": "B0", "B1": "B1", "B1_runin": "B1, run-in $T/4$", "B2": "B2"}
    lines = ["\\begin{tabular}{llcccc}", "\\toprule",
             "Noise & Baseline & identity (b)/(a) & (a)/(3) & (a)/(2) & coverage \\\\", "\\midrule"]
    for kind in doc["config"]["noise"]:
        for bn in ("B0", "B1", "B1_runin", "B2"):
            v = s["by_noise_baseline"][f"{kind}|{bn}"]
            cov = None if v["coverage"] is None else [100 * x for x in v["coverage"]]
            lines.append(f"{names[kind]} & {bnames[bn]} & {fmt_range(v['identity'])} & {fmt_range(v['a_over_c'])} & "
                         f"{fmt_range(v['a_over_d'])} & {fmt_range(cov, 1)}\\% \\\\")
        lines.append("\\addlinespace")
    lines[-1] = "\\midrule"
    lines += ["\\multicolumn{6}{l}{Run-in at full horizon: net benefit $F/R$ at $T_0=T/4$; best $T_0$ (net)} \\\\",
              "Noise & $(n,T)$ & \\multicolumn{2}{c}{$\\tau^2/\\sigma^2=0.16$} & \\multicolumn{2}{c}{$\\tau^2/\\sigma^2=0.5$} \\\\"]
    rows = [r for r in s["runin"] if r["full_horizon"]]
    for kind in doc["config"]["runin_cost"]["report_noise"]:
        for n, T in doc["config"]["sizes"]:
            cells_ = []
            for ratio in doc["config"]["tau2_over_sigma2"]:
                r = next(x for x in rows if x["noise"] == kind and x["n"] == n and x["T"] == T
                         and abs(x["tau2"] - ratio * doc["config"]["sigma2"]) < 1e-12)
                cells_ += [f"{r['net_quarter']:.2f}", f"{r['best_T0']} ({r['best_net']:.2f})"]
            lines.append(f"{names[kind]} & ({n},{T}) & " + " & ".join(cells_) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")
    return path


def make_figure(doc, path=ROOT / "figures" / "rev" / "figC_runin.pdf"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cfg = doc["config"]
    colors = {"iid": "#2a78d6", "ar0.6": "#eb6834", "drift": "#1baf7a"}
    fig, axes = plt.subplots(1, len(cfg["sizes"]), figsize=(7.0, 2.2), sharey=True)
    for ax, (n, T) in zip(axes, cfg["sizes"]):
        for c in doc["results"]["cells"]:
            if c["n"] != n or c["T"] != T or c["avail"] < 1 or c["noise"] not in colors:
                continue
            rows = c["runin_cost"][str(T - 1)]["rows"]
            ls = "-" if abs(c["tau2"] - 0.5) < 1e-12 else "--"
            ax.plot([r["T0"] / T for r in rows], [r["net"] for r in rows], ls, color=colors[c["noise"]],
                    lw=2, marker="o", ms=4, label=f"{c['noise']}, $\\tau^2/\\sigma^2$={c['tau2']}")
        ax.axhline(1, color="0.6", lw=1)
        ax.set_title(f"n = {n}, T = {T}", fontsize=9)
        ax.set_xlabel("run-in length $T_0/T$", fontsize=8)
        ax.tick_params(labelsize=8)
    axes[0].set_ylabel("net benefit $F/R$", fontsize=8)
    axes[-1].legend(fontsize=6, frameon=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def main():
    t_start = time.time()
    cfg = load_config(NAME)
    cl = cells(cfg)
    kids = exp_seed(NAME).spawn(len(cl))
    order = sorted(range(len(cl)), key=lambda i: -cl[i]["n"] * cl[i]["T"])
    LOG.parent.mkdir(parents=True, exist_ok=True)
    out = [None] * len(cl)
    with open(LOG, "w") as log, ProcessPoolExecutor(cfg["processes"]) as ex:
        futs = {i: ex.submit(run_cell, (cfg, cl[i], kids[i])) for i in order}
        for i in order:
            out[i] = futs[i].result()
            log.write(f"{time.strftime('%H:%M:%S')} cell {i} {cl[i]} done in {out[i]['seconds']} s\n")
            log.flush()
    res = dict(cells=out, summary=summary(out, cfg))
    path = save(NAME, cfg, res, t_start)
    doc = json.loads(Path(path).read_text())
    make_table(doc)
    make_figure(doc)
    with open(LOG, "a") as log:
        log.write(json.dumps(res["summary"]["identity_acceptance"]) + "\n")
    print(path)


if __name__ == "__main__":
    main()

"""E3: variance of the per-decision rate derivative under constant-rate micro-randomisation,
person-level rate arms, within-person rate blocks, and the hybrid rate-randomised MRT;
comparison with Proposition 3 and the refined (baseline-error) formula; run-in periods."""
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from common import child_seeds, load_config
from pgrad import design as D
from pgrad.baselines import make_baseline
from pgrad.results import get_logger, write_results

NAME = "e3_design"


def cell(args):
    cfg, n, T, T0, seed = args
    p, s2, t2, R = cfg["p"], cfg["sigma2"], cfg["tau2"], cfg["reps"]
    ms = [m for m in cfg["windows"] if m < T - 1] + [T - 1]
    b2_ms = [m for m in cfg["b2_windows"] if m < T]
    rng = np.random.default_rng(seed)
    bases = ["oracle", "B1"] + (["B0", "B2", "B3"] if T0 == 0 else [])
    within = {b: {m: [] for m in (b2_ms if b == "B2" else ms)} for b in bases}
    within_se = {b: {m: [] for m in within[b]} for b in bases}
    arms = {d: [] for d in cfg["deltas"]}
    arms_se = {d: [] for d in cfg["deltas"]}
    blocks, blocks_se = [], []
    hyb = {m: [] for m in ms}
    hyb_se = {m: [] for m in ms}
    block = cfg["block"][T]
    for r in range(R):
        pre, Y = D.null_outcomes(n, T, T0, t2, s2, rng)
        A = (rng.random((n, T)) < p).astype(float)
        for b in bases:
            if b == "oracle":
                continue
            if b == "B1":
                base = D.runin_b1(pre, Y)
            else:
                base = make_baseline(b, Y, A, np.ones(Y.shape), seed=r)
            for m in within[b]:
                e, s = D.within_estimate(A, Y, p, m, base)
                within[b][m].append(e)
                within_se[b][m].append(s)
        # arms: half the persons at p + d, half at p - d (outcomes do not depend on rate under the null)
        half = n // 2
        for d in cfg["deltas"]:
            e, s = D.arm_estimate(Y[:half], Y[half:2 * half], d,
                                  pre[:half] if T0 else None, pre[half:2 * half] if T0 else None)
            arms[d].append(e)
            arms_se[d].append(s)
        # blocks: each block's rate drawn from {p - db, p + db}
        nb = T // block
        rates = np.repeat(np.where(rng.random((n, nb)) < 0.5, p - cfg["block_delta"], p + cfg["block_delta"]), block, axis=1)
        if rates.shape[1] < T:
            rates = np.concatenate([rates, np.full((n, T - rates.shape[1]), p)], axis=1)
        e, s = D.block_estimate(Y, rates, block)
        blocks.append(e)
        blocks_se.append(s)
        # hybrid: arms p +/- hd, micro-randomised at the arm rate; combine within (B1) and between
        hd = cfg["hybrid_delta"]
        P = np.where(np.arange(n)[:, None] < half, p + hd, p - hd) * np.ones((1, T))
        Ah = (rng.random((n, T)) < P).astype(float)
        bb = D.runin_b1(pre, Y)
        eb, sb = D.arm_estimate(Y[:half], Y[half:2 * half], hd,
                                pre[:half] if T0 else None, pre[half:2 * half] if T0 else None)
        for m in ms:
            ew, sw = D.within_estimate(Ah, Y, P, m, bb)
            e, s = D.inverse_variance(ew, sw, eb, sb)
            hyb[m].append(e)
            hyb_se[m].append(s)
    out = dict(n=n, T=T, T0=T0, within={}, arms={}, blocks={}, hybrid={})
    for b in bases:
        if b == "oracle":
            out["within"]["oracle_formula"] = {str(m): D.var_formula_exact(n, T, m, p, s2, t2, T0, "oracle") for m in ms}
            continue
        for m in within[b]:
            v = float(np.var(within[b][m], ddof=1))
            rec = dict(emp_var=v, mean_se2=float(np.mean(np.square(within_se[b][m]))),
                       prop3=D.var_formula_prop3(n, T, m, p, s2))
            rec["ratio_prop3"] = v / rec["prop3"]
            if b in ("B0", "B1"):
                rec["exact"] = D.var_formula_exact(n, T, m, p, s2, t2, T0, b)
                rec["ratio_exact"] = v / rec["exact"]
            out["within"].setdefault(b, {})[str(m)] = rec
    for d in cfg["deltas"]:
        v = float(np.var(arms[d], ddof=1))
        f = D.var_formula_arms(n, T, d, s2, t2, T0)
        out["arms"][str(d)] = dict(emp_var=v, formula=f, ratio=v / f, mean_se2=float(np.mean(np.square(arms_se[d]))))
    out["blocks"] = dict(emp_var=float(np.var(blocks, ddof=1)), mean_se2=float(np.mean(np.square(blocks_se))),
                         block=block, delta=cfg["block_delta"])
    for m in ms:
        out["hybrid"][str(m)] = dict(emp_var=float(np.var(hyb[m], ddof=1)), mean_se2=float(np.mean(np.square(hyb_se[m]))))
    out["delta_eff"] = {str(m): dict(prop3=float(D.delta_eff(p, m)), refined=float(D.delta_eff(p, m, T, T0))) for m in ms}
    return out


def main():
    cfg = load_config(NAME)
    log = get_logger(NAME)
    cells = [(n, T, T0) for (n, T) in cfg["sizes"] for T0 in (0, int(round(T * cfg["runin_frac"])))]
    seeds = child_seeds(cfg["seed"], len(cells))
    with ProcessPoolExecutor(4) as ex:
        res = list(ex.map(cell, [(cfg, n, T, T0, s) for (n, T, T0), s in zip(cells, seeds)]))
    log.info("done %d cells", len(res))
    print(write_results(NAME, cfg, res))


if __name__ == "__main__":
    main()

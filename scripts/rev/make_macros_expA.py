"""EXP-A macros and tables (called by scripts/rev/make_macros.py)."""
import json


def run(put, load, REV, TAB):
    spec = load(REV / "expA_world_spec.json")
    if spec is not None:
        world_table(spec, TAB)
    d = load(REV / "expA_calibrated.json")
    if d is None:
        return
    cells = [c for c in d["cells"] if "truth" in c]
    unreachable = [c for c in d["cells"] if "truth" not in c]
    put("ExpACells", len(d["cells"]), "{:d}")
    put("ExpAUnreachable", len(unreachable), "{:d}")
    tg = d["targets"]
    put("ExpATgtMean", tg["mean_y_a0"], "{:.3f}")
    put("ExpATgtProx", tg["prox_mean"], "{:.3f}")
    put("ExpATgtICC", tg["icc"], "{:.3f}")
    put("ExpACalibOK", "all" if all(c["all_within"] for c in d["calibration"].values()) else "not all", "{}")
    fd_ok = all(c["fd"]["within_3_mcse"] for c in cells)
    put("ExpAFdOK", "all" if fd_ok else "not all", "{}")
    put("ExpAFdMaxZ", max(abs(c["fd"]["z_vs_truth"]) for c in cells))
    # reversal cells by design: r > 1 (true V' = (1 - r) M < 0); degenerate if > 50% of person-days clipped
    rev_all = [c for c in cells if c["r"] > 1]
    degenerate = [c for c in rev_all if c["clipped_fraction"] > 0.5]
    rev = [c for c in rev_all if c["clipped_fraction"] <= 0.5]
    put("ExpARevCells", len(rev), "{:d}")
    put("ExpARevDegenerate", len(degenerate), "{:d}")
    put("ExpARevUnreachable", sum(1 for c in unreachable if c["r"] > 1), "{:d}")
    put("ExpALamHalfReachable", sum(1 for c in cells if c["mechanism"] == "B" and c["memory"] == 0.5), "{:d}")
    if degenerate:
        put("ExpADegClip", 100 * max(c["clipped_fraction"] for c in degenerate), "{:.0f}")
        put("ExpADegM", min(c["truth"]["M"] for c in degenerate))
        put("ExpADegCseven", max(c["truth"]["C7"] for c in degenerate))
    for b, key in (("B0", "Bzero"), ("B1", "Bone"), ("B2", "Btwo")):
        pw = [c["results"][b]["power_V_negative_one_sided"]["rate"] for c in rev]
        put(f"ExpAPow{key}Lo", 100 * min(pw), "{:.0f}")
        put(f"ExpAPow{key}Hi", 100 * max(pw), "{:.0f}")
        n80 = [c["results"][b]["n80_V_negative"] for c in rev]
        put(f"ExpANeighty{key}Lo", min(n80), "{:,.0f}")
        put(f"ExpANeighty{key}Hi", max(n80), "{:,.0f}")
        mis = [c["results"][b]["prob_G7_ci_above_zero"]["rate"] for c in rev]
        put(f"ExpAMis{key}Hi", 100 * max(mis), "{:.0f}")
    put("ExpARevExcluded", sum(c["excluded_by_drinkless_7day"] for c in rev), "{:d}")
    put("ExpARevCsevenHi", max(c["truth"]["C7"] for c in rev))
    put("ExpARevClipLo", 100 * min(c["clipped_fraction"] for c in rev), "{:.0f}")
    put("ExpARevClipHi", 100 * max(c["clipped_fraction"] for c in rev), "{:.0f}")
    put("ExpADLCsevenLo", d["drinkless_C7"]["lo"])
    allc = [c for c in cells]
    put("ExpAMaxBiasOverSD", max(abs(c["results"][b][k]["bias"]) / c["results"][b][k]["emp_sd"]
                                 for c in allc for b in ("B0", "B1", "B2") for k in ("M", "G7", "C7", "V")))
    cov = [c["results"][b][k]["coverage"] for c in allc for b in ("B0", "B1", "B2") for k in ("M", "G7", "C7", "V")]
    put("ExpACovLo", 100 * min(cov), "{:.1f}")
    put("ExpACovHi", 100 * max(cov), "{:.1f}")
    expA_table(d, TAB)


def world_table(spec, TAB):
    w = spec["worlds"]
    rows = [r"\begin{tabular}{lcccccc}", r"\toprule",
            r"World & $\beta_0$ & $\beta_1$ & $\kappa$ & $\lambda$ & gated & trend \\", r"\midrule"]
    for k in ("W0", "W1", "W2", "W3"):
        v = w[k]
        rows.append(f"{k} & {v['beta0']:g} & {v['beta1']:g} & {v['kappa']:g} & {v['lam']:g} & "
                    f"{'yes' if v['gated'] else 'no'} & {v['trend']:g}" + r" \\")
    e2 = spec["E2"]
    rows.append(r"E2 grid & 1 & 0.25 & " + "\\{" + ", ".join(f"{x:g}" for x in e2["kappa"]) + "\\}" + " & "
                + "\\{" + ", ".join(f"{x:g}" for x in e2["lam"]) + "\\}" + r" & yes & 0.02 \\")
    rows += [r"\midrule",
             r"\multicolumn{7}{p{0.95\columnwidth}}{\footnotesize $Y_t=\mu_i+\text{trend}\cdot(t-1)+A_t(\beta_0-\beta_1B_t)-\kappa B_t+\varepsilon_t$, "
             r"$\mu_i\sim N(0,1)$, $\varepsilon_t\sim N(0,1)$ i.i.d., $B_{t+1}=\lambda B_t+A_t$, $B_1=0$; "
             r"gated: $I_t\sim\mathrm{Bern}(\mathrm{expit}(1.5-0.5B_t+0.4(Y_{t-1}-\mu_i)))$; $p=0.6$. "
             + f"E1: {spec['E1']['reps']} reps; E2: truth on {e2['truth_persons']:,} persons; "
             + f"E3: null model, $\\sigma^2={spec['E3']['sigma2']:g}$, $\\tau^2={spec['E3']['tau2']:g}$, {spec['E3']['reps']} reps. "
             r"Values chosen for illustration.} \\",
             r"\bottomrule", r"\end{tabular}"]
    (TAB / "world_spec.tex").write_text("\n".join(rows) + "\n")


def expA_table(d, TAB):
    expA_table_full(d, TAB)
    rows = [r"\begin{tabular}{llrrrrrrrr}", r"\toprule",
            r"Mech. & mem. & $r$ & $M$ & $C_7$ & $V'$ & clip\% & B0 & B1 & B2 \\", r"\midrule"]
    for c in d["cells"]:
        if c["r"] <= 1 or "truth" not in c:
            continue
        t, R = c["truth"], c["results"]
        mark = "$^\\dagger$" if c["excluded_by_drinkless_7day"] else ""
        mark += "$^\\ast$" if c["clipped_fraction"] > 0.5 else ""
        pw = " & ".join(f"{100 * R[b]['power_V_negative_one_sided']['rate']:.0f}" for b in ("B0", "B1", "B2"))
        rows.append(f"{c['mechanism']} & {c['memory']:g} & {c['r']:g} & {t['M']:.2f} & {t['C7']:.2f}{mark} & {t['V']:.2f} & "
                    f"{100 * c['clipped_fraction']:.0f} & {pw}" + r" \\")
    rows += [r"\bottomrule", r"\end{tabular}"]
    (TAB / "expA.tex").write_text("\n".join(rows) + "\n")


def expA_table_full(d, TAB):
    rows = [r"\begin{tabular}{llrrrrrrr}", r"\toprule",
            r"Mech. & mem. & $r$ & $M$ & $C_7$ & $V'$ & clip\% & pow.\ B1 & pow.\ B2 \\", r"\midrule"]
    for c in d["cells"]:
        mem = f"{c['memory']:g}"
        if "truth" not in c:
            rows.append(f"{c['mechanism']} & {mem} & {c['r']:g} & \\multicolumn{{6}}{{l}}{{not reachable in the search range}}" + r" \\")
            continue
        t = c["truth"]
        p1 = c["results"]["B1"]["power_V_negative_one_sided"]["rate"]
        p2 = c["results"]["B2"]["power_V_negative_one_sided"]["rate"]
        mark = "$^\\dagger$" if c["excluded_by_drinkless_7day"] else ""
        mark += "$^\\ast$" if c["clipped_fraction"] > 0.5 else ""
        rows.append(f"{c['mechanism']} & {mem} & {c['r']:g} & {t['M']:.2f} & {t['C7']:.2f}{mark} & {t['V']:.2f} & "
                    f"{100 * c['clipped_fraction']:.0f} & {100 * p1:.0f} & {100 * p2:.0f}" + r" \\")
    rows += [r"\bottomrule", r"\end{tabular}"]
    (TAB / "expA_full.tex").write_text("\n".join(rows) + "\n")

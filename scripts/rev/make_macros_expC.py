"""EXP-C macros (called by scripts/rev/make_macros.py). The table paper/tables/rev/expC.tex is
written by experiments/rev/expC_variance_robustness.py from the same JSON."""


def run(put, load, REV, TAB):
    d = load(REV / "expC.json")
    if d is None:
        return
    s = d["summary"]
    ia = s["identity_acceptance"]
    put("ExpCIdLo", ia["range"][0])
    put("ExpCIdHi", ia["range"][1])
    put("ExpCCells", len(d["cells"]), "{:d}")
    bn = s["by_noise_baseline"]

    def rng(noise, key, bases=("B0", "B1", "B1_runin")):
        vals = [x for b in bases for x in bn[f"{noise}|{b}"][key]]
        return min(vals), max(vals)
    lo, hi = rng("iid", "a_over_c", ("B1", "B1_runin"))   # same columns as the compact table
    put("ExpCIidLo", lo)
    put("ExpCIidHi", hi)
    put("ExpCArThreeHi", rng("ar0.3", "a_over_c")[1], "{:.1f}")
    put("ExpCArSixHi", rng("ar0.6", "a_over_c")[1], "{:.1f}")
    put("ExpCDriftHi", rng("drift", "a_over_c")[1], "{:.1f}")
    cov = [x for v in bn.values() for x in v["coverage"]]
    put("ExpCCovLo", 100 * min(cov), "{:.0f}")
    put("ExpCCovHi", 100 * max(cov), "{:.0f}")
    full = [r for r in s["runin"] if r["full_horizon"]]
    nets = [r["net_quarter"] for r in full if r["noise"] in ("iid", "ar0.6")]
    put("ExpCNetLo", min(nets))
    put("ExpCNetHi", max(nets))
    drift = [r for r in full if r["noise"] == "drift" and r["T"] == 210]
    put("ExpCDriftNetLong", min(r["net_quarter"] for r in drift))
    short = [r for r in s["runin"] if not r["full_horizon"] and r["noise"] == "ar0.6"]
    put("ExpCShortArSixAllBelow", "yes" if all(set(r["T0_net_below_1"]) >= {r["T0_quarter"]} for r in short) else "no", "{}")
    compact_table(d, TAB)


def compact_table(d, TAB):
    """Paper version: one row per noise type (full table in tables/rev/expC.tex goes to the supplement)."""
    s = d["summary"]
    bn = s["by_noise_baseline"]
    names = dict(iid="i.i.d.", **{"ar0.3": "AR(0.3)", "ar0.6": "AR(0.6)"}, drift="drift")
    rows = [r"\begin{tabular}{lccccc}", r"\toprule",
            r"Noise & identity & (3), B1 & (3), B1 run-in & coverage (\%) & run-in net, $T/4$ \\", r"\midrule"]
    for noise in ("iid", "ar0.3", "ar0.6", "drift"):
        ident = [x for b in ("B0", "B1", "B1_runin") for x in bn[f"{noise}|{b}"]["identity"]]
        cov = [x for b in ("B0", "B1", "B1_runin", "B2") for x in bn[f"{noise}|{b}"]["coverage"]]
        c1, c2 = bn[f"{noise}|B1"]["a_over_c"], bn[f"{noise}|B1_runin"]["a_over_c"]
        net = [r["net_quarter"] for r in s["runin"] if r["full_horizon"] and r["noise"] == noise]
        net_txt = f"{min(net):.2f}--{max(net):.2f}" if net else "--$^\\ddagger$"
        rows.append(f"{names[noise]} & {min(ident):.2f}--{max(ident):.2f} & {c1[0]:.2f}--{c1[1]:.2f} & {c2[0]:.2f}--{c2[1]:.2f} & "
                    f"{100 * min(cov):.0f}--{100 * max(cov):.0f} & {net_txt}" + r" \\")
    rows += [r"\bottomrule", r"\end{tabular}"]
    (TAB / "expC_compact.tex").write_text("\n".join(rows) + "\n")

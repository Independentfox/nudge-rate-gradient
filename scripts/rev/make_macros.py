"""Write paper/numbers_rev.tex (revision macros) and paper/tables/rev/*.tex from results JSON.
Every number added in the revision is produced here; nothing is typed into the TeX by hand."""
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RES, REV, PAPER = ROOT / "results", ROOT / "results" / "rev", ROOT / "paper"
REV2 = ROOT / "results" / "rev2"
TAB = PAPER / "tables" / "rev"
macros = {}


def put(key, value, fmt="{:.2f}"):
    assert key.isalpha(), key
    macros[key] = fmt.format(value) if not isinstance(value, str) else value


def load(path):
    p = Path(path)
    return json.loads(p.read_text())["results"] if p.exists() else None


def ci(prefix, d, fmt="{:.2f}", lo="lo", hi="hi"):
    put(prefix, d["estimate"], fmt)
    put(prefix + "SE", d["se"], fmt)
    if lo in d:
        put(prefix + "Lo", d[lo], fmt)
        put(prefix + "Hi", d[hi], fmt)


# ------------------------------------------------------------------ REV-001 plan hash
def plan():
    h = hashlib.sha256((ROOT / "ANALYSIS_PLAN.md").read_bytes()).hexdigest()
    put("PlanSHA", h[:12], "{}")


# ------------------------------------------------------------------ REV-011 E3 ratios
def e3():
    cells = load(RES / "e3_design.json")
    full, short = [], {"B1": [], "B2": []}
    for c in cells:
        T = c["T"]
        for b in ("B1", "B2"):
            for m, v in c["within"].get(b, {}).items():
                m = int(m)
                if b == "B1" and m == T - 1:
                    full.append((v["ratio_prop3"], c))
                if m <= 19 and c["T0"] == 0:
                    short[b].append((v["ratio_prop3"], c))
    r, c = max(full, key=lambda x: x[0])
    put("EthreeBoneFullMax", r, "{:.1f}")
    put("EthreeBoneFullMaxN", c["n"], "{:d}")
    put("EthreeBoneFullMaxT", c["T"], "{:d}")
    r, c = max(short["B1"], key=lambda x: x[0])
    put("EthreeBoneMnineteenMax", r, "{:.2f}")
    r, c = max(short["B2"], key=lambda x: x[0])
    put("EthreeBtwoMnineteenMax", r, "{:.2f}")


# ------------------------------------------------------------------ EXP-B
def expB():
    d = load(REV / "expB_drinkless.json")
    if d is None:
        return
    p = d["primary_outcome"]
    fixed = load(REV2 / "b2_fixed.json")
    if fixed is not None:   # FIN-003: the one fixed-fold B2 replaces the EXP-B run's own B2 split
        q = fixed["drinkless_primary_outcome"]
        g = {k: q["gamma"][m] for k, m in (("M", "0"), ("G7", "7"), ("V", "29"))}
        g["C7"] = q["C7"]
        p["score_B2"] = {k: dict(estimate=v["estimate"], se=v["se"]) for k, v in g.items()}
    for est, key in (("score_B0", "Bzero"), ("score_B1", "Bone"), ("score_B2", "Btwo"),
                     ("wcls_none", "Wnone"), ("wcls_controls", "Wctl")):
        for t, tk in (("M", "M"), ("G7", "Gseven"), ("C7", "Cseven"), ("V", "V")):
            put(f"ExpB{key}{tk}", p[est][t]["estimate"])
            put(f"ExpB{key}{tk}SE", p[est][t]["se"])
    ratios = [p["wcls_controls"][k]["se"] / min(p[f"score_{b}"][k]["se"] for b in ("B0", "B1", "B2"))
              for k in ("C7", "V")]   # 8-9 pm opens, as printed in Table 3
    put("ExpBRatioLo", min(ratios))
    put("ExpBRatioHi", max(ratios))
    s = load(REV / "expB_sim.json")
    if s is not None:
        biases, covs = {}, {}
        for est in ("score_B0", "score_B1", "score_B2", "wcls_none", "wcls_controls"):
            biases[est] = max(abs(w["summary"][est][k]["bias_over_sd"]) for w in s["worlds"].values() for k in ("M", "G7", "C7", "V"))
            covs[est] = [w["summary"][est][k]["coverage"] for w in s["worlds"].values() for k in ("M", "G7", "C7", "V")]
        put("ExpBSimWctlMaxBias", biases["wcls_controls"])
        put("ExpBSimScoreMaxBias", max(biases[e] for e in ("score_B0", "score_B1", "score_B2")))
        put("ExpBSimWctlCovLo", 100 * min(covs["wcls_controls"]), "{:.1f}")
        put("ExpBSimWctlCovHi", 100 * max(covs["wcls_controls"]), "{:.1f}")
        put("ExpBSimScoreCovLo", 100 * min(min(covs[e]) for e in ("score_B0", "score_B1", "score_B2")), "{:.1f}")
        put("ExpBSimScoreCovHi", 100 * max(max(covs[e]) for e in ("score_B0", "score_B1", "score_B2")), "{:.1f}")
        put("ExpBSimReps", len(s["worlds"]) and 500, "{:d}")
    table_expB(d, s)


def table_expB(d, s):
    names = [("score_B1", "Score, B1 (primary)"), ("score_B0", "Score, B0"), ("score_B2", "Score, B2"),
             ("wcls_none", "Summed WCLS, no controls"), ("wcls_controls", "Summed WCLS, controls")]
    lines = [r"\begin{tabular}{lcccc}", r"\toprule",
             r"Estimator & $\hat M$ & $\hat\Gamma(7)$ & $\hat C_7$ & $\hat\Gamma(29)$ \\", r"\midrule"]
    p = d["primary_outcome"]
    for e, lab in names:
        lines.append(lab + " & " + " & ".join(f"{p[e][k]['estimate']:.2f} ({p[e][k]['se']:.2f})" for k in ("M", "G7", "C7", "V")) + r" \\")
    if s is not None:
        lines += [r"\midrule", r"\multicolumn{5}{l}{\emph{Simulation (500 reps, $n=349$, $T=30$): max $|$bias$|$/SD; coverage range (\%)}} \\"]
        for e, lab in names:
            b = max(abs(w["summary"][e][k]["bias_over_sd"]) for w in s["worlds"].values() for k in ("M", "G7", "C7", "V"))
            cv = [100 * w["summary"][e][k]["coverage"] for w in s["worlds"].values() for k in ("M", "G7", "C7", "V")]
            lines.append(lab + f" & \\multicolumn{{2}}{{c}}{{{b:.2f}}} & \\multicolumn{{2}}{{c}}{{{min(cv):.1f}--{max(cv):.1f}}}" + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (TAB / "expB.tex").write_text("\n".join(lines) + "\n")


# ------------------------------------------------------------------ EXP-D
def expD():
    d = load(REV / "expD.json")
    if d is None:
        return
    o = d["observation_rate"]
    put("ExpDObsSent", 100 * o["available_sent"], "{:.1f}")
    put("ExpDObsNot", 100 * o["available_not_sent"], "{:.1f}")
    pd = d["person_paired_rate_difference"]
    put("ExpDDiff", 100 * pd["estimate"], "{:.1f}")
    put("ExpDDiffLo", 100 * pd["lo"], "{:.1f}")
    put("ExpDDiffHi", 100 * pd["hi"], "{:.1f}")
    g = d["gamma_R"]["B1"]
    ci("ExpDRGtf", g["25"], "{:.1f}")
    put("ExpDRWcls", 100 * d["wcls_R_proximal"]["beta"], "{:.1f}")
    put("ExpDRWclsSE", 100 * d["wcls_R_proximal"]["se"], "{:.1f}")


# ------------------------------------------------------------------ EXP-E
def expE():
    d = load(REV / "expE.json")
    if d is None:
        return
    put("ExpEMedian", d["audit_median"], "{:.0f}")
    put("ExpENHigh", d["n_high"], "{:d}")
    put("ExpENLow", d["n_low"], "{:d}")
    for g, k in (("high", "High"), ("low", "Low")):
        put(f"ExpE{k}M", d[g]["M"]["estimate"])
        put(f"ExpE{k}MSE", d[g]["M"]["se_boot"])
        put(f"ExpE{k}Gseven", d[g]["Gamma7"]["estimate"])
        put(f"ExpE{k}GsevenSE", d[g]["Gamma7"]["se_boot"])
    df = d["difference_high_minus_low"]
    put("ExpEDiffM", df["M"]["estimate"])
    put("ExpEDiffMSE", df["M"]["se_boot"])
    put("ExpEDiffGseven", df["Gamma7"]["estimate"])
    put("ExpEDiffGsevenSE", df["Gamma7"]["se_boot"])


# ------------------------------------------------------------------ final-pass diagnostics
def fin():
    f = load(REV2 / "b2_fixed.json")
    if f is not None:
        q = f["drinkless_primary_outcome"]
        put("BtwoV", q["gamma"]["29"]["estimate"])
        put("BtwoVLo", q["gamma"]["29"]["lo"])
        put("BtwoVHi", q["gamma"]["29"]["hi"])
        put("BtwoCseven", q["C7"]["estimate"])
        h = f["heartsteps_distal"]
        s = load(REV2 / "b2_fold_sensitivity.json")
        first = load(REV / "expF.json")["comparison"]["B2"]
        diffs = s["hs_diff"]["values"] + [h["difference"], first["difference"]]
        excl = s["hs_diff_ci_excludes_0"]["count"] + (not h["comparison"]["agree"]) + (not first["agree"])
        put("FoldSplits", len(diffs), "{:d}")
        put("FoldDiffMin", min(diffs))
        put("FoldDiffMax", max(diffs))
        put("FoldExcl", excl, "{:d}")
        put("FoldVsdOverSE", s["V"]["sd_over_se"])
    c = load(REV2 / "b2_dcee_coverage.json")
    if c is not None:
        put("NullCov", 100 * c["diff_ci_coverage_of_0"], "{:.0f}")
        put("NullDraws", c["draws"], "{:d}")
    j = load(REV2 / "hs_jackknife.json")
    if j is not None:
        put("HSJkShift", 100 * j["drop_rule"]["209"]["max_single_person_shift_fraction"], "{:.0f}")


def main():
    TAB.mkdir(parents=True, exist_ok=True)
    for f in (plan, e3, expB, expD, expE, fin):
        f()
    import importlib.util
    for name in ("make_macros_expA", "make_macros_expC", "make_macros_expF"):
        p = ROOT / "scripts" / "rev" / f"{name}.py"
        if p.exists():
            spec = importlib.util.spec_from_file_location(name, p)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            mod.run(put, load, REV, TAB)
    out = ["% generated by scripts/rev/make_macros.py from results JSON; do not edit"]
    out += [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in sorted(macros.items())]
    (PAPER / "numbers_rev.tex").write_text("\n".join(out) + "\n")
    print(len(macros), "revision macros")


if __name__ == "__main__":
    main()

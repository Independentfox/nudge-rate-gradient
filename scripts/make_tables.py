"""Write paper/numbers.tex (one macro per reported number) and paper/table2.tex, from results/*.json."""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RES, PAPER = ROOT / "results", ROOT / "paper"
macros = {}


def load(name):
    return json.loads((RES / f"{name}.json").read_text())


def put(key, value, fmt="{:.2f}"):
    macros[key] = fmt.format(value)


def est(prefix, d, fmt="{:.2f}"):
    put(prefix, d["estimate"], fmt)
    put(prefix + "SE", d["se"], fmt)
    if "lo" in d:
        put(prefix + "Lo", d["lo"], fmt)
        put(prefix + "Hi", d["hi"], fmt)


def drinkless():
    doc = load("e4_drinkless")
    r = doc["results"]
    macros["PlanCommit"] = "02612c7"
    p = r["primary"]
    est("DLM", p["M"])
    est("DLCseven", p["C7"])
    put("DLCsevenP", p["C7"]["p_value"])
    put("DLCsevenMDE", p["C7"]["mde_80"])
    s1 = r["S1_primary_outcome_B1"]
    est("DLGseven", s1["gamma7"])
    est("DLV", s1["total"])
    est("DLCtot", s1["C_total"])
    put("DLSupT", s1["curve"]["band"]["crit"])
    put("DLMperDay", s1["per_day"]["M"], "{:.3f}")
    s2 = r["S2_outcome_24hour_B1"]
    est("DLtwoM", s2["M"])
    est("DLtwoGseven", s2["gamma7"])
    est("DLtwoV", s2["total"])
    est("DLtwoCseven", s2["C7"])
    for lab in ("standard", "new"):
        c = r["S3_content"][lab]
        key = "Std" if lab == "standard" else "New"
        est(f"DL{key}M", c["0"])
        est(f"DL{key}V", c["29"])
        est(f"DL{key}Cseven", c["C7"])
    nc = r["S4_negative_control"]
    est("DLNegZero", nc["lag0_gamma"])
    est("DLNegSeven", nc["curve"][7])
    from scipy import stats as _st
    z = nc["lag0_gamma"]["estimate"] / nc["lag0_gamma"]["se"]
    put("DLNegZeroP", 2 * _st.t.sf(abs(z), 348))
    put("DLMperTenth", p["M"]["estimate"] / 10)
    vc = r["variance_components"]
    put("DLTauRatio", vc["tau2"] / vc["sigma2"])
    put("DLBreakEven", vc["sigma2"] / vc["tau2"], "{:.0f}")

    s5 = r["S5_between_arm"]
    put("DLAgree", 100 * s5["agreement_with_primary"], "{:.1f}")
    put("DLnMRT", s5["arms"]["mrt"], "{:d}")
    put("DLnNone", s5["arms"]["none"], "{:d}")
    for out, key in (("eve", "Eve"), ("anyday", "Any")):
        o = s5[out]
        put(f"DL{key}MRT", o["mean_total_mrt"])
        put(f"DL{key}None", o["mean_total_none"])
        put(f"DL{key}Secant", o["secant_slope"])
        put(f"DL{key}SecantSE", o["secant_slope_se"])
        est(f"DL{key}Myopic", o["myopic"])
        est(f"DL{key}Total", o["total"])
        est(f"DL{key}Gseven", o["gamma7"])
    s6 = r["S6_moderation"]
    est("DLModMyopic", s6["per_unit_eta1"]["0"], "{:.3f}")
    est("DLModTotal", s6["per_unit_eta1"]["29"], "{:.2f}")
    el = s6["exploratory_early_late"]
    est("DLEarlyM", el["days_1_15"]["0"])
    est("DLEarlyV", el["days_1_15"]["29"])
    est("DLLateM", el["days_16_30"]["0"])
    est("DLLateV", el["days_16_30"]["29"])
    sens = r["S7_sensitivity"]
    for b in ("B0", "B2", "B3"):
        bn = {"B0": "Bzero", "B2": "Btwo", "B3": "Bthree"}[b]
        est(f"DLsens{bn}Cseven", sens[b]["C7"])
        est(f"DLsens{bn}V", sens[b]["total"])
    est("DLdropCseven", sens["drop_days_1_3"]["C7"])
    put("DLbootSECseven", sens["bootstrap_se"]["C7"])
    put("DLwclsTimesT", r["S8_crosscheck"]["wcls_proximal"]["beta"] * 30)
    inc = r["S8_crosscheck"]["incremental"][0]
    put("DLinc", inc["estimate"])
    put("DLincSE", inc["se"])
    # sample size for detecting C7 = M/2 at 80% power (two-sided 0.05), scaling the observed SE
    n_needed = 349 * ((1.96 + 0.8416) * p["C7"]["se"] / (p["M"]["estimate"] / 2)) ** 2
    put("DLnForHalfM", n_needed, "{:.0f}")
    return r


def heartsteps():
    r = load("e5_heartsteps")["results"]
    hs = r["log_steps30"]
    est("HSM", hs["M"], "{:.1f}")
    est("HSGtf", hs["curve"]["pointwise"][-1], "{:.0f}")
    est("HSfull", hs["total_full_horizon"], "{:.0f}")
    est("HSfullNA", r["log_steps30_na"]["total_full_horizon"], "{:.0f}")
    est("HSGtfNA", r["log_steps30_na"]["curve"]["pointwise"][-1], "{:.0f}")
    put("HSfullNAperDecTenth", r["log_steps30_na"]["total_full_horizon"]["estimate"] / 210 / 10, "{:.2f}")
    est("HSdispGtf", r["log_steps30_120"]["curve"]["pointwise"][-1], "{:.0f}")
    est("HSavailGtf", r["avail"]["curve"]["pointwise"][-1], "{:.1f}")
    put("HSwclsBeta", r["wcls_proximal"]["beta"], "{:.3f}")
    put("HSwclsSE", r["wcls_proximal"]["se"], "{:.3f}")
    put("HSavailRate", 100 * hs["availability_rate"], "{:.0f}")
    put("HSmissNA", 100 * r["log_steps30_na"]["missing_rate"], "{:.1f}")
    return r


def sims():
    e1 = load("e1_identity")["results"]
    zs, cov = [], []
    for c in e1:
        for b, v in c["by_baseline"].items():
            zs += v["bias_z"]
            cov += v["coverage"]
    put("EoneMaxZ", max(abs(z) for z in zs))
    put("EoneCovLo", 100 * min(cov), "{:.1f}")
    put("EoneCovHi", 100 * max(cov), "{:.1f}")
    put("EoneCells", len(zs), "{:d}")
    w3 = next(c for c in e1 if c["world"] == "W3" and c["T"] == 30)
    put("EoneWthreeM", w3["truth"][0])
    put("EoneWthreeV", w3["truth"][2])
    put("EoneWthreeFD", w3["fd"]["0.02"])
    w3l = next(c for c in e1 if c["world"] == "W3" and c["T"] == 210)
    put("EoneWthreeLongM", w3l["truth"][0], "{:.1f}")
    put("EoneWthreeLongV", w3l["truth"][2], "{:.1f}")
    e2 = load("e2_signmap")["results"]
    put("EtwoCells", e2["summary"]["n_cells"], "{:d}")
    put("EtwoRev", e2["summary"]["n_reversal"], "{:d}")
    put("EtwoDet", e2["summary"]["n_reversal_detectable"], "{:d}")
    ref = load("e1_identity")  # noqa: F841


def design():
    path = RES / "e3_design.json"
    if not path.exists():
        return None
    cells = json.loads(path.read_text())["results"]
    rows = []
    for c in cells:
        for m, rec in c["within"]["B1"].items():
            rows.append((c["n"], c["T"], c["T0"], int(m), rec["ratio_prop3"], rec["ratio_exact"]))
    re = np.array([r[5] for r in rows])
    put("EthreeExactLo", re.min())
    put("EthreeExactHi", re.max())
    p3 = [r[4] for r in rows if r[2] == 0 and r[3] <= 19]
    put("EthreePropThreeHiShort", max(p3))
    big = next(c for c in cells if c["n"] == 1000 and c["T"] == 100 and c["T0"] == 0)
    put("EthreePropThreeLong", big["within"]["B1"]["99"]["ratio_prop3"])
    b2 = [v["emp_var"] / v["prop3"] for c in cells if "B2" in c["within"] for m, v in c["within"]["B2"].items()]
    put("EthreeBtwoLo", min(b2))
    put("EthreeBtwoHi", max(b2))
    def cell(n, T, T0):
        return next(c for c in cells if c["n"] == n and c["T"] == T and c["T0"] == T0)
    for (n, T, T0, key) in ((349, 30, 8, "DL"), (37, 210, 52, "HS"), (1000, 100, 25, "Big")):
        a, b = cell(n, T, 0), cell(n, T, T0)
        mm = str(T - 1)
        put(f"Ethree{key}RunInFactor", a["within"]["B1"][mm]["emp_var"] / b["within"]["B1"][mm]["emp_var"], "{:.1f}")
        put(f"Ethree{key}HybridFactor", a["within"]["B1"][mm]["emp_var"] / a["hybrid"][mm]["emp_var"], "{:.2f}")
        put(f"Ethree{key}PropThreeFull", a["within"]["B1"][mm]["ratio_prop3"], "{:.1f}")
        orc = a["within"]["oracle_formula"][mm]
        put(f"Ethree{key}OverOracle", a["within"]["B1"][mm]["emp_var"] / orc, "{:.1f}")
        put(f"Ethree{key}RunInOverOracle", b["within"]["B1"][mm]["emp_var"] / b["within"]["oracle_formula"][mm], "{:.1f}")
        put(f"Ethree{key}NaiveOverOracle", a["within"]["B1"][mm]["prop3"] / orc, "{:.1f}")
        put(f"Ethree{key}RunIn", T0, "{:d}")
    p3b2 = [v["ratio_prop3"] for c in cells if "B2" in c["within"] for v in c["within"]["B2"].values()]
    put("EthreeBtwoPropThreeMax", max(p3b2))
    p3b1 = [v["ratio_prop3"] for c in cells for v in c["within"]["B1"].values()]
    put("EthreeBonePropThreeMax", max(p3b1), "{:.1f}")
    exact_all = [v["ratio_exact"] for c in cells for b in ("B0", "B1") if b in c["within"] for v in c["within"][b].values()]
    put("EthreeExactAllLo", min(exact_all))
    put("EthreeExactAllHi", max(exact_all))
    put("EthreeExactN", len(exact_all), "{:d}")
    forms = json.loads((RES / "e3_formulas.json").read_text())["results"]
    for f, key in zip(forms, ("DL", "HS", "Big")):
        put(f"Ethree{key}DeffNaive", f["naive"], "{:.3f}")
        put(f"Ethree{key}DeffKnown", f["known_baseline"], "{:.3f}")
        put(f"Ethree{key}DeffRefined", f["b1_no_runin"], "{:.3f}")
        put(f"Ethree{key}DeffRunIn", f["b1_runin"], "{:.3f}")
        put(f"Ethree{key}DeffHetero", f["b1_no_runin_vs_heterogeneous_arms"], "{:.3f}")
    arm = [v["ratio"] for c in cells for v in c["arms"].values()]
    put("EthreeArmLo", min(arm))
    put("EthreeArmHi", max(arm))
    return cells


def table2(dl, hs):
    s1, s2 = dl["S1_primary_outcome_B1"], dl["S2_outcome_24hour_B1"]
    h = hs["log_steps30"]

    def f(d, nd=2):
        return f"{d['estimate']:.{nd}f} ({d['se']:.{nd}f})"
    rows = [
        ("Drink Less, 8--9\\,pm opens", f(s1["M"]), f(s1["gamma7"]), f(s1["C7"]), f(s1["total"]), "29"),
        ("Drink Less, 24-hour opens", f(s2["M"]), f(s2["gamma7"]), f(s2["C7"]), f(s2["total"]), "29"),
        ("HeartSteps, log steps (zero-imputed)", f(h["M"], 1), f(h["curve"]["pointwise"][7], 1),
         f(h["C"]["7"], 1), f(h["curve"]["pointwise"][-1], 1), "25"),
    ]
    lines = ["\\begin{tabular}{lcccc}", "\\toprule",
             "Trial, outcome & $\\hat M=\\hat\\Gamma(0)$ & $\\hat\\Gamma(7)$ & $\\hat C_7$ & $\\hat\\Gamma(m_{\\max})$ \\\\", "\\midrule"]
    for r in rows:
        lines.append(" & ".join(r[:5]) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    (PAPER / "table2.tex").write_text("\n".join(lines) + "\n")


def main():
    PAPER.mkdir(exist_ok=True)
    dl = drinkless()
    hs = heartsteps()
    sims()
    design()
    table2(dl, hs)
    out = ["% generated by scripts/make_tables.py from results/*.json; do not edit"]
    out += [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in sorted(macros.items())]
    (PAPER / "numbers.tex").write_text("\n".join(out) + "\n")
    print(len(macros), "macros")


if __name__ == "__main__":
    main()

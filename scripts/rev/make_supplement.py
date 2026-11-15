"""Write SUPPLEMENT.md (archive only): full EXP-A and EXP-C tables, EXP-B simulation by world,
EXP-D and EXP-F details. Generated from results/rev/*.json."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REV = ROOT / "results" / "rev"


def load(name):
    p = REV / f"{name}.json"
    return json.loads(p.read_text())["results"] if p.exists() else None


def load2(name):
    p = REV.parent / "rev2" / f"{name}.json"
    return json.loads(p.read_text())["results"] if p.exists() else None


def worlds(out):
    s = load("expA_world_spec")
    out += ["## World specification of E1-E3 (paper Section 5)", "", "Common: " + "; ".join(f"{k}: {v}" for k, v in s["common"].items()), "",
            "| world | beta0 | beta1 | kappa | lambda | gated | trend |", "| --- | --- | --- | --- | --- | --- | --- |"]
    for w, v in s["worlds"].items():
        out.append(f"| {w} | {v['beta0']} | {v['beta1']} | {v['kappa']} | {v['lam']} | {v['gated']} | {v['trend']} |")
    for e in ("E1", "E2", "E3"):
        out += ["", f"{e}: " + "; ".join(f"{k} = {v}" for k, v in s[e].items())]
    out.append("")


def expA(out):
    d = load("expA_calibrated")
    out += ["## E4 (code: expA) — Drink-Less-calibrated worlds (all cells; paper Table 4)", "",
            "Targets: " + ", ".join(f"{k} = {v:.4g}" for k, v in d["targets"].items()) + ".", "",
            "| λ (calibration) | a0 | sa | c | β0 | β1 | all targets within tolerance | clipped |",
            "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for lam, c in d["calibration"].items():
        p = c["params"]
        out.append(f"| {lam} | {p['a0']:.3f} | {p['sa']:.3f} | {p['c']:.4f} | {p['b0']:.4f} | {p['b1']:.4f} | {c['all_within']} | {100 * c['clipped_fraction']:.1f}% |")
    out += ["", "| mech | memory | r | κ or δ | M | C7 | V′ | clip % | FD z | power V′<0 B0/B1/B2 (%) | coverage V′ B1 (%) | P(Γ̂(7) CI>0) B1 (%) | n80 B1 / B2 | C7 < DL lower bound |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for c in d["cells"]:
        if "truth" not in c:
            out.append(f"| {c['mechanism']} | {c['memory']} | {c['r']} | not reachable in search range | | | | | | | | | | |")
            continue
        t, R = c["truth"], c["results"]
        pw = "/".join(f"{100 * R[b]['power_V_negative_one_sided']['rate']:.0f}" for b in ("B0", "B1", "B2"))
        n80 = "/".join("—" if R[b]["n80_V_negative"] is None or c["r"] <= 1 else f"{R[b]['n80_V_negative']:,.0f}" for b in ("B1", "B2"))
        out.append(f"| {c['mechanism']} | {c['memory']} | {c['r']} | {c['solve']['x']:.4f} | {t['M']:.2f} | {t['C7']:.2f} | {t['V']:.2f} | "
                   f"{100 * c['clipped_fraction']:.0f} | {c['fd']['z_vs_truth']:.1f} | {pw} | {100 * R['B1']['V']['coverage']:.1f} | "
                   f"{100 * R['B1']['prob_G7_ci_above_zero']['rate']:.0f} | {n80} | {c['excluded_by_drinkless_7day']} |")
    out.append("")


def expB(out):
    s = load("expB_sim")
    if s is None:
        return
    out += ["## E5 (code: expB) — estimator comparison in simulation (500 replications per world, n = 349, T = 30)", ""]
    for w, v in s["worlds"].items():
        out += [f"### {w}", "", "truth: " + ", ".join(f"{k} = {x:.3f}" for k, x in v["truth"].items()), "",
                "| estimator | target | bias/SD | emp. SD | mean SE | coverage (%) |", "| --- | --- | --- | --- | --- | --- |"]
        for e, r in v["summary"].items():
            for k, x in r.items():
                out.append(f"| {e} | {k} | {x['bias_over_sd']:.3f} | {x['emp_sd']:.3f} | {x['mean_se']:.3f} | {100 * x['coverage']:.1f} |")
        out.append("")


def expC(out):
    d = load("expC")
    out += ["## E6 (code: expC) — variance law robustness (full table; paper Table 5)", "", "```latex"]
    out += (ROOT / "paper" / "tables" / "rev" / "expC.tex").read_text().splitlines()
    out += ["```", ""]


def expDF(out):
    d = load("expD")
    out += ["## HeartSteps recording indicator (code: expD)", "",
            f"Observation rate on available decisions: sent {d['observation_rate']['available_sent']:.4f}, not sent {d['observation_rate']['available_not_sent']:.4f}; "
            f"paired difference {d['person_paired_rate_difference']['estimate']:.4f} [{d['person_paired_rate_difference']['lo']:.4f}, {d['person_paired_rate_difference']['hi']:.4f}].", ""]
    for b, g in d["gamma_R"].items():
        out.append(f"- {b}: " + "; ".join(f"Γ̂({m}) = {v['estimate']:.2f} [{v['lo']:.2f}, {v['hi']:.2f}]" for m, v in g.items()))
    out += ["", f"Interpretation applied: {d['interpretation']}", ""]
    f = load("expF")
    out += ["## Distal-effect cross-check (code: expF)", "", "Status: specified before it was run but not in ANALYSIS_PLAN.md; exploratory. " f"Definition: {f['definition']}.",
            f"Weighting: {f['dcee_weighting']}.", f"dcee V′ = {f['dcee_V']['estimate']:.3f} (SE {f['dcee_V']['se']:.3f}); "
            f"score B0 {f['score']['B0']['estimate']:.2f} (SE {f['score']['B0']['se_t']:.2f}); score B2 {f['score']['B2']['estimate']:.3f} (SE {f['score']['B2']['se_t']:.3f}).", ""]
    for b, c in f["comparison"].items():
        out.append(f"- {b} − dcee: {c['difference']:.3f}, paired bootstrap 95% CI [{c['lo']:.3f}, {c['hi']:.3f}] → agree = {c['agree']}")
    out += ["", f"Diagnostic (added after the comparison): {f['diagnostic']['note']}", ""]
    fx, fs, cv = load2("b2_fixed"), load2("b2_fold_sensitivity"), load2("b2_dcee_coverage")
    if fx is not None:
        h = fx["heartsteps_distal"]
        out += ["### B2 with the fixed person-fold map (numbers printed in the paper)", "",
                f"Folds: persons ordered by SHA-256(\"20261115:id\"), assigned round-robin to 5 folds (`pgrad.baselines.person_folds`). "
                f"B2 = {h['score_B2']['estimate']:.3f} (SE {h['score_B2']['se_t']:.3f}); B2 − dcee = {h['difference']:.3f}, "
                f"paired bootstrap 95% CI [{h['comparison']['lo']:.3f}, {h['comparison']['hi']:.3f}]. The first run (seeded permutation) gave "
                f"{f['comparison']['B2']['difference']:.3f} [{f['comparison']['B2']['lo']:.3f}, {f['comparison']['B2']['hi']:.3f}].", "",
                f"Fold sensitivity (20 further fold seeds): B2 − dcee from {fs['hs_diff']['min']:.2f} to {fs['hs_diff']['max']:.2f}; "
                f"CI excludes 0 for {fs['hs_diff_ci_excludes_0']['count']} of {fs['hs_diff_ci_excludes_0']['of']}. Drink Less Γ̂(29) with B2: fold SD "
                f"{fs['V']['sd']:.3f} = {fs['V']['sd_over_se']:.2f} × SE.", "",
                f"Re-randomized sharp null ({cv['draws']} draws, B = {cv['n_boot']}): mean difference {cv['diff_mean']:.3f} (MC SE {cv['diff_mean_mc_se']:.3f}); "
                f"paired CI covers 0 in {100 * cv['diff_ci_coverage_of_0']:.1f}%; B2 t-interval covers 0 in {100 * cv['b2_t_ci_coverage']:.1f}%. "
                "Measurability audit: `results/rev2/b2_distal_audit.md`.", ""]
    jk = load2("hs_jackknife")
    if jk is not None:
        out += ["## HeartSteps leave-one-person-out influence (baseline B1)", "",
                "| outcome rule | m | estimate | SE (= jackknife SE) | largest single-person shift | persons to halve |", "| --- | --- | --- | --- | --- | --- |"]
        for rule, v in jk.items():
            if not isinstance(v, dict):
                continue
            for m, r in v.items():
                out.append(f"| {rule} | {m} | {r['estimate']:.1f} | {r['se_t']:.1f} | {100 * r['max_single_person_shift_fraction']:.0f}% | {r['persons_to_halve']} |")
        out.append("")


def main():
    out = ["# Supplement (code archive only)", "", "Paper labels E4, E5, E6 correspond to the code names expA, expB, expC. Generated by `scripts/rev/make_supplement.py` from `results/rev/*.json`.", ""]
    for f in (worlds, expA, expB, expC, expDF):
        f(out)
    (ROOT / "SUPPLEMENT.md").write_text("\n".join(out) + "\n")
    print("SUPPLEMENT.md written")


if __name__ == "__main__":
    main()

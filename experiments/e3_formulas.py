"""Design-law quantities from the formulas (no simulation): effective separations."""
from common import load_config
from pgrad import design as D
from pgrad.results import write_results


def main():
    cfg = load_config("e3_design")
    p, r = cfg["p"], cfg["tau2"] / cfg["sigma2"]
    out = []
    for n, T in cfg["sizes"]:
        T0 = int(round(T * cfg["runin_frac"]))
        m = T - 1
        out.append(dict(
            n=n, T=T, T0=T0, m=m,
            naive=D.delta_eff(p, m),
            known_baseline=D.delta_eff(p, m, T, None),
            b1_no_runin=D.delta_eff(p, m, T, 0, r),
            b1_runin=D.delta_eff(p, m, T, T0, r),
            b1_no_runin_vs_heterogeneous_arms=D.delta_eff(p, m, T, 0, r, arms_heterogeneity=True)))
    print(write_results("e3_formulas", dict(source="configs/e3_design.yaml"), out))


if __name__ == "__main__":
    main()

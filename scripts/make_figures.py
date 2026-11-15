"""All paper figures, built only from results/*.json."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES, FIG = ROOT / "results", ROOT / "figures" / "rev"  # revised figures; submitted originals stay in figures/
C1, C2, C3 = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"

plt.rcParams.update({
    "font.family": "serif", "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.5, "lines.linewidth": 1.5,
    "savefig.dpi": 300, "savefig.bbox": "tight", "pdf.fonttype": 42,
})


def load(name):
    return json.loads((RES / f"{name}.json").read_text())["results"]


def curve_panel(ax, block, color, label, scale=1.0):
    pw = block["curve"]["pointwise"]
    band = block["curve"]["band"]
    m = np.array([x["m"] for x in pw])
    est = np.array([x["estimate"] for x in pw]) / scale
    lo = np.array([x["lo"] for x in pw]) / scale
    hi = np.array([x["hi"] for x in pw]) / scale
    ax.fill_between(m, np.array(band["lo"]) / scale, np.array(band["hi"]) / scale, color=color, alpha=0.12, lw=0)
    ax.fill_between(m, lo, hi, color=color, alpha=0.25, lw=0)
    ax.plot(m, est, color=color, label=label)
    ax.axhline(0, color=INK2, lw=0.6)
    ax.axhline(est[0], color=color, lw=0.8, ls=":")


def fig1():
    dl, hs = load("e4_drinkless"), load("e5_heartsteps")
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.1))
    curve_panel(axes[0], dl["S1_primary_outcome_B1"], C1, "8-9 pm open")
    axes[0].set_title("Drink Less: 8–9 pm opens")
    curve_panel(axes[1], dl["S2_outcome_24hour_B1"], C2, "24-hour open")
    axes[1].set_title("Drink Less: 24-hour opens")
    curve_panel(axes[2], hs["log_steps30"], C3, "log steps")
    axes[2].set_title("HeartSteps: log steps, 30 min")
    for ax in axes[:2]:
        ax.set_xlabel("window m (days; 1 decision/day)")
    axes[2].set_xlabel("window m (decisions; 5/day)")
    axes[0].set_ylabel(r"$\hat\Gamma(m)$ per unit $p$")
    axes[0].annotate(r"$M=\hat\Gamma(0)$", xy=(1, dl["S1_primary_outcome_B1"]["M"]["estimate"]),
                     xytext=(8, 6.2), fontsize=7, color=INK2, arrowprops=dict(arrowstyle="-", color=INK2, lw=0.5))
    fig.savefig(FIG / "fig1_horizon_curves.pdf")
    plt.close(fig)


def fig2():
    r = load("e2_signmap")["grid"]
    lams = sorted({c["lam"] for c in r})
    fig, ax = plt.subplots(figsize=(3.3, 2.2))
    styles = dict(zip(lams, ["-", "--", "-.", ":"]))
    shades = dict(zip(lams, ["#86b6ef", "#3987e5", "#1c5cab", "#0d366b"]))
    for lam in lams:
        cs = sorted([c for c in r if c["lam"] == lam], key=lambda c: c["kappa"])
        k = [c["kappa"] for c in cs]
        ax.plot(k, [c["V"] for c in cs], color=shades[lam], ls=styles[lam], label=fr"$V'$, $\lambda$={lam}")
        ax.plot(k, [c["M"] for c in cs], color=shades[lam], ls=styles[lam], lw=0.8, marker="o", ms=2.5)
        for c in cs:
            if c["sign_reversal"] and c["detect_V_negative"] and c["detect_M_positive"]:
                ax.plot(c["kappa"], c["V"], marker="s", ms=4, mfc="none", mec=C2, mew=1)
    ax.axhline(0, color=INK2, lw=0.6)
    ax.set_xlabel(r"burden coefficient $\kappa$")
    ax.set_ylabel("per unit p (30 decisions)")
    from matplotlib.lines import Line2D
    h, l = ax.get_legend_handles_labels()
    h += [Line2D([], [], color=INK2, lw=0.8, marker="o", ms=2.5),
          Line2D([], [], ls="none", marker="s", ms=4, mfc="none", mec=C2)]
    l += ["myopic M (dotted markers)", "reversal detectable, n=349"]
    ax.legend(h, l, loc="center left", bbox_to_anchor=(1.0, 0.5), frameon=False)
    fig.savefig(FIG / "fig2_sign_map.pdf")
    plt.close(fig)


def fig3():
    cells = load("e3_design")
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.2), sharey=False)
    for ax, (n, T) in zip(axes, [(349, 30), (1000, 100)]):
        for T0, ls in ((0, "-"), (int(round(T * 0.25)), "--")):
            c = next(x for x in cells if x["n"] == n and x["T"] == T and x["T0"] == T0)
            b1 = c["within"]["B1"]
            ms = sorted(int(m) for m in b1)
            tag = "no run-in" if T0 == 0 else "run-in T/4"
            x = [m + 1 for m in ms]
            ax.plot(x, [b1[str(m)]["emp_var"] for m in ms], color=C1, ls=ls, marker="o", ms=3,
                    label=f"MRT, simulated ({tag})")
            ax.plot(x, [b1[str(m)]["exact"] for m in ms], color=INK2, ls=ls, lw=0.8,
                    label=f"exact law, eq. 3 ({tag})")
            if T0 == 0:
                ax.plot(x, [b1[str(m)]["prop3"] for m in ms], color=C3, ls=":", lw=1.2, label="naive approximation (eq. 2)")
                for d, col in (("0.1", C2), ("0.3", "#b5481c")):
                    ax.axhline(c["arms"][d]["emp_var"], color=col, lw=1, label=fr"rate arms $\delta$={d}")
        ax.set_yscale("log")
        ax.set_xscale("log")
        ax.set_xlabel("window length m + 1")
        ax.set_title(f"n = {n}, T = {T}")
    axes[0].set_ylabel(r"Var of per-decision $\hat V'$")
    axes[1].legend(loc="center left", bbox_to_anchor=(1.0, 0.5), frameon=False)
    fig.savefig(FIG / "fig3_design_variance.pdf")
    plt.close(fig)


def fig4():
    s5 = load("e4_drinkless")["S5_between_arm"]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 1.9), sharey=True, gridspec_kw=dict(wspace=0.08))
    for ax, out, title in zip(axes, ("eve", "anyday"), ("8–9 pm opens (30-day total)", "same-day use (30-day total)")):
        o = s5[out]
        rows = [("between-arm secant\n(MRT vs no-notif. arm)", o["secant_slope"], o["secant_slope_se"], C2),
                ("myopic M (MRT only)", o["myopic"]["estimate"], o["myopic"]["se"], C1),
                (r"$\Gamma(7)$ (MRT only)", o["gamma7"]["estimate"], o["gamma7"]["se"], C1),
                ("total V' (MRT only)", o["total"]["estimate"], o["total"]["se"], C1)]
        y = np.arange(len(rows))[::-1]
        for yi, (lab, e, s, col) in zip(y, rows):
            ax.errorbar(e, yi, xerr=1.96 * s, fmt="o", color=col, ms=4, capsize=2, lw=1.2)
        ax.set_yticks(y)
        if out == "eve":
            ax.set_yticklabels([r[0] for r in rows])
        ax.axvline(0, color=INK2, lw=0.6)
        ax.set_title(title)
        ax.set_xlabel("change in 30-day total per unit p")
        ax.grid(axis="y", visible=False)
    fig.savefig(FIG / "fig4_external_check.pdf")
    plt.close(fig)


if __name__ == "__main__":
    FIG.mkdir(exist_ok=True)
    for f in (fig1, fig2, fig4):
        f()
    if (RES / "e3_design.json").exists():
        fig3()
    print("figures written to", FIG)

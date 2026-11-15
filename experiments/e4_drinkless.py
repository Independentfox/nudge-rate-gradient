"""E4: horizon curve on the Drink Less MRT, following ANALYSIS_PLAN.md (commit 02612c7)."""
import numpy as np
import pandas as pd
from scipy import stats

from common import load_config
from pgrad.baselines import make_baseline
from pgrad.estimator import carryover, contribution_matrix, gamma_curve, gamma_hat
from pgrad.io_drinkless import arm_ids, daily_from_sessions, load_mrt, load_sessions
from pgrad.ope import incremental_derivative
from pgrad.results import get_logger, write_results
from pgrad.scores import categorical_score, rate_score
from pgrad.wcls import wcls

NAME = "e4_drinkless"
P = 0.6


def boot_se(G, n_boot, seed):
    rng = np.random.default_rng(seed)
    n = len(G)
    counts = rng.multinomial(n, np.full(n, 1 / n), size=n_boot)
    return (counts @ G / n).std(0, ddof=1)


def curve_block(S, Y, base, ms, cfg, seed):
    cur = gamma_curve(S, Y, ms, base, n_boot=cfg["n_boot"], seed=seed)
    T = Y.shape[1]
    c7 = carryover(S, Y, 7, base)
    M, tot = cur["pointwise"][0], cur["pointwise"][-1]
    return dict(curve=cur, M=M, gamma7=cur["pointwise"][7], total=tot, C7=c7,
                C_total=carryover(S, Y, T - 1, base),
                per_day=dict(M=M["estimate"] / T, total=tot["estimate"] / T))


def weekday_matrix(meta, D):
    dl = pd.to_datetime(D.set_index("ID").downloaded_at, format="%d/%m/%Y %H:%M")
    start = dl.reindex(meta["ids"]).dt.normalize().to_numpy()
    days = meta["day"]
    return ((pd.DatetimeIndex(start).day_of_week.to_numpy()[:, None] + days) % 7).astype(int)


def main():
    cfg = load_config(NAME)
    log = get_logger(NAME)
    I, A, Pm, Y, meta = load_mrt("primary_outcome")
    n, T = Y.shape
    ms = list(range(T))
    S = rate_score(I, A, P)
    b1 = make_baseline("B1", Y)
    res = dict(n=n, T=T, missing_rate=float(np.isnan(Y).mean()))
    within = float(np.nanvar(Y, axis=1, ddof=1).mean())
    res["variance_components"] = dict(sigma2=within, tau2=float(np.nanmean(Y, 1).var(ddof=1) - within / T))

    # Primary: C7 with B1
    c7 = carryover(S, Y, 7, b1)
    M = gamma_hat(S, Y, 0, b1)
    crit = stats.t.ppf(0.975, n - 1)
    c7["t"] = c7["estimate"] / c7["se"]
    c7["p_value"] = float(2 * stats.t.sf(abs(c7["t"]), n - 1))
    c7["mde_80"] = float((crit + stats.norm.ppf(0.8)) * c7["se"])
    c7["contains_0"] = bool(c7["lo"] <= 0 <= c7["hi"])
    c7["contains_minus_M"] = bool(c7["lo"] <= -M["estimate"] <= c7["hi"])
    c7["uninformative"] = c7["contains_0"] and c7["contains_minus_M"]
    res["primary"] = dict(C7=c7, M=M)
    log.info("PRIMARY C7=%s M=%s", c7, M)

    # S1 horizon curve
    res["S1_primary_outcome_B1"] = curve_block(S, Y, b1, ms, cfg, cfg["seed"])

    # S2 24-hour outcome
    Y24 = load_mrt("outcome_24hour")[3]
    res["S2_outcome_24hour_B1"] = curve_block(S, Y24, make_baseline("B1", Y24), ms, cfg, cfg["seed"] + 1)

    # S3 content arms (categorical score), primary outcome
    K, Q = meta["frame"].subversion.map({"Z": 0, "Y": 1, "X": 2}).to_numpy().reshape(n, T), meta["Q"]
    res["S3_content"] = {}
    for k, label in ((1, "standard"), (2, "new"), (0, "none")):
        Sk = categorical_score(I, K, Q, k)
        res["S3_content"][label] = {str(m): gamma_hat(Sk, Y, m, b1) for m in (0, 7, T - 1)}
        res["S3_content"][label]["C7"] = carryover(Sk, Y, 7, b1)

    # S4 negative control: before-8pm use cannot respond to the same day's 8pm randomisation
    B8 = load_mrt("before_8pm")[3]
    bb8 = make_baseline("B1", B8)
    lag0 = wcls(I, A, P, B8, 0)
    res["S4_negative_control"] = dict(
        lag0_gamma=gamma_hat(S, B8, 0, bb8), lag0_wcls=lag0,
        curve=gamma_curve(S, B8, ms, bb8, n_boot=0)["pointwise"])

    # S5 external check against the randomised no-notification arm
    sess = load_sessions()
    arms, D = arm_ids()
    daily = {a: daily_from_sessions(sess, arms[a], T) for a in ("mrt", "none", "standard")}
    mrt_check = daily_from_sessions(sess, meta["ids"], T)
    agree = float((mrt_check["eve"] == Y).mean())
    s5 = dict(agreement_with_primary=agree, arms={a: len(arms[a]) for a in arms})
    if agree >= 0.95:
        for out in ("eve", "anyday"):
            y_m = daily["mrt"][out].sum(1)
            y_0 = daily["none"][out].sum(1)
            diff = y_m.mean() - y_0.mean()
            se = np.sqrt(y_m.var(ddof=1) / len(y_m) + y_0.var(ddof=1) / len(y_0))
            Yo = mrt_check[out]
            bo = make_baseline("B1", Yo)
            s5[out] = dict(
                mean_total_mrt=float(y_m.mean()), mean_total_none=float(y_0.mean()),
                between_arm_diff=float(diff), between_arm_diff_se=float(se),
                secant_slope=float(diff / P), secant_slope_se=float(se / P),
                myopic=gamma_hat(S, Yo, 0, bo), total=gamma_hat(S, Yo, T - 1, bo),
                gamma7=gamma_hat(S, Yo, 7, bo),
                daily_mean_mrt=daily["mrt"][out].mean(0).tolist(),
                daily_mean_none=daily["none"][out].mean(0).tolist(),
                daily_mean_standard=daily["standard"][out].mean(0).tolist())
    res["S5_between_arm"] = s5

    # S6 total-effect moderation by day since download (Corollary 2)
    x = (meta["day"] - 15.5) / 8.66
    S_eta1 = I * (A - P) * x
    res["S6_moderation"] = dict(
        per_unit_eta1={str(m): gamma_hat(S_eta1, Y, m, b1) for m in (0, 7, T - 1)},
        C_total=carryover(S_eta1, Y, T - 1, b1))
    early = (meta["day"] <= 15).astype(float)
    res["S6_moderation"]["exploratory_early_late"] = {
        lab: {str(m): gamma_hat(S * msk, Y, m, b1) for m in (0, 7, T - 1)}
        for lab, msk in (("days_1_15", early), ("days_16_30", 1 - early))}

    # S7 sensitivity
    wd = weekday_matrix(meta, D)
    sens = {}
    for b in ("B0", "B2", "B3"):
        base = make_baseline(b, Y, A, I, weekday=wd, seed=cfg["seed"]) if b == "B2" else make_baseline(b, Y)
        sens[b] = dict(M=gamma_hat(S, Y, 0, base), gamma7=gamma_hat(S, Y, 7, base),
                       total=gamma_hat(S, Y, T - 1, base), C7=carryover(S, Y, 7, base))
    S3d, Y3d = S[:, 3:], Y[:, 3:]
    b3d = make_baseline("B1", Y3d)
    sens["drop_days_1_3"] = dict(M=gamma_hat(S3d, Y3d, 0, b3d), C7=carryover(S3d, Y3d, 7, b3d),
                                 total=gamma_hat(S3d, Y3d, Y3d.shape[1] - 1, b3d))
    G = contribution_matrix(S, Y, [0, 7, T - 1], b1)
    d7 = G[:, 1] - G[:, 0]
    sens["bootstrap_se"] = dict(M=float(boot_se(G[:, :1], cfg["n_boot"], 7)[0]),
                                C7=float(boot_se(d7[:, None], cfg["n_boot"], 8)[0]),
                                total=float(boot_se(G[:, 2:], cfg["n_boot"], 9)[0]))
    res["S7_sensitivity"] = sens

    # S8 cross-checks
    prox = wcls(I, A, P, Y, 0, controls=[b1])
    res["S8_crosscheck"] = dict(
        wcls_proximal=prox, gamma0_per_decision=M["estimate"] / (n * T / n),
        incremental=[incremental_derivative(I, A, P, Y, delta=d, p_ref=P) for d in (1.1, 1.25)])

    print(write_results(NAME, cfg, res))
    log.info("done")


if __name__ == "__main__":
    main()

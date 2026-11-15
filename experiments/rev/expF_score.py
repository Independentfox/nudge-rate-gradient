"""EXP-F (REV-024): score-function estimate of V'(p) for a distal outcome in HeartSteps V1,
and comparison with T-bar x the marginal DCEE from MRTAnalysis::dcee (run in expF_dcee.R).

Not in ANALYSIS_PLAN.md; chosen in revision (plan default).
  prepare : build results/rev/expF_data/{decisions.csv, boot_ids.csv}; score estimates
  combine : read the R output and write results/rev/expF.json
Calendar study day of a decision = (decision.index.nogap + offset_u) // 5, offset_u the
person's modal (slot - 1 - index) mod 5; this agrees with the Jawbone day labels for all
7,145 decisions that have Jawbone minutes.
"""
import json
import sys
import time

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common_rev import ROOT, RES_REV, exp_seed, load_config, save
from pgrad.io_heartsteps import RAW, load_suggestions

NAME = "expF"
DATA = RES_REV / "expF_data"


def build(cfg):
    s = load_suggestions().copy()
    ok = s["sugg.decision.slot"].between(1, 5)
    off = ((s.loc[ok, "sugg.decision.slot"] - 1 - s.loc[ok, "t"]) % 5).groupby(s.loc[ok, "user.index"]).agg(
        lambda v: v.mode().iloc[0])
    s["cday"] = (s["t"] + s["user.index"].map(off)) // 5          # 0-based calendar study day
    d0, d1 = cfg["decision_days"]
    s = s[(s.cday >= d0 - 1) & (s.cday <= d1 - 1)].copy()
    s["avail"] = s.avail.astype(bool).astype(int)
    s["A"] = ((s.send == True) & (s.avail == 1)).astype(int)  # noqa: E712  sends while unavailable -> A = 0
    s["prev_log30"] = np.log(s["jbsteps30pre.zero"].fillna(0).to_numpy() + 0.5)
    s["y30"] = np.log(s["jbsteps30.zero"].to_numpy() + 0.5)
    jb = pd.read_csv(RAW / "jbsteps.csv", usecols=["user.index", "steps", "study.day.nogap"])
    a0, a1 = cfg["distal_days"]
    jb = jb[(jb["study.day.nogap"] >= a0 - 1) & (jb["study.day.nogap"] <= a1 - 1)]
    daily = jb.groupby(["user.index", "study.day.nogap"]).steps.sum()
    ydist = np.log(daily + 0.5).groupby(level=0).mean().rename("Y_dist")
    ndays = daily.groupby(level=0).size().rename("distal_days_observed")
    users_all = np.sort(load_suggestions()["user.index"].unique())
    excluded = sorted(set(users_all) - set(ydist.index))
    s = s[s["user.index"].isin(ydist.index)].merge(ydist, left_on="user.index", right_index=True)
    s = s.sort_values(["user.index", "t"]).rename(columns={"user.index": "id"})
    s["dec"] = s.t.astype(int)
    cols = ["id", "dec", "cday", "avail", "A", "prev_log30", "y30", "Y_dist"]
    return s[cols].reset_index(drop=True), excluded, ndays


def h_features(df):
    """H_t-measurable features per decision: index, previous-30-min log steps, running mean
    of past 30-min log steps (0 before the first), cumulative sends, running availability."""
    g = df.groupby("id", sort=False)
    run = g.y30.transform(lambda v: v.shift().expanding().mean()).fillna(0.0)
    cum_a = g.A.transform(lambda v: v.shift().fillna(0).cumsum())
    cum_av = g.avail.transform(lambda v: v.shift().expanding().mean()).fillna(1.0)
    return np.column_stack([df.dec, df.prev_log30, run, cum_a, cum_av]).astype(float)


def score_estimates(df, cfg, X, folds_seed, ids_order):
    """Per-person contributions g_i = sum_t s_t (Y_dist - b_t), for b = 0 and cross-fitted ridge."""
    p = cfg["p"]
    s = df.avail.to_numpy() * (df.A.to_numpy() - p) / (p * (1 - p))
    y = df.Y_dist.to_numpy()
    ids = df.id.to_numpy()
    fold_of = dict(zip(ids_order, np.random.default_rng(folds_seed).permutation(len(ids_order)) % cfg["n_folds"]))
    fold = np.array([fold_of[i] for i in ids])
    b2 = np.zeros(len(df))
    av = df.avail.to_numpy() == 1
    for f in range(cfg["n_folds"]):
        tr, te = (fold != f) & av, fold == f
        model = make_pipeline(StandardScaler(), Ridge(alpha=cfg["ridge_alpha"]))
        model.fit(X[tr], y[tr])
        b2[te] = model.predict(X[te])
    out = {}
    for name, b in (("B0", np.zeros(len(df))), ("B2", b2)):
        out[name] = pd.Series(s * (y - b)).groupby(ids).sum().reindex(ids_order).to_numpy()
    nav = pd.Series(av.astype(float)).groupby(ids).sum().reindex(ids_order).to_numpy()
    return out, nav


def prepare():
    cfg = load_config(NAME)
    DATA.mkdir(parents=True, exist_ok=True)
    df, excluded, ndays = build(cfg)
    ids = np.sort(df.id.unique())
    X = h_features(df)
    ss = exp_seed("expF").spawn(2)
    g, nav = score_estimates(df, cfg, X, ss[0], ids)
    rng = np.random.default_rng(ss[1])
    boot = rng.integers(0, len(ids), size=(cfg["n_boot"], len(ids)))
    df.to_csv(DATA / "decisions.csv", index=False)
    pd.DataFrame(ids[boot]).to_csv(DATA / "boot_ids.csv", index=False)
    meta = dict(n=int(len(ids)), excluded_users_no_distal_steps=[int(u) for u in excluded],
                n_decisions=int(len(df)), n_available=int(df.avail.sum()),
                distal_days_observed=dict(min=int(ndays.min()), median=float(ndays.median()), max=int(ndays.max())),
                Nbar=float(nav.mean()))
    est = {}
    for name, gi in g.items():
        bs = np.array([gi[b].mean() for b in boot])
        est[name] = dict(estimate=float(gi.mean()), se_t=float(gi.std(ddof=1) / np.sqrt(len(gi))),
                         se_boot=float(bs.std(ddof=1)))
        np.save(DATA / f"score_boot_{name}.npy", bs)
    np.save(DATA / "nbar_boot.npy", np.array([nav[b].mean() for b in boot]))
    (DATA / "score.json").write_text(json.dumps(dict(meta=meta, score=est), indent=1))
    print(json.dumps(dict(meta=meta, score=est), indent=1))


def dcee_as_score(cfg, folds_seed=None):
    """dcee (lm nuisance, default weights) is algebraically the score estimator with baseline
    b_t = (1-p) mu1(H_t) + p mu0(H_t), mu_a = OLS of Y_dist on (1, dec, prev_log30) among rows
    with A = a (all rows, as in MRTAnalysis stage 1). In-sample fit reproduces dcee exactly;
    folds_seed gives the same baseline cross-fitted by person (diagnostic)."""
    df = pd.read_csv(DATA / "decisions.csv")
    p = cfg["p"]
    X = np.column_stack([np.ones(len(df)), df.dec, df.prev_log30])
    y, A = df.Y_dist.to_numpy(), df.A.to_numpy()
    ids_order = np.sort(df.id.unique())
    if folds_seed is None:
        fold = np.zeros(len(df), int)
        nf = 1
    else:
        fold_of = dict(zip(ids_order, np.random.default_rng(folds_seed).permutation(len(ids_order)) % cfg["n_folds"]))
        fold = df.id.map(fold_of).to_numpy()
        nf = cfg["n_folds"]
    b = np.zeros(len(df))
    for f in range(nf):
        tr = (fold != f) if nf > 1 else np.ones(len(df), bool)
        te = (fold == f) if nf > 1 else np.ones(len(df), bool)
        mu = [X[te] @ np.linalg.lstsq(X[tr & (A == a)], y[tr & (A == a)], rcond=None)[0] for a in (0, 1)]
        b[te] = (1 - p) * mu[1] + p * mu[0]
    s = df.avail.to_numpy() * (A - p) / (p * (1 - p))
    g = pd.Series(s * (y - b)).groupby(df.id.to_numpy()).sum().reindex(ids_order).to_numpy()
    return dict(estimate=float(g.mean()), se_t=float(g.std(ddof=1) / np.sqrt(len(g))))


def combine():
    t0 = time.time()
    cfg = load_config(NAME)
    sc = json.loads((DATA / "score.json").read_text())
    r = json.loads((DATA / "dcee_out.json").read_text())
    res = dict(label="not in ANALYSIS_PLAN.md; chosen in revision (plan default)", definition=cfg["distal_outcome"],
               data=sc["meta"], score=sc["score"], dcee=r["fit"], r_versions=r["versions"],
               dcee_weighting=r.get("weighting_note", ""))
    V_dcee = r["fit"]["estimate"]
    res["dcee_V"] = dict(estimate=V_dcee, se=r["fit"]["se"], beta=r["fit"]["beta"], beta_se=r["fit"]["beta_se"],
                         multiplier_rows_per_person=r["fit"]["tbar_rows"],
                         note="V' = Tbar_rows x beta; the plan's N-bar (available decisions) does not match "
                              "dcee's default weighting and is not used")
    bb = np.array([np.nan if v is None else v for v in r.get("boot_V", [])], float)
    res["comparison"] = {}
    for name in ("B0", "B2"):
        sb = np.load(DATA / f"score_boot_{name}.npy")
        diff_est = sc["score"][name]["estimate"] - V_dcee
        entry = dict(difference=diff_est)
        if len(bb) == len(sb):
            ok = np.isfinite(bb)
            d = sb[ok] - bb[ok]
            entry.update(boot_reps_used=int(ok.sum()), se_boot=float(d.std(ddof=1)),
                         lo=float(np.quantile(d, 0.025)), hi=float(np.quantile(d, 0.975)), paired=True)
        else:
            se = float(np.hypot(sc["score"][name]["se_boot"], r["fit"]["se"]))
            entry.update(se_unpaired=se, lo=diff_est - 1.96 * se, hi=diff_est + 1.96 * se, paired=False,
                         note="correlation between the estimators ignored")
        entry["agree"] = bool(entry["lo"] <= 0 <= entry["hi"])
        res["comparison"][name] = entry
    res["diagnostic"] = dict(
        note=("dcee with lm nuisance and default weights equals the score estimator with baseline "
              "(1-p) mu1_hat + p mu0_hat (in-sample OLS); the two estimates differ only through their baselines"),
        dcee_reproduced_in_python=dcee_as_score(cfg),
        dcee_baseline_crossfitted_by_person=dcee_as_score(cfg, exp_seed("expF").spawn(3)[2]),
        label="diagnostic added after seeing the disagreement; the pre-set comparison above is unchanged")
    print(save(NAME, cfg, res, t0))


if __name__ == "__main__":
    {"prepare": prepare, "combine": combine}[sys.argv[1]]()

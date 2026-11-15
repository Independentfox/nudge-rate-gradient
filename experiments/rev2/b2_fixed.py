"""FIN-003: one fixed-seed B2 used for every printed B2 number.

Drink Less (8-9 pm and 24-hour opens): B2 as in ANALYSIS_PLAN.md (ridge on H_t features incl.
weekday), folds from pgrad.baselines.person_folds(ID, 5, 20261115); Gamma_hat(m) for all m, C7.
HeartSteps distal cross-check: the same fold rule applied to the EXP-F B2 (features and ridge
unchanged), compared with dcee using the stored paired bootstrap (boot_ids.csv, dcee_out.json).
Sensitivity: the same estimates under 20 alternative fold seeds.

Outputs: results/rev2/b2_folds.json, b2_fixed.json, b2_fold_sensitivity.json
"""
import json
import time

import numpy as np
import pandas as pd
from common_rev2 import RES_REV2, load_config, save
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from e4_drinkless import weekday_matrix
from expF_score import DATA as F_DATA
from expF_score import h_features
from pgrad.baselines import make_baseline, person_folds
from pgrad.estimator import carryover, contribution_matrix, gamma_hat
from pgrad.io_drinkless import arm_ids, load_mrt
from pgrad.scores import rate_score

P_HS = 0.6


def drinkless_b2(outcome, fold_seed, cfg, all_m=True):
    I, A, P, Y, meta = load_mrt(outcome)
    T = Y.shape[1]
    _, D = arm_ids()
    wd = weekday_matrix(meta, D)
    fold = person_folds(meta["ids"], cfg["n_folds"], fold_seed)
    base = make_baseline("B2", Y, A, I, weekday=wd, fold=fold, n_folds=cfg["n_folds"], alpha=cfg["ridge_alpha"])
    S = rate_score(I, A, P)
    ms = list(range(T)) if all_m else [0, 7, T - 1]
    out = dict(gamma={str(m): gamma_hat(S, Y, m, base) for m in ms}, C7=carryover(S, Y, 7, base))
    return out, dict(zip([str(i) for i in meta["ids"]], fold.tolist()))


def heartsteps_b2(fold_seed, cfg, with_boot=True):
    df = pd.read_csv(F_DATA / "decisions.csv")
    X = h_features(df)
    ids_order = np.sort(df.id.unique())
    fold_of = dict(zip(ids_order, person_folds(ids_order, cfg["n_folds"], fold_seed)))
    fold = df.id.map(fold_of).to_numpy()
    y, av = df.Y_dist.to_numpy(), df.avail.to_numpy() == 1
    s = df.avail.to_numpy() * (df.A.to_numpy() - P_HS) / (P_HS * (1 - P_HS))
    b2 = np.zeros(len(df))
    for f in range(cfg["n_folds"]):
        tr, te = (fold != f) & av, fold == f
        model = make_pipeline(StandardScaler(), Ridge(alpha=cfg["ridge_alpha"]))
        model.fit(X[tr], y[tr])
        b2[te] = model.predict(X[te])
    g = pd.Series(s * (y - b2)).groupby(df.id.to_numpy()).sum().reindex(ids_order).to_numpy()
    est = dict(estimate=float(g.mean()), se_t=float(g.std(ddof=1) / np.sqrt(len(g))))
    r = json.loads((F_DATA / "dcee_out.json").read_text())
    V_dcee = r["fit"]["estimate"]
    out = dict(score_B2=est, dcee_V=V_dcee, difference=est["estimate"] - V_dcee)
    if with_boot:
        pos = {u: k for k, u in enumerate(ids_order)}
        boot = pd.read_csv(F_DATA / "boot_ids.csv").to_numpy()
        bidx = np.vectorize(pos.get)(boot)
        sb = g[bidx].mean(1)
        bb = np.array([np.nan if v is None else v for v in r["boot_V"]], float)
        ok = np.isfinite(bb)
        d = sb[ok] - bb[ok]
        out["score_B2"]["se_boot"] = float(sb.std(ddof=1))
        out["comparison"] = dict(boot_reps_used=int(ok.sum()), se_boot=float(d.std(ddof=1)),
                                 lo=float(np.quantile(d, 0.025)), hi=float(np.quantile(d, 0.975)))
        out["comparison"]["agree"] = bool(out["comparison"]["lo"] <= 0 <= out["comparison"]["hi"])
    return out, {str(k): int(v) for k, v in fold_of.items()}


def main():
    t0 = time.time()
    cfg = load_config("b2_fixed")
    seed = cfg["fold_seed"]
    res, folds = {}, {}
    for o in cfg["drinkless_outcomes"]:
        res[f"drinkless_{o}"], folds[f"drinkless_{o}"] = drinkless_b2(o, seed, cfg)
    res["heartsteps_distal"], folds["heartsteps_distal"] = heartsteps_b2(seed, cfg)
    (RES_REV2 / "b2_folds.json").write_text(json.dumps(dict(
        rule="persons ordered by SHA-256('seed:id'), assigned round-robin to 5 folds", seed=seed, folds=folds), indent=1))
    print(save("b2_fixed", cfg, res, t0))

    t1 = time.time()
    alt = [seed + k for k in range(1, cfg["alt_fold_seeds"] + 1)]
    rows = dict(C7=[], V=[], hs_B2=[], hs_diff=[])
    hs_ci = []
    for s_ in alt:
        d, _ = drinkless_b2("primary_outcome", s_, cfg, all_m=False)
        rows["C7"].append(d["C7"]["estimate"])
        rows["V"].append(d["gamma"]["29"]["estimate"])
        h, _ = heartsteps_b2(s_, cfg)
        rows["hs_B2"].append(h["score_B2"]["estimate"])
        rows["hs_diff"].append(h["difference"])
        hs_ci.append(dict(seed=s_, lo=h["comparison"]["lo"], hi=h["comparison"]["hi"], agree=h["comparison"]["agree"]))
    p = res["drinkless_primary_outcome"]
    se_ref = dict(C7=p["C7"]["se"], V=p["gamma"]["29"]["se"], hs_B2=res["heartsteps_distal"]["score_B2"]["se_t"],
                  hs_diff=res["heartsteps_distal"]["comparison"]["se_boot"])
    sens = {k: dict(values=v, sd=float(np.std(v, ddof=1)), min=float(min(v)), max=float(max(v)),
                    se_fixed_seed=se_ref[k], sd_over_se=float(np.std(v, ddof=1) / se_ref[k])) for k, v in rows.items()}
    sens["hs_diff_ci_by_seed"] = hs_ci
    sens["hs_diff_ci_excludes_0"] = dict(count=sum(not c["agree"] for c in hs_ci), of=len(hs_ci))
    sens["rule"] = "FIN-003: if sd/SE of Gamma_hat(29) > 0.25, state fold variability in Section 6"
    sens["fold_seeds"] = alt
    print(save("b2_fold_sensitivity", cfg, sens, t1))


if __name__ == "__main__":
    main()

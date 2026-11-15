"""EXP-F macros (called by scripts/rev/make_macros.py)."""


def run(put, load, REV, TAB):
    d = load(REV / "expF.json")
    if d is None:
        return
    put("ExpFN", d["data"]["n"], "{:d}")
    put("ExpFRVersion", d["r_versions"]["MRTAnalysis"], "{}")
    put("ExpFDcee", d["dcee_V"]["estimate"])
    put("ExpFDceeSE", d["dcee_V"]["se"])
    put("ExpFRepro", d["diagnostic"]["dcee_reproduced_in_python"]["estimate"], "{:.4f}")
    put("ExpFDceeFour", d["dcee_V"]["estimate"], "{:.4f}")
    fixed = load(REV.parent / "rev2" / "b2_fixed.json")
    if fixed is not None:   # FIN-003: B2 with the fixed person-fold map
        h = fixed["heartsteps_distal"]
        d["score"]["B2"] = dict(estimate=h["score_B2"]["estimate"], se_t=h["score_B2"]["se_t"])
        d["comparison"]["B2"] = dict(difference=h["difference"], lo=h["comparison"]["lo"], hi=h["comparison"]["hi"])
    for b, k in (("B0", "Bzero"), ("B2", "Btwo")):
        put(f"ExpFScore{k}", d["score"][b]["estimate"], "{:.1f}" if b == "B0" else "{:.2f}")
        put(f"ExpFScore{k}SE", d["score"][b]["se_t"], "{:.1f}" if b == "B0" else "{:.2f}")
        c = d["comparison"][b]
        put(f"ExpFDiff{k}", c["difference"], "{:.1f}" if b == "B0" else "{:.2f}")
        put(f"ExpFDiff{k}Lo", c["lo"], "{:.1f}" if b == "B0" else "{:.2f}")
        put(f"ExpFDiff{k}Hi", c["hi"], "{:.1f}" if b == "B0" else "{:.2f}")

# contents of ANALYSIS_PLAN.md (commit 02612c7, SHA-256 6534677f…df47a)

**Primary (single confirmatory) test**
- Estimand C₇ = Γ(7) − Γ(0) for Y = app opened 8–9 pm (`primary_outcome`), rate score s_t = (A_t − 0.6)/(0.6·0.4), baseline **B1** (running mean of the person's past Y; 0 on day 1), paired person-level differences g_i(7) − g_i(0), t reference with 348 df, two-sided α = 0.05.
- Informativeness rule, verbatim: "Report whatever the sign. If the 95% CI contains both 0 and −M̂, label the result "uninformative" and give the minimum detectable C₇ at 80% power."

**Secondary (descriptive)**: S1 horizon curve m = 0..29 with pointwise t intervals and person-bootstrap sup-t band (B = 2,000, seed 20261116); S2 24-hour outcome (`outcome_24hour`, 8 pm day t to 8 pm day t+1); S3 content (standard vs new message, categorical scores, m = 0, 7, 29); S4 negative control (`before_8pm`, lag 0); S5 external check against the randomized no-notification arm from Dataset C ("any session 8–9 pm" and "any session that day"; agreement with Dataset A ≥ 95% required; secant (Ȳ_MRT − Ȳ_none)/0.6 compared with M̂ and V̂′, descriptive); S6 day-in-study moderation (Corollary 2); S7 sensitivity (B0, B2, B3; drop days 1–3; bootstrap vs t SE); S8 cross-checks (WCLS proximal effect; incremental-intervention finite difference at odds 1.1 and 1/1.1).

**Not in the plan**: the DCEE (distal-effect) cross-check; the early/late split (listed as a deviation in Appendix A); the variance-components calculation used for the τ²/σ² ≈ 0.16 explanation (descriptive, added after review).

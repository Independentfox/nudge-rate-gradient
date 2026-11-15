# ANALYSIS_PLAN: Drink Less MRT (E4), committed before any outcome column is loaded

Written 2026-11-14. The commit hash of this file is recorded in the paper's appendix. Until this file is committed, only design columns have been read: ID, days_since_download, treatment, subversion, prob_A, prob_B, and trialVersion in Dataset D. No outcome values have been read.

## Data

- **Source:** OSF https://osf.io/w3szp/ ("MRT: optimising the notification policy to improve engagement"; Garnett, Bell, Perski, Potts, Qian), with the data dictionary "FINAL Data Dictionary for 4 shared datasets".
- **Dataset A:** the MRT arm, 349 persons × 30 days = 10,470 rows. Daily 8 pm randomisation: none with probability 0.4, standard message (subversion Y) 0.3, new message (X) 0.3. The probability of sending any message is p = 0.6. Design confirmed from prob_A and prob_B.
- **Dataset C:** start of app sessions for all three randomised policies: 1 = standard (fixed daily notification at 11 am), n = 120; 2 = MRT, n = 349; 3 = no notification, n = 97.
- **Availability:** every MRT person-day was randomised, so I = 1 everywhere.
- **Variables:** i = ID, t = days_since_download (1..30), A_t = treatment, P_t = 0.6.

## Primary analysis (the single confirmatory test)

- **Estimand:** C₇ = Γ(7) − Γ(0). This is the carryover from days t+1..t+7 in the derivative of expected total 8–9 pm engagement, with respect to the daily sending probability at the trial policy.
- **Outcome:** Y_t = primary_outcome (opened the app between 8 and 9 pm on day t).
- **Score:** the binary rate family, s_t = (A_t − 0.6)/(0.6 · 0.4).
- **Estimator:** person contributions g_i(m) as in handoff section 2, with **baseline B1** (person's running mean of past Y; 0 on day 1, since no pre-randomisation outcome exists). C₇ is estimated from the paired per-person differences g_i(7) − g_i(0).
- **Inference:** person-level SE, a t reference with 348 df, and a two-sided test at α = 0.05.
- **Reporting:** report whatever the sign. If the 95% CI contains both 0 and −M̂, label the result "uninformative" and give the minimum detectable C₇ at 80% power.

## Secondary analyses (descriptive, with CIs; no further confirmatory tests)

- **S1. Horizon curve.** Γ̂(m) for m = 0..29 with B1, pointwise t intervals and a person-bootstrap sup-t band (B = 2,000, seed 20261116). Report M̂ = Γ̂(0), Γ̂(7), V̂′ = Γ̂(29), and per-day versions (÷30).
- **S2. Second return.** Y_t = outcome_24hour (any app open from 8 pm on day t to 8 pm on day t+1). This is registered here as the 24-hour engagement field of the handoff. Same estimands as S1.
- **S3. Content.** Categorical scores for the standard and the new message, each perturbing that arm against proportional shrinkage of the others (q = 0.4/0.3/0.3), with Γ̂(m) at m = 0, 7, 29.
- **S4. Negative control.** Y_t = before_8pm (use before 8 pm on day t) at lag 0. It precedes the day-t randomisation, so the Δ = 0 term must be ≈ 0. A clear departure signals a coding or alignment error. Lagged terms (Δ ≥ 1) are valid outcomes and are reported.
- **S5. External check against randomised policies.** From Dataset C, build the daily outcomes "any session 8–9 pm" and "any session that day" for every person in arms 2 (MRT) and 3 (no notification), days 1..30.
  - First, check that the reconstructed 8–9 pm outcome for MRT persons matches Dataset A's primary_outcome. Report the agreement rate; if it is below 95%, do not use S5.
  - Compare the observed between-arm secant slope (Ȳ_MRT − Ȳ_none)/0.6, summed over days, with the MRT-internal local slopes M̂ (myopic) and V̂′ (total).
  - This is descriptive: the secant and the derivative differ by curvature. The design comparison of policies 1 vs 3 is not used, because it changes the time of day and the message.
- **S6. Total-effect moderation (Corollary 2).** Gradient in η₁ for p_t = expit(η₀ + η₁ x_t), with x_t = (days_since_download − 15.5)/8.66. The score is (A_t − 0.6)·x_t (per unit η, at the trial policy). Compare its total version (m = 29) with its myopic version (m = 0).
- **S7. Sensitivity.**
  - Baselines B0, B2 (5-fold cross-fitted ridge on H_t features, including weekday when derivable) and B3 (valid only if effects vanish beyond m).
  - Drop days 1–3.
  - Person bootstrap SE versus the sandwich/t SE.
- **S8. Cross-checks.**
  - The WCLS marginal proximal effect on the difference scale (Boruvka et al. 2018) must equal Γ̂(0)/(number of decisions) up to the regression-versus-design denominator.
  - Incremental-intervention finite difference at odds 1.1 and 1/1.1.

## Missing data

- None expected in Dataset A's outcomes; if any, report the rate and apply the handoff rule: sum over observed entries and scale k.
- Persons who disengage still contribute 0s. App opens are recorded passively, so no-use is an observed 0.

## Deviations

Any deviation from this plan is listed in the paper's appendix table "Deviations from the committed plan".

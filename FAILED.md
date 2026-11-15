# Failed, skipped or uninformative

Paper labels: E1–E3 (Section 5), E4–E6 (= code expA–expC). Every number below is in the named JSON.

| Item | Status | Detail |
| --- | --- | --- |
| Naive variance approximation, eq. (2) | **Failed** | E3: the simulated/approximate variance ratio reaches 5.4 (B1, full horizon) and 2.58 (B2, m ≤ 19), outside the pre-set tolerance [0.5, 2]. The exact null-variance law (Proposition 2, eq. 3) replaces it, with ratios in [0.87, 1.10] over 60 cells. `results/e3_design.json`. |
| Closed form (3) beyond i.i.d. noise (E6) | Failed outside i.i.d. | The general display of Proposition 2 holds within [0.97, 1.04] in all 32 settings. The closed form (3) understates the variance at long windows by up to 1.9× (AR 0.3), 4.1× (AR 0.6) and 6.3× (drift). The paper limits (3) to i.i.d. noise. `results/rev/expC.json`. |
| Run-in at T/4 under drift (T = 210) and for short windows (E6) | Does not pay | Net precision per person-day is 0.94–0.95 under drift at (37, 210), and below 1 for m = 7 under AR(0.6). |
| E4 calibrated reversals | Partly unreachable | With the Drink Less base rate (0.036): no target was reachable at λ = 0.5 (calibration itself clips 30% of person-days there); r = 2 was unreachable at λ ∈ {0.9, 0.97} and ρ = 0.9; one reversal world (λ = 0.97, r = 1.5) is degenerate (92% clipped) and is not excluded by the observed 7-day interval. Table 4; all cells in `SUPPLEMENT.md`. |
| Distal-effect cross-check (`MRTAnalysis::dcee`) | Mixed | Not in ANALYSIS_PLAN.md. `dcee` equals our score estimator with baseline (1−p)μ̂₁+pμ̂₀ (reproduced to 4 decimals). B0 is too imprecise to test agreement. B2 lies below `dcee` under all 22 fold splits run (difference −2.40 to −0.86); its paired CI excludes 0 for 2 of them, including the first. The paired bootstrap is calibrated under a re-randomized null (coverage 97%). Source not identified. `results/rev/expF.json`, `results/rev2/b2_fixed.json`, `b2_fold_sensitivity.json`, `b2_dcee_coverage.json`. |
| HeartSteps carryover | Uninformative | Γ̂(25) = −88 (SE 123). The full-horizon estimate is sensitive to missing-step handling: −1100 (SE 729) zero-imputed; −1269 (SE 519) with missing counts dropped. Suggestions do not detectably change whether steps are recorded (90.7% vs 91.0%), so tracker wear does not explain the drop-rule estimate. No single person moves it by more than 18% (`results/rev2/hs_jackknife.json`). Not interpreted. |
| Drink Less: total gradient for same-day use | Uninformative | V̂′ = 0.58 (SE 3.86). The between-arm contrast is more precise (SE 1.60). |
| Duolingo analysis (planned extra dataset) | Closed, not attempted | No user identifier linking rows into trajectories was confirmed in the released data, so the analysis was not attempted (no heuristic linkage). |
| Curvature V″ | Not done | Not needed for any claim. |
| Drink Less Dataset B | Not parsed | Grouped tibble with POSIXlt list-columns; pyreadr and rdata both fail. Not needed (Dataset C reproduces the outcomes 100%). |

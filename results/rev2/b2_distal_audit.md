# FIN-011 step 1: measurability audit of the distal-outcome B2 path

Code audited: `experiments/rev/expF_score.py` (`build`, `h_features`, `score_estimates`) and the fixed-fold re-run in `experiments/rev2/b2_fixed.py` (`heartsteps_b2`).

| Requirement | Finding |
| --- | --- |
| No A_t in the features for decision t | Met. Features are the decision index, `prev_log30` (steps in the 30 min *before* the decision), the running mean of earlier `y30`, cumulative sends `shift().cumsum()` (sends before t only) and running availability `shift()` (before t only). |
| No outcomes after t | Met up to a timing caveat. The running mean uses `y30` of decisions before t (shifted by one). `y30` of decision t−1 counts steps in the 30 min after decision t−1, which can overlap decision t when the two are less than 30 min apart. That happens for 9 of 7,568 consecutive decision pairs (recorded `sugg.decision.utime` gaps; some are negative, i.e. clock irregularities). **Sensitivity:** a running mean lagged by two decisions gives B2 = −2.575 (SE 3.00) vs −2.762 (SE 2.98) (`results/rev2/b2_dcee_coverage.json`, `observed`). Immaterial. |
| No data from days 36–42 in the features | Met. Decision rows are restricted to days 1–35 in `build`; days 36–42 enter only through the target `Y_dist`. |
| Folds split by person | Met. Fold is a function of the person ID (`pgrad.baselines.person_folds`; previously a seeded permutation of person IDs). |
| Nothing fitted on the held-out person | Met. `StandardScaler` and `Ridge` sit in one pipeline fitted on training-fold rows only; the held-out fold is only predicted. |

**Conclusion:** no violation that changes the estimate. Re-randomization check (`results/rev2/b2_dcee_coverage.json`): under a sharp null built by redrawing A_t ~ Bernoulli(0.6) at available decisions (500 draws), the B2 − dcee difference has mean −0.015 (Monte Carlo SE 0.039), and the paired bootstrap 95% CI covers 0 in 97.2% of draws. The bootstrap does not under-cover. The handoff rule (coverage ≥ 90% and audit clean) therefore keeps the wording "we did not identify the source".

**Fold sensitivity** (`results/rev2/b2_fold_sensitivity.json`), which matters more:
- With the fixed fold map (seed 20261115), the difference is −1.89, paired CI [−4.03, 0.17].
- The first run's split gave −2.40 [−4.86, −0.46].
- Over 20 further splits, the difference ranges from −2.06 to −0.86 (SD 0.37 = 0.34 × its bootstrap SE), and the CI excludes 0 in 1 of the 20.

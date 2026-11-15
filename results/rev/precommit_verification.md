# was the Drink Less analysis plan committed before any outcome was read?

**Conclusion: PASS, with one qualification.** The plan was committed before any code that reads an outcome column was committed or run, and before any outcome value was displayed. The data files had been loaded whole into memory (the R reader loads all columns) to list column names and types and to tabulate design columns; no outcome value was printed, summarized or analysed before the commit.

## Plan commit
- Commit `02612c7` ("Commit Drink Less ANALYSIS_PLAN before loading outcomes; E1/E2 configs and runner"), author and commit date 2026-11-14 01:17:34 UTC.
- SHA-256 of `ANALYSIS_PLAN.md` at `02612c7`: `6534677f805a3a3644c8ac788d7ed41d0851d44ff07ea6f3ecf9eccc727df47a`.
- The file is unchanged since (identical SHA-256 at HEAD; `git diff 02612c7 HEAD -- ANALYSIS_PLAN.md` is empty).

## First outcome-reading code
- `pgrad/io_drinkless.py` and `experiments/e4_drinkless.py` first appear in commit `a922536`, 2026-11-14 01:19:49 UTC (2 min 15 s after the plan commit). No earlier commit contains code that reads `primary_outcome`, `outcome_24hour`, `before_8pm` or the Dataset C session times.

## Interactive commands before the plan commit (from the session command log)
| Time (UTC) | Command | What was displayed |
| --- | --- | --- |
| 01:14:53–01:15:00 | download the four public `.rds` files and the data dictionary from OSF w3szp | file names and sizes |
| 01:15:30 | read the data dictionary | variable definitions (no data) |
| 01:15:45–01:15:58 | load each dataset to list columns | shape and column names/types only |
| 01:16:08–01:16:30 | attempt to parse Dataset B | parse errors; column names and R object types |
| 01:17:00 | tabulate design columns of Dataset A (ID, days_since_download, treatment, subversion, prob_A, prob_B) and arm sizes from Dataset D | treatment × subversion counts; probabilities; 349 IDs × 30 days; arm sizes 349/120/97 |
| 01:17:34 | **commit `02612c7`** | — |
| 01:17:58 onward | load outcomes; reconstruct Dataset C outcomes; run E4 | outcome summaries |

## Qualifications for the paper's wording
1. The trial's proximal results had been published (Bell et al. 2023) and were read during the prior-art check before the plan was written. The plan protects against our own analytic flexibility on these data, not against prior knowledge of the published proximal results.
2. The plan was committed in a private repository; its hash is verifiable from the released archive (the file and its SHA-256), not from a public timestamped registry.
3. The distal-effect (DCEE) cross-check is **not** in `ANALYSIS_PLAN.md`; it was specified before it was run, and Appendix A says so.

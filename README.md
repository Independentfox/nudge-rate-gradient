# Code and evidence for "Should the AI Nudge More? Micro-Randomized Trials Identify the Total Rate Gradient, Not Just the Proximal Effect"

Manav Punjabi and Devanshi Gupta (equal contribution), Indian Institute of Technology Roorkee.
CALE-AI 2027 workshop (Evaluating AI Interventions: Causal and Longitudinal Human Effects), AAAI-27, Montréal.
The camera-ready paper is `paper/paper.pdf`.

```bibtex
@inproceedings{punjabi2027nudge,
  title     = {Should the {AI} Nudge More? Micro-Randomized Trials Identify the Total Rate Gradient, Not Just the Proximal Effect},
  author    = {Punjabi, Manav and Gupta, Devanshi},
  booktitle = {CALE-AI 2027: Evaluating AI Interventions: Causal and Longitudinal Human Effects (AAAI-27 Workshop)},
  year      = {2027},
  note      = {Non-archival}
}
```

Every number, table and figure in the paper is produced by the code here from the stored results in `results/`.

## Setup
```
python3.11 -m venv .venv && .venv/bin/pip install -r requirements-lock.txt   # exact versions used
.venv/bin/python -m pytest -q                                                # all tests, about 1 min
```
The distal-effect cross-check also needs R ≥ 4.2 with `MRTAnalysis` (0.4.1 used; `logs/expF_R_session.txt`).

## Data (public; not redistributed)
- **Drink Less MRT**: OSF project https://osf.io/w3szp/ (files `FINAL Dataset_A.rds` … `_D.rds`) → `data/raw/drinkless/`. No licence is posted on the OSF project; see `data/DRINKLESS_TERMS.txt`.
- **HeartSteps V1**: `git clone https://github.com/klasnja/HeartStepsV1 data/raw/heartsteps` (CC BY 4.0).

## Pre-specified analysis
`ANALYSIS_PLAN.md` is the Drink Less analysis plan exactly as committed before any outcome column was read (SHA-256 `6534677f805a3a3644c8ac788d7ed41d0851d44ff07ea6f3ecf9eccc727df47a`). `results/rev/precommit_verification.md` records the order of events; `results/rev/plan_contents_summary.md` lists what the plan fixed.

## Reproduce everything from the stored results (no data needed)
```
.venv/bin/python scripts/make_tables.py        # paper/numbers.tex, paper/table2.tex
.venv/bin/python scripts/rev/make_macros.py    # paper/numbers_rev.tex, paper/tables/rev/*.tex
.venv/bin/python scripts/cr/make_macros_cr.py  # paper/numbers_cr.tex (camera-ready checks)
.venv/bin/python scripts/make_figures.py       # figures/rev/fig1-fig4
sh scripts/build_paper.sh                      # paper/paper.pdf (needs pdflatex, bibtex)
.venv/bin/python scripts/rev/trace_revised.py  # checks every number in the PDF against the generated files
```

## Re-run the experiments (raw data needed for the two trial analyses, the E5 data part and the HeartSteps/AUDIT/distal diagnostics)
| Paper item | Command | Output |
| --- | --- | --- |
| E1 identification | `cd experiments && ../.venv/bin/python e1_identity.py` | `results/e1_identity.json` |
| E2 sign map (Fig. 1) | `cd experiments && ../.venv/bin/python e2_signmap.py` | `results/e2_signmap.json` |
| E3 variance law (Fig. 2) | `cd experiments && ../.venv/bin/python e3_design.py && ../.venv/bin/python e3_formulas.py` | `results/e3_*.json` |
| Drink Less (Table 2, Figs 3-4) | `cd experiments && ../.venv/bin/python e4_drinkless.py` | `results/e4_drinkless.json` |
| HeartSteps (Table 2, Fig. 3) | `cd experiments && ../.venv/bin/python e5_heartsteps.py` | `results/e5_heartsteps.json` |
| E4 calibrated reversals (Table 4) | `.venv/bin/python experiments/rev/expA_calibrated.py` | `results/rev/expA_*.json` |
| E5 estimator comparison (Table 3) | `.venv/bin/python experiments/rev/expB_estimators.py drinkless` and `... sim` | `results/rev/expB_*.json` |
| E6 variance robustness (Table 5) | `.venv/bin/python experiments/rev/expC_variance_robustness.py` | `results/rev/expC.json` |
| HeartSteps recording indicator (Section 6) | `.venv/bin/python experiments/rev/expD_hs_missingness.py` | `results/rev/expD.json` |
| AUDIT moderation (App. A) | `.venv/bin/python experiments/rev/expE_moderation.py` | `results/rev/expE.json` |
| Distal-effect cross-check (App. A) | `.venv/bin/python experiments/rev/expF_score.py` (calls `expF_dcee.R`) | `results/rev/expF.json` |
| One fixed-fold B2 for every printed B2 number; fold sensitivity (Section 6, Table 3, App. A) | `cd experiments/rev2 && ../../.venv/bin/python b2_fixed.py` | `results/rev2/b2_fixed.json`, `b2_fold_sensitivity.json` |
| B2 vs `dcee` under a re-randomized null (App. A) | `cd experiments/rev2 && ../../.venv/bin/python b2_dcee_coverage.py` | `results/rev2/b2_dcee_coverage.json`; audit `results/rev2/b2_distal_audit.md` |
| HeartSteps leave-one-person-out influence (App. A) | `cd experiments/rev2 && ../../.venv/bin/python hs_jackknife.py` | `results/rev2/hs_jackknife.json` |
| HeartSteps randomization test and days 1-2 run-in sensitivity (Section 6, App. A) | `cd experiments/cr && ../../.venv/bin/python hs_randomization.py` | `results/cr/hs_randomization.json` |
| B2 vs `dcee` with B2 averaged over 21 fold splits (App. A) | `cd experiments/cr && ../../.venv/bin/python b2_dcee_avg.py` (after `expF_score.py prepare`) | `results/cr/b2_dcee_avg.json` |

The paper's labels E4, E5 and E6 correspond to the code names expA, expB and expC. The scripts `e4_drinkless.py` and `e5_heartsteps.py` are the two trial analyses (Section 6), not E4/E5. The person-level inputs of the distal cross-check (`results/rev/expF_data/`) are built from the HeartSteps files by `expF_score.py prepare` and are not shipped.

Configs (seeds, grids, sizes) are in `configs/`, `configs/rev/`, `configs/rev2/` and `configs/cr/`. Each result JSON holds its config, git commit, library versions and, for later runs, SHA-256 fingerprints of the code that produced it (`code_sha256`); timestamps are in the `.provenance.json` sidecars. `SUPPLEMENT.md` holds the full E4 and E6 tables, the E5 simulation by world and the distal cross-check details. `results/rev2/data_terms.md` records the data licences as stated at source. Analyses that failed or were uninformative are listed in `FAILED.md`.

## Layout
`pgrad/` estimators, scores, baselines, simulators (`sim.py`, `sim_binary.py`), variance law (`design.py`), WCLS (`wcls.py`), loaders; `experiments/`, `experiments/rev/`, `experiments/rev2/` and `experiments/cr/`; `configs/`; `scripts/` (tables, macros, figures, traces); `tests/`; `results/`; `figures/rev/`; `paper/`.

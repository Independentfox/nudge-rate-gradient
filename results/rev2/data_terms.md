# FIN-002: data terms as stated at source (checked 2026-11-15)

| Dataset | Source | Licence stated at source | Check |
| --- | --- | --- | --- |
| HeartSteps V1 | github.com/klasnja/HeartStepsV1 | **CC BY 4.0** ("Creative Commons Attribution 4.0 International"; repository `LICENSE` file; GitHub API `spdx_id: CC-BY-4.0`) | GitHub API `/repos/klasnja/HeartStepsV1/license`, 2026-11-15 |
| Drink Less MRT | osf.io/w3szp ("MRT: optimising the notification policy to improve engagement"), public | **None stated** (OSF API `node_license: null`, no `license` relationship; parent osf.io/q8mua likewise, checked 2026-11-14) | OSF API `/v2/nodes/w3szp/`, 2026-11-15 |

The CC BY 4.0 notices on the two JMIR articles cover the articles, not the OSF files.

**Paper statement (Reproducibility paragraph):** "Both datasets are publicly posted by their trial teams (HeartSteps V1 under CC BY 4.0; Drink Less on OSF, with no licence stated). We use them for secondary analysis only, do not redistribute participant-level data, and collected no new data."

**Archive:**
- No Drink Less participant-level files. Loaders and download instructions only.
- No HeartSteps files either: CC BY 4.0 would permit redistribution with attribution, but loaders plus a `git clone` instruction are sufficient and keep the archive small.
- Checked by `scripts/rev/make_release.sh` and `results/rev2/release_check.md`.

**Author action (optional):** confirm reuse with the Drink Less trial team. If they confirm, append "; reuse was confirmed with the trial team" to the statement.

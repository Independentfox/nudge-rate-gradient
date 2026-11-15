# sample sizes and validity of the external randomized check

Sources: Bell et al. 2023 (JMIR mHealth uHealth 11:e38342) [R], protocol Bell et al. 2020 (JMIR Res Protoc 9(8):e18690) [P], OSF w3szp data dictionary [DD]; details and quotes in `drinkless_protocol_facts.md`.

## Counts
| Arm | Allocated [R] | Withdrew [R, CONSORT] | Analysed [R] | Released data (Dataset D / A) |
| --- | --- | --- | --- | --- |
| MRT (8 pm micro-randomized) | 350 | 1 | 349 | 349 (A: 349 × 30 = 10,470 rows) |
| No notification | 98 | 1 | 97 | 97 |
| Standard, 11 am daily | 121 | 1 | 120 | 120 |

The released files are the trial's final analysis set ([DD]: Dataset D "final analysis set ... (n=566)"). We use every released person. The difference from the allocation counts (350/98/121) is one withdrawal per arm, as reported by the trial.

**Paper sentence:** "We analyse the trial's released analysis set: 349 of the 350 MRT users and 97 of the 98 no-notification users (one withdrawal per arm; Bell et al. 2023)."

## Did MRT users also receive the 11 am notification?
Not stated in one sentence in either paper; strongly implied by the protocol: "we changed the delivery time from 11 am to 8 pm" [P, Abstract]; a single decision point at 8 pm so as not to prompt users "more than once within the day" [P, Introduction]. The no-notification arm received none: "will receive no notification on any day" [P]. Users in any arm could disable notifications in phone settings [P].

**Consequence:** the external check is treated as a randomized contrast between the MRT policy (8 pm sending probability 0.6) and no notifications, i.e. rates 0.6 and 0 at the 8 pm decision, *as implied by the protocol*; the paper states this qualification. The failure path of the plan (MRT users also got 11 am notifications) does not apply on the available evidence.

## Same outcome construction across arms
The 8–9 pm and same-day outcomes for both arms are built by one function (`pgrad.io_drinkless.daily_from_sessions`) from the same Dataset C session starts, the same clock (UK local time, [DD] `tz="Europe/London"`, BST-adjusted [R]) and the same day index (`days_since_download`, 1–30). For MRT users the reconstruction matches Dataset A's `primary_outcome` on 100.0% of person-days; no corresponding check exists for the no-notification arm because Dataset A covers MRT users only.

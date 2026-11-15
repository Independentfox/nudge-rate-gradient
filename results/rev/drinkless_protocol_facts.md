# Drink Less MRT: protocol facts (checked 2026-11-14)

Sources (full text read from PMC XML via NCBI efetch; JMIR articles have no page numbers, so locations are given by section):

- **[R]** Bell L, Garnett C, Bao Y, Cheng Z, Qian T, Perski O, Potts HWW, Williamson E. JMIR mHealth uHealth 2023;11:e38342. doi:10.2196/38342. PMC10337295.
- **[P]** Bell L, Garnett C, Qian T, Perski O, Potts HWW, Williamson E. JMIR Res Protoc 2020;9(8):e18690. doi:10.2196/18690. PMC7442945.
- **[F1]** The CONSORT flow diagram in [R], Figure 1, image mhealth_v11i1e38342_fig1.jpg from PMC. I read it as an image.
- **[DD]** The OSF project w3szp, file "FINAL Data Dictionary for 4 shared datasets .docx" (https://osf.io/download/tgzwb/), plus the OSF API node metadata.

## 1. Sample sizes and exclusions

| Arm | Allocated | Analysed |
|---|---|---|
| MRT (random 8 pm policy) | 350 | 349 |
| Standard policy (11 am) | 121 | 120 |
| No-notification policy | 98 | 97 |
| **Total** | **569** | **566** |

- [F1], CONSORT: 1682 people were assessed for eligibility. 1084 were excluded: 407 did not meet the inclusion criteria and 677 declined.
- 598 were randomized. 29 of them were "Not allocated to any of the interventions due to a technical glitch".
- One user in each arm "Withdrew during the trial (n=1)". "Excluded from analyses (n=0)" in every arm.
- [R] Abstract, Methods: "allocation of 60% of eligible users randomized to the MRT (n=350)"; the parallel arms were "(n=98)" for no notification and "(n=121)" for standard. These are allocation counts.
- [R] Methods, Sample Size: "randomized 598 users in total".
- [R] Results, Recruitment: "We analyzed a total of 566 users."
- [R] Results, Outcomes and Estimation: "349 users were randomized each day for 30 days, resulting in 10,470 measurements".
- **Missing baseline data:** [R] Results, Recruitment says "Data on sex and employment type were not recorded for the 60 users". Missing sex was imputed as female and missing employment as nonmanual (modal imputation). [DD] says "All files include imputed values for missing baseline values (n=60)".
  - **Inconsistency in [R]:** the text gives the per-arm split as "standard arm, n=5; MRT, n=40; and no notification arm, n=5". That adds up to 50.
  - The Table 1 footnote says "standard arm: n=15; MRT: n=40; and no notification arm: n=5". That adds up to 60, so the footnote is consistent.
- [R] does not mention excluding users with no app-use data. The only exclusions are those listed above.
- [DD], Dataset D is the "final analysis set (MRT and two secondary policies) (n=566)".

## 2. Which notifications did each arm receive?

**MRT arm: only the 8 pm micro-randomized notification, with no 11 am default.** Neither paper says this in one explicit sentence. The protocol states it indirectly in two places:

- [P] Abstract, Background: "we changed the delivery time from 11 am to 8 pm"
- [P] Introduction, Aims and Objectives, on why there is a single decision point: "this avoids asking users … to "Please complete your mood and drinking diaries" more than once within the day"

Other supporting evidence:

- [P] Introduction: "We will undertake an MRT, with a single decision point of 8 pm".
- [R] Trial Design describes the MRT policy as "a random policy that varies the content and sequence of the notifications". It lists the 11 am standard message only as the policy of the standard arm.
- In the MRT, the "standard message" (30% probability) was delivered at 8 pm, not at 11 am. [P] Trial Design: "every day at 8 pm … randomized to receive one of three options".

**No-notification arm: no notifications at all.**

- [P] Introduction: "users will receive the standard notification daily at 11 am in one arm and will receive no notification on any day in the other"
- [R] Trial Design: "a no notification policy, a policy that does not send notifications"

**Caveats on what users actually received:**

- [P] Allocation Concealment: "Users were still able to turn off the notifications through their phone settings."
- [R] Participants: "On enrollment in the study, we turned the permission function off within the app." [P] words this as: the standard request to enable notifications at the end of onboarding "was disabled for this trial".

## 3. How the three arms were allocated

- **Ratio:** [P] Assignment of Interventions, Sequence Generation: "At recruitment, 60% of participants will be randomized to the MRT." The remaining participants were "randomly allocated 50:50 to receive no notifications or to receive standard notifications daily at 11 am". That gives 60:20:20 overall.
- [R] Trial Design: "60% of eligible users were randomized to the MRT, and 40% … in equal number to the 2 parallel arms".
- **Timing:** allocation happened once, after onboarding.
  - [R] Participants: "only after the completion of the onboarding process that users were then assessed for eligibility and consequently randomized".
  - Onboarding meant completing the AUDIT and the sociodemographic questions.
  - The recruitment window ran from 2 Jan 2020 to 1 Apr 2020 (app version 2.0.1).
- **Method:** [R] Randomization: "Simple randomization (unstratified and no blocking) was used." An external engineer coded the sequence into the app.
- **Within the MRT:** [R] Trial Design says users were "randomized daily at 8 PM" to one of three options:
  - no notification, 40%
  - standard message, 30%
  - a new-bank message, 30%
  - [P] adds that the probabilities "are fixed across all individuals and do not depend on" time-varying treatment, outcomes or covariates.
  - The realized split was 40.23% none, 29.72% standard and 30.05% new ([R] Outcomes and Estimation).
- **Labelling inconsistency in [P]:** Trial Design calls the no-notification arm "Secondary Arm A" and the standard arm "Secondary Arm B". Sample Size reverses these labels. Avoid citing the arm letters.

## 4. Outcome definitions and time zone

- **Primary proximal outcome:**
  - [R] Methods, Outcomes: "whether the user opened the app (yes or no) in the hour between 8 PM and 9 PM".
  - The same sentence continues "following the randomization of receiving a notification at 8 PM."
  - [P] Primary Outcome (MRT) says the same: "whether the user opens the app in the hour (8 pm to 9 pm) following the randomization".
  - [DD], Dataset A defines "Primary Outcome" as "1: opened the app between 8-9pm that day; 0: did not open the app between 8-9pm that day".
- **24-hour outcome (post hoc, so not in the protocol):**
  - [R] Methods, Outcomes: "opened the app between 8 PM on the day of randomization to 8 PM the following day".
  - [DD] defines "Outcome 24 hour" as "Did the user open the app from 8pm to 8pm next day".
- **What counts as "opening":**
  - [R] Data: "simply opening the app is measured as engagement". Screen views are the raw events.
  - [R] Data: "Clearing or swiping away the notification is not registered as any use".
- **Time zone:**
  - [R] Data: "All time stamps were appropriately adjusted from Coordinated Universal Time to British Summer Time."
  - [DD], Datasets B and C, field Screen_view: "tz= "Europe/London", adjusted for BST as appropriate".
  - Read together, these mean UK local clock time (GMT, or BST once it applied). BST began on 29 Mar 2020, inside the recruitment and follow-up window. That date is my own inference; neither source states it.
- **Day index:** [DD] defines days since download as "Number of days since completing the onboarding process (1 to 30)".

## 5. Licence and reuse terms for the OSF data (project w3szp)

- **No licence is stated.**
  - The OSF API node record for w3szp has `node_license: null`, and the `/license/` endpoint returns "Not found".
  - There is no wiki and no registered DOI.
  - The project is public. It was created on 31 Jan 2022 and last modified on 1 May 2024.
  - Its title is "MRT: optimising the notification policy to improve engagement". Its contributors are Garnett, Bell, Perski, Potts and Qian.
- **Files:**
  - "Published protocol.pdf"
  - In the folder `Data`: "FINAL Data Dictionary for 4 shared datasets .docx" and "FINAL Dataset_A.rds" to "FINAL Dataset_D.rds"
  - Dataset A is the "EMEE final: MRT only" analysis file.
- **What [R] says about the data:** only "The anonymized data sets, including data dictionaries, are publicly available [55]." This appears in Results, Overview. There are no reuse terms.
- The CC BY 4.0 licence printed on both JMIR articles covers the articles, not the OSF datasets.
- **Recommendation:** describe the data as "publicly available on OSF (no explicit licence stated)". Cite the OSF project and [R].

# Status by research question

*12 November 2026 (proposal timeline: week 7 of 8). The numbers are cohort-level aggregates from the runs in
[`experiment_log.md`](experiment_log.md); the code for everything marked "code ready" is described in
[`overnight_analyses.md`](overnight_analyses.md) and runs with `bash scripts/run_remaining_analyses.sh`.*

*Update, 15 November 2026: every coded analysis has now run (experiment log, runs 12 and 13), RQ3 included. Those
results are not written up here yet; the aggregate `summary.json` files are in the team's shared Google Drive folder
(shared only with the three of us).*

## In short

| | Question (proposal) | Status | Evidence |
|---|---|---|---|
| RQ1 | Can we reproduce Hähnel et al.'s fast and slow subtypes on PPMI? | **Answered** | runs 3-6 |
| RQ2 | Are the subtypes equally reliable for men and women (stability, prediction from early visits)? | **Mostly answered**; remaining checks run 15 Nov, not yet written up | runs 4, 8, 11, 12 |
| RQ3 | Do subtypes differ in biomarkers, and do the differences depend on sex? | **Run 15 Nov**, not yet written up | runs 10, 13 |
| RQ4 | Do VaDER and rule-based subtypes split men and women differently? | **Answered** | run 9 |

Minimum deliverable (proposal): reproduced subtypes ✓, by-sex evaluation ✓, biomarker comparison: run 15 Nov
(run 13), still to be written up.

## RQ1: reproduction

- **Result (run 4, full MCMC; the citable run):** 402 patients (135 women, 267 men; Hähnel 409). K = 2 by
  prediction strength (0.725 vs null 0.510). Fast 158 / slow 244, so 39 % fast (Hähnel 18 %). Men 69.6 % of fast,
  64.3 % of slow (Hähnel 73.0 / 65.4). Fast is faster on 7 of 7 outcomes. Subtype prediction AUC 0.685 from baseline
  (Hähnel 0.68) and 0.728 with year 1 (Hähnel 0.79).
- **Verdict:** 5 of 6 pre-set criteria met; the miss is the fast fraction.
- **Why the fast group is bigger:** a hyperparameter search (run 5) finds a Hähnel-sized fast group (15 %, 73 % men)
  as the top of a 3-subtype solution that is less stable (ARI 0.68 vs 0.90). Light and full MCMC agree (runs 3 and 4);
  a random forest does not beat logistic regression (run 6).
- **For the write-up:** the LTJMM is linear, so VaDER's input is the 7 per-outcome slopes (7 numbers per patient).
- **Left (optional):** ON/OFF Part III sensitivity, `rq1_reproduce --ltjmm light --keep-on-part3` (code ready, ~1.5 h).

## RQ2: equal reliability for men and women

- **Stability over VaDER seeds (run 4):** women 99.0 %, men 97.8 %; gap +0.012 [−0.002, +0.025] → **equal**.
- **Predicting the subtype from early visits (run 4):** baseline AUC women 0.574 / men 0.723, gap −0.149
  [−0.273, −0.022]; with year 1 0.636 / 0.763, gap −0.127 [−0.245, −0.009]. Both **inconclusive**: lower for women
  (in all eight model, feature and fit comparisons), but the intervals cross the −0.10 margin.
- **Predicting real decline in held-out patients (run 11, `light` LTJMM; run 8 with `fast` agrees within 0.004):**
  the baseline subtype barely helps (AUC 0.551); predicting decline directly does better (0.625; 0.676 vs 0.759 with
  year 1). Every by-sex gap is **inconclusive** (intervals about ±0.15).
- **Power (synthetic simulations):** with about 105 women (24 rapid) the by-sex intervals are about ±0.15, wider than
  the ±0.10 margin, so "equal" cannot be reached; "inconclusive" is the expected answer at this sample size.
- **Paired test, calibration, risk (run 12a):** direct prediction beats the subtype (with year 1: 0.759 vs 0.676,
  p = 0.009). For real decline women are not worse: 3 of 4 gaps favour women, all inconclusive. With year 1, women
  predicted fast decline rapidly 3.8× as often as other women (men 2.1×).
- **Expanded cohort (run 21, 1,055 patients, 358 women; PR #6):** stability equal (+0.004 [−0.007, +0.014]);
  baseline + year-1 AUC **equal** (0.735 vs 0.743, −0.008 [−0.083, +0.061]); baseline-only AUC gap −0.049
  [−0.131, +0.033], still inconclusive. Checks: fast share flat across follow-up lengths; original 402 keep 92 % of
  their labels.
- **Expanded cohort, prognosis (run 24; 272 women scored, 54 rapid):** all four by-sex gaps within ±0.06 but still
  inconclusive (intervals about ±0.10); with year 1, direct prediction 0.795 (W) vs 0.738 (M). Baseline subtype has no
  signal (AUC 0.52); direct beats subtype with year 1 in both sexes (−0.082, p = 3 × 10⁻⁵).
- **Bootstrap stability (run 12b):** 96.8 %; women slightly more stable than men (+0.019 [+0.002, +0.036]) → equal.
  Fast share lower in women in all 200 resamples (−0.067 [−0.125, −0.034]).

## RQ3: biomarkers by subtype × sex

- **Status:** run with the assay pins (run 13 on Vik's machine; runs 14 and 17 on Maitreyee's, written up in
  `experiment_log.md`). Run 13's numbers still to be compared and used in the report.
- **Result (run 17, VaDER fast vs slow; run 14 rule-based as secondary):** plasma p-tau217 is 14 % higher in fast
  patients (1.14 [1.04, 1.26], q = 0.012, exploratory family), similar in both sexes. SAA: fast patients less often
  positive (OR 0.40 [0.18, 0.89], p = 0.025, q = 0.18), mostly in women (82.5 % vs 97.4 %; about 7 vs 2 negative women).
  Aβ42 lower in fast women (trend, p = 0.057). NfL: no VaDER difference, but higher in rule-based diffuse malignant
  in all three sample types (serum 1.14, q = 0.058). No subtype × sex interaction passes FDR with either labelling.
  Fast women per marker: 35–46 (VaDER) vs 14–17 (rule-based).
  The assay check (run 10) had shown the old patterns would have averaged ABeta40 with ABeta42, two p-tau panels,
  and plasma with serum NfL, and used SAA from any sample type.
- **Fixed in code:** one assay per marker (full-name match; largest baseline group, alternatives listed), SAA from CSF
  only, a lab QC hook, FDR within the primary family (SAA, Aβ42, p-tau, t-tau, NfL) and separately for the exploratory
  one (plasma GFAP, p-tau217).
- **Power (synthetic):** an overall subtype difference of about 0.3 SD is detectable; a subtype × sex interaction must be
  about 0.6-0.8 SD; for SAA (about 88 % positive) only a large drop among fast women.
- **Expanded cohort (run 22):** SAA (24-hour assay, 660 patients): fast patients less often positive, OR 0.31
  [0.18, 0.52], q = 6 × 10⁻⁵, in both sexes; plasma p-tau217 1.16, q = 0.004; serum NfL 1.09, q = 0.076. No sex
  interaction.
- **Assay pins (PR #4):** CSF Aβ42, p-tau and t-tau from PROJECTID 125; plasma NfL and GFAP from the
  "Average (pg/ml)" rows; no QC exclusion (the only lab QC flags belong to assays RQ3 does not use).
- **Left:** compare runs 14 and 17 with run 13 (assays and counts already checked on runs 14 and 17); report text.

## RQ4: VaDER vs rule-based subtypes by sex

- **Result (run 9):** 399 of 402 classified: mild motor-predominant 32 %, intermediate 50 %, diffuse malignant 18 %.
  Diffuse malignant: women 13.5 %, men 19.5 % (gap −0.060 [−0.135, +0.015]). VaDER fast on the same patients: women
  36.1 %, men 41.4 % (gap −0.053 [−0.154, +0.049]). Rule minus VaDER: −0.008 [−0.132, +0.113].
- **Verdict:** no sign that the method changes the sex pattern; both tilt toward men by the same amount (a moderate
  difference cannot be ruled out). The schemes agree weakly (ARI 0.03), but the VaDER-fast share rises from 25 % (mild)
  to 42 % (intermediate) to 59 % (diffuse malignant).
- **Expanded cohort (run 23):** diffuse malignant W − M −0.025 [−0.071, +0.022]; VaDER fast W − M −0.077
  [−0.134, −0.018] (women less often fast); rule minus VaDER +0.052 [−0.018, +0.121], not significant.
- **Tie sensitivity (run 19):** 41 patients sit exactly at a cut-off (mostly MoCA). Counting ties as mild gives
  42 / 40 / 18 % (default 32 / 50 / 18 %; Fereshtehnejad 2017: 53 / 35 / 12 %), so ties explain about half of the gap
  in the mild share; diffuse malignant cannot change with ties. The sex gap is identical under both rules, and the
  rule-minus-VaDER gap is unchanged with run 16's labels (−0.011 [−0.132, +0.105]). RQ4 complete; left: the paper's
  tie convention.

## Beyond the research questions

| Item (proposal) | Status |
|---|---|
| GMM baseline on baseline features | **done** (run 12e): no better than VaDER at baseline (0.546 vs 0.551); VaDER better with year 1 (0.676 vs 0.601, p = 0.007) |
| Real vs synthetic trajectories (generative quality) | **done** (run 12d): whole cohort reproduced (AUC 0.55), subtypes and correlations not; no consistent disadvantage for women |
| SexVaDER and sex-balanced sampling (stretch) | **done** (runs 12c, 20, 25): conditioning on sex has no effect (ARI 0.93–0.98). Sex-balanced sampling seemed to help women with 135 women but not with 358 (expanded cohort: baseline gap widens to −0.12); not recommended |
| Cohort table, time to treatment, LEDD by subtype × sex | **done** (run 12f) except LEDD (not in the download); fast women have shorter follow-up than fast men (5.2 vs 7.0 years) |
| Power simulations | **done** (synthetic): [`sim_detectable_gap.md`](sim_detectable_gap.md), [`sim_power_extra.md`](sim_power_extra.md) |
| Ablations, multimodal VaDER, Transformer encoder (stretch) | not started |
| Midterm report | done (`docs/report/`) |
| Final report (week 8) | draft started (branch `final-report-draft`, `docs/report/final/`); red `\todo`s left |

## Next steps (as of 15 Nov)

1. Write up runs 12 and 13 in `experiment_log.md` and here, from the `summary.json` files.
2. RQ3: check each marker's chosen assay and patient count (experiment log, run 13).
3. Fill the `\todo`s in the final report draft from runs 4, 9, 11 (RQ2; run 8 as its robustness check), 12 and 13.
4. Optional: the `--long` RQ1 ON/OFF rerun (about 1.5 h).

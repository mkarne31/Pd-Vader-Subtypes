# Status by research question

*12 November 2026 (proposal timeline: week 7 of 8). The numbers are cohort-level aggregates from the runs in
[`experiment_log.md`](experiment_log.md); the code for everything marked "code ready" is described in
[`overnight_analyses.md`](overnight_analyses.md) and runs with `bash scripts/run_remaining_analyses.sh`.*

## In short

| | Question (proposal) | Status | Evidence |
|---|---|---|---|
| RQ1 | Can we reproduce Hähnel et al.'s fast and slow subtypes on PPMI? | **Answered** | runs 3-6 |
| RQ2 | Are the subtypes equally reliable for men and women (stability, prediction from early visits)? | **Mostly answered**; checks coded, not run | runs 4, 8 |
| RQ3 | Do subtypes differ in biomarkers, and do the differences depend on sex? | **Not answered**; code fixed, not run | run 10 (assay check only) |
| RQ4 | Do VaDER and rule-based subtypes split men and women differently? | **Answered** | run 9 |

Minimum deliverable (proposal): reproduced subtypes ✓, by-sex evaluation ✓, biomarker comparison ✗ (RQ3 is the
gap: a few minutes of compute once the assays are checked).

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
- **Left (code ready):** paired subtype-vs-direct test and calibration (`rq2_prognosis --rescore` on `rq2_light`,
  seconds); stability over patient bootstrap resamples (`stability_bootstrap`, 10-20 min).

## RQ3: biomarkers by subtype × sex

- **Status:** not run. The assay check (run 10) showed the old patterns would have averaged ABeta40 with ABeta42,
  two p-tau panels, and plasma with serum NfL, and used SAA from any sample type.
- **Fixed in code:** one assay per marker (full-name match; largest baseline group, alternatives listed), SAA from CSF
  only, a lab QC hook, FDR within the primary family (SAA, Aβ42, p-tau, t-tau, NfL) and separately for the exploratory
  one (plasma GFAP, p-tau217).
- **Power (synthetic):** an overall subtype difference of about 0.3 SD is detectable; a subtype × sex interaction must be
  about 0.6-0.8 SD; for SAA (about 88 % positive) only a large drop among fast women.
- **Left:** run `rq3_biomarkers --list-tests`, check the chosen assays and fill in `BIO_QC_EXCLUDE`
  (`src/data/ppmi_config.py`), then run RQ3 on the VaDER and the rule-based labels (minutes).

## RQ4: VaDER vs rule-based subtypes by sex

- **Result (run 9):** 399 of 402 classified: mild motor-predominant 32 %, intermediate 50 %, diffuse malignant 18 %.
  Diffuse malignant: women 13.5 %, men 19.5 % (gap −0.060 [−0.135, +0.015]). VaDER fast on the same patients: women
  36.1 %, men 41.4 % (gap −0.053 [−0.154, +0.049]). Rule minus VaDER: −0.008 [−0.132, +0.113].
- **Verdict:** no sign that the method changes the sex pattern; both tilt toward men by the same amount (a moderate
  difference cannot be ruled out). The schemes agree weakly (ARI 0.03), but the VaDER-fast share rises from 25 % (mild)
  to 42 % (intermediate) to 59 % (diffuse malignant).
- **Left (code ready, 1 min):** why our split differs from Fereshtehnejad 2017's PPMI split (53 / 35 / 12 %): the tie
  rule at the percentile cut-offs (`rq4_rule_based`, `tie_sensitivity` block).

## Beyond the research questions

| Item (proposal) | Status |
|---|---|
| GMM baseline on baseline features | code ready, 1-3 min |
| Real vs synthetic trajectories (generative quality) | code ready, 1-5 min |
| SexVaDER and sex-balanced sampling (stretch) | code ready, 30-45 min |
| Cohort table, time to treatment, LEDD by subtype × sex | code ready, 1 min; check column names with `--list-columns` |
| Power simulations | **done** (synthetic): [`sim_detectable_gap.md`](sim_detectable_gap.md), [`sim_power_extra.md`](sim_power_extra.md) |
| Ablations, multimodal VaDER, Transformer encoder (stretch) | not started |
| Midterm report | done (`docs/report/`) |
| Final report (week 8) | not started |

## Next steps

1. Make sure the runs from before 11 Nov (`rq1`, `rq2`, `rq4`) are in `$PPMI_RESULTS_DIR`, not `~/PPMI/results`.
2. `rq3_biomarkers --list-tests`, check the assays, then RQ3 (closes the minimum deliverable).
3. `bash scripts/run_remaining_analyses.sh` (about 1.5-2 h); log the results in `experiment_log.md` as runs 11 onward.
4. Final report from runs 4, 9, 11 (RQ2; run 8 as its robustness check) and the new runs. The `--long` ON/OFF rerun is optional.

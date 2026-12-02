# Experiment log (chronological)

One entry per run, oldest first. All numbers are cohort-level aggregates. Full tables and interpretation:
[`rq1_results.md`](rq1_results.md); project narrative: [`progress_report.md`](progress_report.md). Results folders
live outside the repo in `$PPMI_RESULTS_DIR` (patient-level files; never commit).

| # | When (2026) | What | Where |
|---|---|---|---|
| 0 | 1–5 Nov | Code only: pipeline built, 15 review findings fixed, 74 tests on made-up data; Stan model timed on fake data (600 iterations = 11 min) | repo |
| 1 | 6 Nov, 00:10 | `check_data` on the real download | — |
| 2 | 6 Nov, 00:26–00:46 | `--quick` crash check | `rq1_quick/` |
| 3 | 6 Nov, 03:20–04:52 | Light LTJMM run (first real result) | `rq1_light/` |
| 4 | 6 Nov, 05:06–09:42 | Full Hähnel LTJMM run (main result) | `rq1/` |
| 5 | 6 Nov, 05:07–05:21 | Hyperparameter search on the light fit | `rq1_light_search/` |
| 6 | 6 Nov, 05:12–05:29 | Random-forest predictor on the light fit | `rq1_light_rf/` |
| 7 | 6 Nov, evening | RQ2 cross-fitted prognosis pipeline implemented (commit `dfd2891`); first run pending | `rq2/` |
| 8 | finished by 11 Nov (162 min) | RQ2 cross-fitted prognosis run, `fast` LTJMM | `rq2/` |
| 9 | 11 Nov | RQ4 rule-based subtypes (Fereshtehnejad 2017) vs VaDER | `rq4/` |
| 10 | 11 Nov | RQ3 `--list-tests` on the new biospecimen and SAA tables (assay check, no models) | — |
| 11 | finished 12 Nov (about 8.3 h) | RQ2 cross-fitted prognosis run, `light` LTJMM (main RQ2 result) | `rq2_light/` |
| 12 | 15 Nov | `run_remaining_analyses.sh`: every follow-up analysis (RQ2 re-score, RQ4 ties, RQ3, Table 1, GMM, generative quality, bootstrap stability, SexVaDER) | one folder per step |
| 13 | 15 Nov | RQ3 rerun with the assay pins (VaDER and rule-based labels); replaces the RQ3 folders of run 12 | `rq3_vader/`, `rq3_rule/` |
| 14 | 15 Nov | RQ3 with rule-based labels on Maitreyee's laptop (08 Nov download), assay pins | `rq3_rule/` (Maitreyee) |
| 15 | 22 Nov | CmdStan set up on Windows; `check_data`; `--quick` crash check (Maitreyee's laptop) | `rq1_quick/` (Maitreyee) |
| 16 | 22–23 Nov (231 min) | Independent RQ1 light rerun on Maitreyee's laptop (RQ1 audit) | `rq1_light/` (Maitreyee) |
| 17 | (not run) | Withdrawn: the file logged here was run 13's `rq3_vader/` (see section 17) | none |
| 18 | 23 Nov (346 min) | RQ1 ON/OFF Part III sensitivity, light LTJMM (`--keep-on-part3`) | `rq1_light_onpart3/` (Maitreyee) |
| 19 | 23 Nov | RQ4 with VaDER labels from run 16, both tie rules | `rq4_light/`, `rq4_light_tiesmild/` (Maitreyee) |
| 20 | 23 Nov | SexVaDER vs VaDER (4 variants) on run 16's LTJMM fit | `sexvader_light/` (Maitreyee) |
| 21 | 23–24 Nov (608 min) | RQ1 on the expanded cohort (PPMI 2.0 added, genetic enrollees excluded; PR #6), light LTJMM | `rq1_light_expanded/` (Maitreyee) |
| 22 | 24 Nov | RQ3 on the expanded cohort, labels from run 21 | `rq3_vader_expanded/` (Maitreyee) |
| 23 | 24 Nov | RQ4 on the expanded cohort, labels from run 21 (both tie rules) | `rq4_expanded/` (Maitreyee) |
| 24 | 24–25 Nov (about 20 h) | RQ2 prognosis on the expanded cohort, `fast` LTJMM, `--parallel 2` | `rq2_fast_expanded/` (Maitreyee) |
| 25 | 24 Nov | SexVaDER vs VaDER (4 variants) on the expanded cohort (run 21's fit) | `sexvader_expanded/` (Maitreyee) |
| 26 | 29 Nov | Enrolment-era-conditioned VaDER (legacy vs PPMI 2.0), `--quick` only, on run 21's fit | `cohortvader_quick/` (Maitreyee) |
| 27 | 30 Nov–1 Dec (509 min LTJMM) | RQ1 with an LTJMM **without the sex covariate**, Hähnel cohort, light (reviewer request) | `rq1_light_nosex/` (Maitreyee) |
| 28 | 30 Nov–1 Dec (887 min LTJMM) | Same on the expanded cohort | `rq1_light_nosex_expanded/` (Maitreyee) |
| 29 | 1 Dec | Sex-flip counterfactual test of SVaDER, expanded cohort (run 21's fit) | `sexflip_rq1_light_expanded/` (Maitreyee) |
| 30 | 1 Dec | VaDER on SAA-positive patients only, expanded cohort (run 21's LTJMM scores) | `saapos_rq1_light_expanded/` (Maitreyee) |

---

## 1. `check_data` on the real download — 6 Nov, 00:10

- **Data:** PPMI study-data cut of 03 Nov 2026, kept outside the repo.
- **Result:** all 10 tables and every configured column found as written (nothing renamed). Cohort after Hähnel's
  rules: 9,451 → 2,270 (PD) → 1,800 (has baseline) → 432 (baseline 2010–2013) → 420 (diagnosis ≤ 2 y) → 418
  (H&Y ≤ 2; untreated; age > 30; sex) → **402** (≥ 2 visits), 135 women / 267 men. Hähnel: 409.
- **Observed:** Part III / PIGD missing at 15–30 % of annual visits from year 1 (OFF-only rule); Part IV absent at
  baseline; MoCA complete at baseline via the screening visit; 10 Part III exam ties, 1 duplicate row.
- **Decision:** accept the 7-patient gap; keep the OFF-only rule.

## 2. `--quick` crash check — 6 Nov, 00:26–00:46 (20 min)

- **Settings:** LTJMM 2 chains × 300 + 300 iterations; VaDER 3 + 10 epochs; K ∈ {2, 3}; 2 repeats; 20 permutations.
- **Result:** the whole pipeline ran end to end on real data and wrote every output. LTJMM R-hat 1.037, 0
  divergences (Stan's `lkj_corr_cholesky` warm-up messages are harmless). VaDER chose K = 3 with a "fast" cluster of
  66 % and K = 2 scored below its null — **not a result**, an untrained model.
- **Timing learned:** 600 iterations ≈ 19 min on the real data, so the full fit was estimated at 8–14 h.

## 3. Light LTJMM run — 6 Nov, 03:20–04:52 (93 min)

`python -m src.pipelines.rq1_reproduce --ltjmm light`

- **Settings:** LTJMM 4 × (2,500 + 2,500), thin 10; VaDER with Hähnel's published PPMI values (hidden 64, latent 1,
  lr 1e-4, batch 16, 10 + 50 epochs, early stopping); K by prediction strength (10 × 2-fold, 200 permutations);
  20 runs + complete-linkage consensus; logistic regression nested 5 × 20.
- **LTJMM:** 67 min; R-hat 1.015 (all parameters), 0 divergences.
- **K:** every K ∈ {2..5} beat random subtyping (K = 2: PS 0.714 vs null 0.510); rule picks **K = 2**.
- **Subtypes:** 166 fast / 236 slow (41 %); men 69.9 % of fast vs 64.0 % of slow; fast faster on 7/7 outcomes.
- **Prediction:** baseline AUC 0.676 ± 0.054; baseline + year-1 AUC 0.721 ± 0.052.
- **By sex:** stability 98.9 % (W) vs 97.8 % (M), gap +0.011 [−0.003, +0.025] → **equal**; baseline AUC W 0.589 /
  M 0.711, gap −0.122 [−0.244, −0.000] → **inconclusive**; follow-up W 0.641 / M 0.747, gap −0.106
  [−0.224, +0.013] → **inconclusive**.
- **Conclusion:** 5 of 6 pre-set criteria met (miss: fast fraction 41 % vs 18 %). First answer to RQ1.

## 4. Full Hähnel LTJMM run — 6 Nov, 05:06–09:42 (277 min)

`python -m src.pipelines.rq1_reproduce`

- **Settings:** as run 3 but LTJMM 4 × (12,500 + 12,500), thin 50.
- **LTJMM:** 269 min; R-hat 1.018 (all), population 1.006; 0 divergences.
- **K:** K = 2 (PS 0.725 vs null 0.510; K = 3: 0.565 / 0.350; K = 4: 0.535 / 0.249; K = 5: 0.432 / 0.201, 2/20 failed).
- **Subtypes:** 158 fast / 244 slow (39 %); men 69.6 % vs 64.3 %; 7/7 outcomes.
- **Prediction:** baseline AUC 0.685 ± 0.055 (pooled 0.677); follow-up 0.728 ± 0.048 (pooled 0.725).
- **By sex:** stability 99.0 % vs 97.8 %, gap +0.012 [−0.002, +0.025] → equal; baseline AUC W 0.574 / M 0.723,
  gap −0.149 [−0.273, −0.022] → inconclusive; follow-up W 0.636 / M 0.763, gap −0.127 [−0.245, −0.009] → inconclusive.
- **Conclusion:** confirms run 3 (8 patients moved, AUCs within 0.01, identical verdicts). This is the citable result.

## 5. Hyperparameter search — 6 Nov, 05:07–05:21 (14 min, cached light fit)

`python -m src.pipelines.rq1_reproduce --ltjmm light --search 24 --out .../rq1_light_search`

- **Settings:** 24 random settings per K from Hähnel's grid, scored by held-out loss; otherwise as run 3.
- **Chosen:** lr 0.01 for every K (K = 2: batch 16, hidden 16, latent 2; K = 3: batch 64, hidden 64, latent 1).
- **K:** K = 2 **not** significant (PS 0.648 vs null 0.679, p = 1.0); K = 3 significant (0.573 vs 0.392); K = 4/5
  mostly failed splits → **K = 3**, sizes 144 / 198 / 60.
- **Fastest cluster:** 60 patients (14.9 %), 73.3 % men, faster on 7/7; AUC 0.702 (baseline) / 0.784 (follow-up).
- **Stability:** ARI 0.68; 92 % of patients stable (vs 0.90 / 98 % at K = 2). By-sex baseline gap −0.226
  [−0.397, −0.053] (women 0.515), follow-up −0.058 [−0.265, +0.127]; both inconclusive; stability gap 0.000 → equal.
- **Conclusion:** the published-size fast group exists as the top of a less stable 3-cluster solution; the fast-subtype
  boundary is a learning-rate choice.

## 6. Random forest — 6 Nov, 05:12–05:29 (17 min, cached light fit)

`python -m src.pipelines.rq1_reproduce --ltjmm light --rf --out .../rq1_light_rf`

- **Settings:** same subtypes as run 3; random forest with Hähnel's published PPMI settings, no inner search.
- **Result:** RF AUC 0.636 ± 0.049 (baseline) / 0.693 ± 0.051 (follow-up), below logistic (0.676 / 0.721). By sex:
  RF gaps −0.123 [−0.237, −0.005] and −0.101 [−0.217, +0.016], both inconclusive.
- **Conclusion:** logistic regression is our best model; the comparison with Hähnel's best-of-three is fair; the
  women-lower pattern holds under a second model.

## 7. RQ2 pipeline — 6 Nov, evening (code only)

`src/pipelines/rq2_prognosis.py` (commit `dfd2891`): 5 folds stratified by sex; LTJMM, VaDER (K = 2) and the
classifier fit on training folds; held-out patients scored from early visits against real later decline
(top-quartile annualised change in UPDRS II + III at 24–48 months); direct-prediction baseline; by-sex gaps.
Tested on made-up data. **First real run pending** — record it here as run 8.

## 8. RQ2 cross-fitted prognosis, `fast` LTJMM — finished by 11 Nov (162 min)

`python -m src.pipelines.rq2_prognosis --ltjmm fast --parallel 2 --rq1-subtypes .../rq1/subtypes.csv`

- **Settings:** 5 folds stratified by sex (seed 1); LTJMM `fast` = 4 × (1,000 + 1,000), thin 4 — shorter than the
  `light` setting that runs 3 and 4 checked against the full fit; VaDER K = 2 with Hähnel's PPMI values, 20 runs +
  consensus per fold; logistic regression with Hähnel's C grid (5 inner repeats).
- **Outcome:** 331 of 402 patients have a visit 24–48 months after baseline (253 of them at month 48). Rapid = top
  quartile of annualised change in UPDRS II + III (cut-off 6.0 points/year): 85 rapid; women 24 / 105, men 61 / 226.
- **LTJMM:** every fold converged (R-hat 1.012–1.016, 0 divergences); 26–83 min per fold. Two folds at a time was
  slower than one at a time would have been (162 min against about 130).
- **Fold subtypes:** fast 44–50 % of training patients (RQ1: 39 %); ARI against the RQ1 labels 0.60–0.82, against
  0.81–0.87 between seed reruns within a fold.
- **Pooled out-of-fold AUC for later rapid progression** (base rate 25.7 %):

| Probability | Overall | Women | Men | Gap W − M [95 % CI] | Verdict | Rapid share in top 30 % | Fold mean ± sd |
|---|---|---|---|---|---|---|---|
| Subtype, baseline | 0.551 | 0.576 | 0.538 | +0.038 [−0.119, +0.189] | inconclusive | 29 % | 0.592 ± 0.061 |
| Subtype, baseline + year 1 | 0.679 | 0.744 | 0.651 | +0.093 [−0.048, +0.215] | inconclusive | 39 % | 0.682 ± 0.058 |
| Direct, baseline | 0.625 | 0.606 | 0.634 | −0.028 [−0.180, +0.127] | inconclusive | 39 % | 0.623 ± 0.044 |
| Direct, baseline + year 1 | 0.759 | 0.825 | 0.727 | +0.097 [−0.047, +0.219] | inconclusive | 52 % | 0.774 ± 0.069 |

- **Subtype vs direct:** direct is higher in 4 of 5 folds for both feature sets (fold 1 is the exception). No paired
  test yet.
- **Conclusion:** in held-out patients the baseline subtype barely forecasts real decline (0.551, top-30 % enrichment
  29 % vs 26 %); predicting decline directly does better. By sex every gap is inconclusive with intervals of about
  ±0.15, as the proposal's estimate for about 25 rapid women predicted; unlike RQ1, women score higher than men in
  3 of 4 rows. For the subtype probability the pooled AUC is below the fold mean (0.551 vs 0.592): each
  fold's VaDER defines "fast" slightly differently. **To do:** rerun with `light` LTJMM into `rq2_light/`; add the
  paired subtype-vs-direct test, calibration and bootstrap-resample stability.

## 9. RQ4 rule-based subtypes vs VaDER — 11 Nov (about a minute)

`python -m src.pipelines.rq4_rule_based` (2,000 bootstrap resamples, seed 0)

- **Data:** REM Sleep Behavior Disorder Screening Questionnaire downloaded 11 Nov 2026 (file name in
  `rq4/summary.json`); every configured RBDSQ core item found. VaDER labels: RQ1 full fit (run 4).
- **Subtypes:** 399 of 402 classified (< 5 unclassified): mild motor-predominant 128 (32.1 %; women 48, men 80),
  intermediate 201 (50.4 %; 67 / 134), diffuse malignant 70 (17.5 %; 18 / 52).
- **By sex:** diffuse malignant women 13.5 %, men 19.5 %, gap −0.060 [−0.135, +0.015]. VaDER fast on the same
  patients women 36.1 %, men 41.4 % (as in RQ1), gap −0.053 [−0.154, +0.049]. Rule minus VaDER gap −0.008
  [−0.132, +0.113].
- **Agreement:** ARI 0.029. VaDER-fast share by rule subtype: mild 25 % (32 / 128), intermediate 42 % (85 / 201),
  diffuse malignant 59 % (41 / 70). Diffuse malignant vs the rest against fast vs slow: kappa ≈ 0.15 (from the
  cross-table).
- **Conclusion:** both schemes put men slightly more often in their severe group, by about the same amount, so
  there is no sign that the method changes the sex pattern; the interval (about ±0.12) cannot rule out a moderate
  difference. The schemes agree only weakly (baseline severity vs later progression), but the gradient is clear.
  **To check:** the subtype split against the paper's PPMI split (scores exactly at a cut-off count as intermediate,
  and MoCA and RBDSQ are integer scores).

## 10. RQ3 assay check (`--list-tests`) — 11 Nov

`python -m src.pipelines.rq3_biomarkers --list-tests`

- **Data:** Current_Biospecimen_Analysis_Results and SAA_Biospecimen_Analysis_Results downloaded 11 Nov 2026
  (files dated 11Nov2026; the clinical tables are still the 03 Nov cut).
- **Columns:** every configured name found (CLINICAL_EVENT, TYPE, TESTNAME, TESTVALUE; SAA_Status with Positive /
  Negative / Inconclusive). Both files also have PROJECTID; the biospecimen file has UNITS and a CSF LAB_QC_FLAG row;
  the SAA file has SAAMethod, SAA_Type and kinetic measures (Fmax, TTT, T50, AUC, slope per replicate).
- **Assays (all PPMI participants):** CSF ABeta40, ABeta42, pTau181 and eMTBR-TAU243 (a 1,914-participant panel);
  CSF pTau and tTau (1,302); plasma NFL and GFAP (1,581); plasma Ptau217p (1,302); serum NfL (1,141). No CSF NfL
  among the 60 most common assays.
- **Problem:** the BIOMARKERS patterns would average ABeta40 with ABeta42, pTau181 with pTau, and plasma with serum
  NfL; SAA is not restricted to CSF and the QC flag is unused. RQ3 was not run.
- **Next:** `--list-tests` now counts the cohort's baseline rows by assay, project and units (branch
  `rq3-assay-check`); run it, then pin each marker to one assay and project.

## 11. RQ2 cross-fitted prognosis, `light` LTJMM — finished 12 Nov (about 8.3 h)

`python -m src.pipelines.rq2_prognosis --rq1-subtypes .../rq1/subtypes.csv --out .../rq2_light` (one fold at a time)

- **Settings:** as run 8, but LTJMM `light` = 4 × (2,500 + 2,500), thin 10: the setting that runs 3 and 4 checked
  against the full fit. Same folds, seed and outcome (331 patients with an outcome, 85 rapid; women 24 / 105, men
  61 / 226).
- **LTJMM:** every fold converged (R-hat 1.013–1.016, 0 divergences, no warnings in `run.log`). Folds 1–4 took
  54–57 min each; fold 0 took 274 min (the laptop probably slept), so about 8.3 h in all.
- **Fold subtypes:** fast 43–47 % of training patients (RQ1: 39 %); ARI against the RQ1 labels 0.73–0.86 (run 8:
  0.60–0.82, mostly fold 1, 0.60 → 0.74); 0.83–0.86 between seed reruns within a fold.
- **Pooled out-of-fold AUC for later rapid progression** (base rate 25.7 %; last column: run 8):

| Probability | Overall | Women | Men | Gap W − M [95 % CI] | Verdict | Rapid share in top 30 % | Fold mean ± sd | Run 8 overall |
|---|---|---|---|---|---|---|---|---|
| Subtype, baseline | 0.551 | 0.580 | 0.535 | +0.045 [−0.112, +0.195] | inconclusive | 29 % | 0.594 ± 0.067 | 0.551 |
| Subtype, baseline + year 1 | 0.676 | 0.728 | 0.652 | +0.077 [−0.073, +0.211] | inconclusive | 42 % | 0.683 ± 0.064 | 0.679 |
| Direct, baseline | 0.625 | 0.606 | 0.634 | −0.028 [−0.180, +0.127] | inconclusive | 39 % | 0.623 ± 0.044 | 0.625 |
| Direct, baseline + year 1 | 0.759 | 0.825 | 0.727 | +0.097 [−0.047, +0.219] | inconclusive | 52 % | 0.774 ± 0.069 | 0.759 |

- **Against run 8:** the direct probabilities are identical (they never use LTJMM or VaDER); fold 0 is identical;
  folds 2–4 moved by at most 0.004. Every overall AUC is within 0.004 and every verdict is unchanged; the women's
  year-1 subtype AUC moved most (0.744 → 0.728). Direct is higher than the subtype in 4 of 5 folds for both feature
  sets (fold 1 the exception), as in run 8.
- **Conclusion:** confirms run 8, so the RQ2 findings do not depend on the LTJMM length. Run 11 is the RQ2 result to
  cite; run 8 is the robustness check. **Not yet re-scored** (paired subtype-vs-direct test, calibration):
  `python -m src.pipelines.rq2_prognosis --rescore --out .../rq2_light` (seconds). Re-scored in run 12.

## 12. Remaining analyses (`scripts/run_remaining_analyses.sh`) — 15 Nov

`bash scripts/run_remaining_analyses.sh` in a plain terminal (quick steps only, no `--long`). The script ended with
"All steps finished".

- **Steps (output folder in `$PPMI_RESULTS_DIR`):** RQ2 re-score of `rq2_light/` and `rq2/` (paired subtype-vs-direct
  test, calibration); RQ4 again with the tie sensitivity and the Fereshtehnejad split (`rq4/`); RQ3 `--list-tests`;
  RQ3 with VaDER labels (`rq3_vader/`) and rule-based labels (`rq3_rule/`); Table 1 column check; Table 1, time to
  treatment and LEDD by VaDER subtype × sex (`describe_fast/`) and by rule-based subtype (`describe_rule_subtype/`);
  GMM baseline (`baseline_gmm/`); generative quality for VaDER and SexVaDER (`generative_quality/`,
  `generative_quality_sexvader/`); stability over patient bootstrap resamples (`stability_bootstrap_rq1/`); SexVaDER
  vs VaDER (`sexvader/`).
- **Not run:** the `--long` steps (RQ1 ON/OFF sensitivity; the light RQ2 rerun is run 11).
- **RQ3 caveat:** these RQ3 steps chose each assay automatically. Maitreyee's assay pins (PR #4, `54b284f`) were
  merged after the script had finished, so run 13 replaces both RQ3 folders.
- **Results:** written up below (23 Nov, from the `summary.json` files in the shared Drive folder). RQ3 is in runs
  13, 14 and 17; the RQ4 tie sensitivity in run 19.

### 12a. RQ2 re-score (`rq2_light/`, run 11's folds): paired tests, calibration, risk

- **Outcome:** rapid = top quartile of annualised change in MDS-UPDRS II + III, baseline to the latest visit at 24–48
  months (cut-off 6.0 points/year). 331 of 402 patients scored, 85 rapid (women 105 / 24, men 226 / 61).
- **Pooled out-of-fold AUC (W / M; every by-sex gap inconclusive):**

| Predictor | All | Women | Men | Gap W − M [95 % CI] |
|---|---|---|---|---|
| P(fast subtype), baseline | 0.551 | 0.580 | 0.535 | +0.045 [−0.112, +0.195] |
| P(fast subtype), + year 1 | 0.676 | 0.728 | 0.652 | +0.077 [−0.073, +0.211] |
| P(rapid) direct, baseline | 0.625 | 0.606 | 0.634 | −0.028 [−0.180, +0.127] |
| P(rapid) direct, + year 1 | 0.759 | 0.825 | 0.727 | +0.097 [−0.047, +0.219] |

- **Paired DeLong tests:** direct beats subtype-mediated at baseline (−0.074, p = 0.048; bootstrap
  [−0.148, +0.000]) and with year 1 (−0.083, p = 0.009; bootstrap [−0.148, −0.020]). Significant in men
  (p = 0.031, 0.039), not in women (p = 0.69, 0.13; 24 rapid women). Year 1 adds +0.124 (subtype) and +0.133 (direct),
  both p < 0.001, in both sexes (women +0.149 and +0.219).
- **Risk by predicted subtype (P(fast) ≥ 0.5):** baseline: rapid 28.6 % vs 23.4 %, risk ratio 1.22 (W 1.17, M 1.23).
  With year 1: 39.7 % vs 15.9 %, risk ratio 2.50 (W 3.79: 41.5 % vs 10.9 %; M 2.13).
- **Calibration (direct models; balanced class weights, so read the slope):** baseline slope 1.18 (W 0.59, M 1.46),
  Brier 0.244; year 1 slope 0.90 (W 1.83, M 0.64), Brier 0.215. The by-sex slopes are noisy (21 women per bin).
- **Folds:** train fast fraction 43–47 %; ARI vs RQ1 labels 0.73–0.86; every fold LTJMM `rhat_ok`.
- **Reading:** the subtype is a weaker forecast of real decline than predicting decline directly. For real decline,
  women are not worse than men: three of four gaps point the other way, all inconclusive. The lower women's AUC in
  RQ1 (predicting the subtype itself) does not carry over to prognosis.

### 12b. Stability over patient bootstrap resamples (`stability_bootstrap_rq1/`, `..._rq1_light_search/`)

200 resamples; each a single VaDER fit compared with the RQ1 20-run consensus (LTJMM not refitted).

| | K = 2 (run 4, Hähnel settings) | K = 3 (run 5 search: lr 0.01, batch 64) |
|---|---|---|
| Stability, all runs (W / M) | 96.8 % (98.0 / 96.1) | 86.5 % (88.1 / 85.7) |
| Gap W − M [95 % CI] | +0.019 [+0.002, +0.036] → equal | +0.024 [−0.005, +0.053] → equal |
| Out-of-bag gap | +0.020 [+0.003, +0.036] → equal | +0.024 [−0.005, +0.053] → equal |
| Patients stable in ≥ 90 % of runs (W / M) | 90.8 % (95.6 / 88.4) | 58.5 % (63.7 / 55.8) |
| ARI vs consensus, mean [2.5–97.5 %] | 0.88 [0.56, 0.98] | 0.65 [0.26, 0.95] |
| Fast fraction, consensus (W / M) | 39.3 % (35.6 / 41.2) | 14.9 % (11.9 / 16.5) |
| Fast fraction over runs [2.5–97.5 %] | 40.9 % [35.1, 52.0] | 14.7 % [4.2, 25.9] |
| Fast share W − M over runs | −0.067 [−0.125, −0.034]; men higher in 100 % of runs | −0.032 [−0.058, +0.011]; men higher in 93 % |

- **Reading:** under resampling, women are slightly *more* stable than men (interval excludes 0, well inside ±0.10).
  The K = 3 solution has a Hähnel-sized fast group (15 %) but is much less stable (58 % vs 91 % of patients stable),
  which supports run 5's explanation of the fast fraction.

### 12c. SexVaDER vs VaDER (`sexvader/`)

Four variants on the same input (run 4's LTJMM), K = 2, Hähnel's settings, 20 runs each. AUC = predicting the
variant's own fast subtype (nested-CV logistic regression), pooled out-of-fold.

| Variant | Fast W / M | ARI vs RQ1 | Stability gap | Baseline AUC W / M, gap [95 % CI] | Year-1 AUC W / M, gap [95 % CI] |
|---|---|---|---|---|---|
| plain | 35.6 / 41.2 % | 1.00 | +0.012 equal | 0.574 / 0.723, −0.149 [−0.273, −0.022] | 0.636 / 0.763, −0.127 [−0.245, −0.009] |
| plain + balanced | 22.2 / 26.6 % | 0.51 | −0.006 equal | 0.618 / 0.706, −0.088 [−0.232, +0.058] | 0.694 / 0.720, −0.026 [−0.165, +0.111] |
| SexVaDER | 37.0 / 43.1 % | 0.93 | +0.010 equal | 0.583 / 0.698, −0.115 [−0.236, +0.008] | 0.656 / 0.745, −0.088 [−0.209, +0.027] |
| SexVaDER + balanced | 26.7 / 27.3 % | 0.57 | −0.006 equal | 0.603 / 0.701, −0.099 [−0.236, +0.034] | 0.629 / 0.723, −0.094 [−0.230, +0.042] |

- **Reading:**
  - Conditioning on sex alone barely changes the subtypes (ARI 0.93, 98 % same fast/slow). Here the gap narrows
    mostly because men's AUC drops (0.723 → 0.698), not because women's rises (0.574 → 0.583); run 20 does not
    reproduce even that (gap −0.134 → −0.128), so conditioning alone has no effect.
  - Sex-balanced sampling changes the subtypes (ARI ≈ 0.5), shrinks the fast group to 25–27 %, raises women's AUC
    (baseline 0.618, year 1 0.694) and nearly closes the year-1 gap (−0.026). With SexVaDER + balanced, women and men
    are equally often fast (26.7 vs 27.3 %).
  - Every verdict stays inconclusive; stability is equal for all four.
  - Caveat: each variant is scored on its own subtype, so these AUCs compare how predictable the subtypes are, not
    prognosis. A claim that balancing helps women needs RQ2's held-out real-decline test on the balanced labels
    (not run; `sexvader` does not save labels).
  - For RQ3 and RQ4: SexVaDER (unbalanced) gives almost the same labels, so those results carry over.

### 12d. Generative quality, VaDER vs SexVaDER (`generative_quality/`, `generative_quality_sexvader/`)

5 models per variant, 1,000 synthetic patients each; 14 used columns (latent time × outcome). AUC real-vs-synthetic:
0.5 = indistinguishable (compare real-vs-real ≈ 0.5). Mean over the 5 models (SD = training noise, not a CI).
"Men matched" = men subsampled to the women's group size.

| Group (with observation noise) | Plain: AUC real vs synth (W / M / M matched) | SexVaDER | Plain: mean abs SMD (W / M) | SexVaDER |
|---|---|---|---|---|
| All patients | 0.552 (0.536 / 0.585 / 0.566) | 0.560 (0.510 / 0.570 / 0.549) | 0.075 (0.072 / 0.107) | 0.057 (0.089 / 0.104) |
| Slow subtype | 0.797 (0.827 / 0.750 / 0.728) | 0.802 (0.835 / 0.752 / 0.738) | 0.53 (0.70 / 0.43) | 0.55 (0.79 / 0.43) |
| Fast subtype | 0.730 (0.690 / 0.731 / 0.714) | 0.722 (0.671 / 0.727 / 0.715) | 0.52 (0.51 / 0.54) | 0.50 (0.46 / 0.53) |

- **Without noise (decoder mean):** synthetic patients are easy to tell apart (all patients AUC 0.95 plain, 0.98
  SexVaDER) because the decoder mean has too little spread.
- **Correlation structure:** mean absolute correlation difference about 0.43 (all patients) for both variants.
- **Reading:** VaDER reproduces the cohort as a whole (AUC 0.55, SMD 0.07) but not each subtype's distribution
  (SMD about 0.5, AUC 0.72–0.80) or the correlations between outcomes; a 1-dimensional latent space is a tight
  bottleneck. By sex there is no consistent disadvantage for women: synthetic women are closer to real than men
  overall and in the fast subtype, further in the slow subtype (SMD 0.70 vs 0.43; matched AUC +0.10). SexVaDER brings
  synthetic women closer overall (AUC 0.510) and in the fast subtype, but further in the slow one; differences are
  around the training noise (SD 0.01–0.08).

### 12e. GMM baseline on baseline features (`baseline_gmm/`)

Gaussian mixture, K = 2, on the six baseline scores (UPDRS I–III, PIGD, MoCA, SCOPA-AUT).

- **Clusters:** 267 / 135. The "severe" cluster (135; W 42, M 93) is higher on every score (+0.6 to +1.0 SD) with lower
  MoCA. BIC prefers K = 2 among 2–4 (K = 5 looks degenerate).
- **By sex:** severe women 31.1 %, men 34.8 %, gap −0.037 [−0.130, +0.063]. Bootstrap stability 94 % in both
  (gap +0.002, equal).
- **Vs VaDER:** ARI 0.07: baseline severity and later progression are mostly different splits. A GMM on the LTJMM
  scores agrees more (ARI 0.30; fast 27 % vs VaDER 39 %).
- **Prognosis (same 331 / 85 as 12a):** GMM severe AUC 0.546 at baseline (W 0.542, M 0.548), 0.601 with year 1. Paired
  tests: at baseline the GMM equals the VaDER subtype (0.546 vs 0.551, p = 0.80); with year 1 the VaDER subtype is
  better (0.601 vs 0.676, p = 0.007); direct prediction beats the GMM (0.601 vs 0.754, p < 0.001).
- **Reading:** at baseline VaDER's subtype is no better than a simple clustering of baseline scores (both near
  chance); its advantage appears once year-1 data are used.

### 12f. Table 1, time to treatment (`describe_fast/`, VaDER fast vs slow, run 4 labels)

Median [IQR]; SMD = standardised difference women − men within the subtype.

| | Slow (244) | Fast (158) | Fast women (48) | Fast men (110) |
|---|---|---|---|---|
| Women | 35.7 % | 30.4 % | | |
| Age at baseline | 61.1 [53.6, 67.9] | 65.1 [57.1, 70.6] | 62.0 [54.4, 69.6] | 66.1 [59.6, 70.6] (SMD −0.38) |
| Years diagnosis to baseline | 0.3 [0.2, 0.7] | 0.3 [0.2, 0.6] | 0.3 | 0.3 |
| H&Y stage 2 | 54.1 % | 59.5 % | 56.2 % | 60.9 % |
| UPDRS I | 4 [2, 6] | 6 [4, 9] | 6 | 6 |
| UPDRS II | 4 [2, 7] | 6 [4, 10] | 5.5 | 6.5 |
| UPDRS III | 19 [14, 25] | 21 [15, 28] | 18.5 | 21 (SMD −0.24) |
| MoCA | 28 [26, 29] | 27 [25, 29] | 28 | 27 (SMD +0.37) |
| SCOPA-AUT | 7 [4, 11] | 10 [7, 15] | 9 | 11 (SMD −0.40) |
| Visits with data | 14 [12, 15] | 13 [10, 15] | 12 [9, 14] | 13 [11, 15] (SMD −0.35) |
| Follow-up (years) | 7.0 [6.0, 8.0] | 6.1 [4.1, 7.9] | 5.2 [3.3, 7.0] | 7.0 [4.9, 8.0] (SMD −0.48) |
| Median years to treatment | 1.6 | 1.4 | 1.4 | 1.4 |

- **Treatment start (Kaplan-Meier, log-rank):** fast patients start earlier (p = 0.011; women p = 0.15, men p = 0.041);
  no difference between women and men overall or within either subtype (p ≥ 0.78).
- **Not available:** baseline UPDRS IV (no patient has it: untreated at baseline); LEDD (table not in the download).
- **Reading:** fast patients are older and worse at baseline on non-motor scores (UPDRS I, SCOPA-AUT) more than on
  motor ones. Fast women are younger, less impaired and have **shorter follow-up** than fast men (5.2 vs 7.0 years;
  12 vs 13 visits). Less follow-up for fast women is a limitation for every by-sex comparison of trajectories.


## 13. RQ3 with the assay pins — 15 Nov

After merging `origin/rq3-assay-pins` (CSF Aβ42, p-tau and t-tau from PROJECTID 125; plasma NfL and GFAP from the
"Average (pg/ml)" rows; no QC exclusion):

```
python -m src.pipelines.rq3_biomarkers --labels vader --subtypes .../rq1/subtypes.csv --out .../rq3_vader
python -m src.pipelines.rq3_biomarkers --labels rule --subtypes .../rq4/rule_subtypes.csv --out .../rq3_rule
```

- **`rq3_rule/`:** identical to run 14 (differences only in the 13th–15th decimal), so the rule-based RQ3 is
  confirmed on two machines; results in run 14.
- **`rq3_vader/`:** in the shared Drive folder (uploaded by Vik). VaDER fast vs slow with run 4's labels: this is the
  main RQ3 result for the Hähnel cohort. Its results table is in section 17 (logged there by mistake on 23 Nov as a
  run on Maitreyee's laptop; corrected 28 Nov).

## 14. RQ3 with rule-based labels (Maitreyee's laptop), 15 Nov

`python -m src.pipelines.rq3_biomarkers --labels rule` on branch `rq3-assay-pins`, 08 Nov download.

- **Contrast:** rule-based diffuse malignant (1) vs the rest (0); 399 of 402 labelled. Models adjust for age and years
  since diagnosis at baseline. Effects: Aβ42 as a difference in pg/mL; other markers as a ratio (log scale);
  SAA as an odds ratio. q = BH-FDR within the family (primary / exploratory).
- **Checks:** every marker has n, no skips; assays as pinned (CSF 125, CSF NfL 152, serum NfL 144, plasma NfL/GFAP 283,
  plasma p-tau217 276, SAA 155); 0 patients dropped by QC; censored rows counted (p-tau 36, t-tau 12, p-tau217 26).
- **Cell sizes:** diffuse malignant women 14–17 per marker (9 for CSF NfL); diffuse malignant men 44–51.

| Marker (family) | n | Overall [95 % CI] | p | q | Interaction (W vs M) p |
|---|---|---|---|---|---|
| CSF Aβ42 (primary) | 383 | −34.1 [−142.8, +74.5] | 0.537 | 0.626 | 0.581 |
| CSF p-tau | 387 | 0.95 [0.87, 1.04] | 0.280 | 0.391 | 0.478 |
| CSF t-tau | 387 | 0.98 [0.90, 1.07] | 0.676 | 0.676 | 0.405 |
| CSF NfL | 209 | 1.13 [0.98, 1.31] | 0.099 | 0.232 | 0.780 |
| Serum NfL | 366 | 1.14 [1.03, 1.25] | 0.008 | 0.058 | 0.574 |
| Plasma NfL | 359 | 1.10 [1.00, 1.20] | 0.046 | 0.162 | 0.829 |
| SAA positive (OR) | 341 | 0.56 [0.23, 1.36] | 0.203 | 0.354 | 0.889 |
| Plasma GFAP (exploratory) | 359 | 1.08 [0.96, 1.22] | 0.187 | 0.374 | 0.459 |
| Plasma p-tau217 (exploratory) | 339 | 1.04 [0.92, 1.18] | 0.483 | 0.483 | 0.059 |

- **Reading:** nothing passes FDR. NfL is higher in diffuse malignant in all three sample types (10–14 %; serum
  q = 0.058), consistent with the rule-based subtype being defined partly by baseline severity. Serum NfL is nominally
  significant in men (1.16, p = 0.011) but not in women (1.09 [0.91, 1.30]); the interaction is null, so this is a
  precision difference (17 diffuse malignant women), not evidence of a sex difference. SAA positivity 87 % vs 93 % in
  both sexes. Plasma p-tau217 is 1.27 [1.00, 1.61] in women (p = 0.048), interaction p = 0.059, q = 0.119:
  exploratory and nominal only. All primary interactions q = 0.889.
- **To do:** compare with run 13's `rq3_rule/` (Vik's machine, 11 Nov biospecimen file); they should match.

## 15. Windows setup, `check_data`, `--quick` (Maitreyee's laptop), 22 Nov

- **CmdStan on Windows (Git Bash, Python 3.14):** `python -m cmdstanpy.install_cmdstan --compiler --cores 4`
  installs CmdStan and RTools40, but `mingw32-make` is not on PATH, so the LTJMM fit test fails with
  `[WinError 2] The system cannot find the file specified`. Fix (also added to `~/.bashrc`):
  `export PATH="$HOME/.cmdstan/RTools40/mingw64/bin:$HOME/.cmdstan/RTools40/usr/bin:$PATH"`.
  Then `python -m pytest tests/test_ltjmm.py -k fit`: 2 passed (93 s; the first Stan compile is silent for minutes).
- **`check_data`:** all files and columns found; cohort matches the 402-patient cohort.
- **`--quick`:** finished without errors.

## 16. Independent RQ1 light rerun (Maitreyee's laptop), 22–23 Nov (231 min)

`python -m src.pipelines.rq1_reproduce --ltjmm light` on `main`, 08 Nov download. Purpose: RQ1 audit (a second person
and a second machine reproduce RQ1 end to end).

- **Subtypes:** 163 fast / 239 slow (40.5 %); men 69.3 % of fast vs 64.4 % of slow; fast faster on 7/7 outcomes.
- **Prediction:** baseline AUC 0.672; baseline + year-1 AUC 0.714.
- **Comparison:** run 3 (light, Vik): 166 / 236, AUC 0.676 / 0.721. Run 4 (full, citable): 158 / 244, AUC 0.685 / 0.728.
  Every metric within about 0.015 and the same verdict on all six criteria: RQ1 is robust to machine, OS and MCMC length.
- **LTJMM:** `rhat_ok` true.

## 17. Withdrawn; results below are run 13's `rq3_vader/` (Vik's machine, labels from run 4)

**Correction (28 Nov):** no run 17 happened. The `summary.json` logged here on 23 Nov came from the shared Drive
(`rq3_vader/`, uploaded by Vik), not from Maitreyee's laptop: there is no `rq3_vader_light/` folder there. So the
table below is run 13's VaDER RQ3 with run 4's labels (full LTJMM), the main RQ3 result for the Hähnel cohort. The
numbers are unchanged; only their source is corrected. (This also explains why the "two" files matched to the last
digit.)

- **Contrast:** VaDER fast (1) vs slow (0), labels from run 4 (full LTJMM).
- **Checks:** same assays, censoring and QC counts as run 14.
- **Cell sizes:** fast women 35–46 per marker (24 for CSF NfL); fast men 89–106. Much larger than the rule-based
  diffuse malignant cells (run 14).

| Marker (family) | n | Overall [95 % CI] | p | q | In men | In women | Interaction [95 % CI], p, q |
|---|---|---|---|---|---|---|---|
| CSF Aβ42 (primary) | 385 | −68.8 [−153.2, +15.6] | 0.110 | 0.384 | −33.1, p 0.53 | −143.9 [−292.3, +4.5], p 0.057 | −110.8 [−291.0, +69.4], 0.227, 0.689 |
| CSF p-tau | 390 | 1.01 [0.95, 1.09] | 0.705 | 0.912 | 1.00 | 1.05 | 1.05 [0.91, 1.22], 0.513, 0.689 |
| CSF t-tau | 390 | 1.00 [0.94, 1.07] | 0.918 | 0.918 | 0.99 | 1.03 | 1.04 [0.90, 1.20], 0.591, 0.689 |
| CSF NfL | 210 | 1.03 [0.92, 1.15] | 0.638 | 0.912 | 1.01 | 1.07 | 1.07 [0.84, 1.36], 0.591, 0.689 |
| Serum NfL | 369 | 1.05 [0.98, 1.13] | 0.188 | 0.438 | 1.07 | 1.02 | 0.95 [0.81, 1.12], 0.548, 0.689 |
| Plasma NfL | 361 | 1.01 [0.94, 1.09] | 0.782 | 0.912 | 1.02 | 1.00 | 0.98 [0.84, 1.15], 0.817, 0.817 |
| SAA positive (OR) | 343 | 0.40 [0.18, 0.89] | 0.025 | 0.176 | 0.63 [0.24, 1.65], p 0.35 | 0.13 [0.03, 0.69], p 0.016 | 0.21 [0.03, 1.41], 0.108, 0.689 |
| Plasma GFAP (exploratory) | 361 | 1.05 [0.95, 1.15] | 0.335 | 0.335 | 1.01 | 1.11 | 1.10 [0.90, 1.33], 0.342, 0.677 |
| Plasma p-tau217 (exploratory) | 341 | **1.14 [1.04, 1.26]** | 0.006 | **0.012** | 1.13 [1.01, 1.26], p 0.041 | 1.18 [0.99, 1.39], p 0.059 | 1.04 [0.85, 1.28], 0.677, 0.677 |

- **SAA positivity:** slow men 93.4 % (n 137), slow women 97.4 % (76), fast men 88.9 % (90), fast women 82.5 % (40).
- **Reading:**
  - Plasma p-tau217 is 14 % higher in fast than slow (q = 0.012, exploratory family), similar in both sexes: the only
    result that survives FDR. Suggests more Alzheimer-type co-pathology in fast progressors.
  - SAA: fast patients are less often SAA-positive (OR 0.40, p = 0.025, q = 0.18), mostly in women (82.5 % vs 97.4 %).
    Matches the power simulation (for SAA only a large drop among fast women is detectable), but rests on about 7 vs
    2 SAA-negative women, so fragile. Same direction in the rule-based run (87 % vs 93 %).
  - CSF Aβ42 lower in fast women (−144 pg/mL, p = 0.057); trend only, fits the co-pathology reading.
  - NfL: no difference with VaDER labels, unlike the rule-based run. VaDER groups patients by speed of decline; the
    rule-based subtype partly by baseline severity. NfL seems to track severity rather than speed.
  - No subtype × sex interaction passes FDR (all q ≥ 0.68).

## 18. RQ1 ON/OFF Part III sensitivity (Maitreyee's laptop), 23 Nov (346 min)

`python -m src.pipelines.rq1_reproduce --ltjmm light --keep-on-part3`

- **Purpose:** by default Part III is dropped at visits with only an ON-medication exam. This run uses the ON exam
  there instead, to test whether dropping those visits explains the large fast subtype.
- **LTJMM:** R-hat 1.014 (all), population 1.006; 0 divergences; `rhat_ok` true.
- **K:** K = 2 (PS 0.720 vs null 0.503).
- **Subtypes:** 157 fast / 245 slow (39.1 %); women 34.8 % fast, men 41.2 %; men 70.1 % of fast vs 64.1 % of slow;
  7/7 outcomes.
- **Prediction:** baseline AUC 0.691 ± 0.058 (pooled 0.686); + year 1 0.733 ± 0.052 (pooled 0.727).
- **By sex:** stability 98.6 % vs 97.4 %, gap +0.013 [−0.006, +0.029] → equal; baseline AUC W 0.585 / M 0.732, gap
  −0.147 [−0.272, −0.023] → inconclusive; year 1 W 0.641 / M 0.764, gap −0.123 [−0.245, −0.003] → inconclusive.
- **Conclusion:** ON/OFF handling does not explain the large fast subtype (39.1 % vs 40.5 % in run 16; run 4: 39 %).
  Every RQ1 criterion and by-sex verdict is unchanged. The fast fraction is robust to MCMC length, machine and ON/OFF
  handling (39–41 %).

## 19. RQ4 with VaDER labels from run 16, both tie rules, 23 Nov

```
python -m src.pipelines.rq4_rule_based --vader ~/PPMI/results/rq1_light/subtypes.csv --out ~/PPMI/results/rq4_light
python -m src.pipelines.rq4_rule_based --vader ~/PPMI/results/rq1_light/subtypes.csv --out ~/PPMI/results/rq4_light_tiesmild --ties mild
```

- **Data:** 08 Nov download. 399 of 402 classified (missing baseline: motor 1, RBDSQ 3, SCOPA-AUT 3). Cut-offs:
  motor 33, MoCA 26, RBDSQ 6, SCOPA-AUT 12.
- **Patients exactly at a cut-off:** MoCA 47, RBDSQ 24, SCOPA-AUT 23, motor 13. The tie rule moves 41 patients.

| Split | Mild | Intermediate | Diffuse malignant |
|---|---|---|---|
| Ties counted as intermediate (default) | 32.1 % | 50.4 % | 17.5 % |
| Ties counted as mild | 42.4 % | 40.1 % | 17.5 % |
| Fereshtehnejad et al. 2017, PPMI (n = 421) | 53.0 % | 34.7 % | 12.4 % |

- **Tie rule:** explains about half of the gap in the mild share. Diffuse malignant needs scores above a cut-off, so
  ties never change it. The rest of the gap likely comes from the cohort (402 vs 421, data version) and percentile
  cut-offs computed on a different set of patients.
- **By sex:** diffuse malignant women 13.5 %, men 19.5 %, gap −0.060 [−0.135, +0.015], identical under both rules.
- **Vs VaDER (run 16 labels):** fast women 37.6 %, men 42.5 %, gap −0.049 [−0.150, +0.053]; rule minus VaDER gap
  −0.011 [−0.132, +0.105] (run 9: −0.008 [−0.132, +0.113]). VaDER-fast share by rule subtype: default 26 / 44 / 60 %
  (ARI 0.030; run 9: 25 / 42 / 59 %, ARI 0.029); ties as mild 28 / 46 / 60 % (ARI 0.047).
- **Conclusion:** RQ4 holds under both tie rules and with either set of VaDER labels. RQ4 complete. Left: check which
  tie convention Fereshtehnejad 2017 uses and make it the main split.

## 20. SexVaDER vs VaDER on run 16's fit (Maitreyee's laptop), 23 Nov

`python -m src.pipelines.sexvader --rq1 ~/PPMI/results/rq1_light --data-dir "$PPMI_DATA_DIR" --out ~/PPMI/results/sexvader_light`

Same four variants as run 12c, on run 16's light LTJMM fit and labels. Run 12c values in brackets.

| Variant | Fast W / M | ARI vs RQ1 | Stability gap | Baseline AUC W / M, gap [95 % CI] | Year-1 AUC W / M, gap [95 % CI] |
|---|---|---|---|---|---|
| plain | 37.0 / 42.3 % | 1.00 | +0.013 equal | 0.573 / 0.707, −0.134 [−0.257, −0.007] (−0.149) | 0.629 / 0.743, −0.114 [−0.234, +0.006] (−0.127) |
| plain + balanced | 22.2 / 26.2 % | 0.47 (0.51) | −0.007 equal | 0.620 / 0.715, −0.095 [−0.236, +0.044] (−0.088) | 0.699 / 0.730, −0.032 [−0.168, +0.103] (−0.026) |
| SexVaDER | 37.0 / 43.8 % | 0.96 (0.93) | +0.013 equal | 0.576 / 0.704, −0.128 [−0.249, −0.003] (−0.115) | 0.643 / 0.746, −0.104 [−0.222, +0.015] (−0.088) |
| SexVaDER + balanced | 25.9 / 27.3 % | 0.52 (0.57) | −0.006 equal | 0.590 / 0.694, −0.104 [−0.245, +0.032] (−0.099) | 0.627 / 0.717, −0.090 [−0.230, +0.051] (−0.094) |

- **Replicates run 12c:** sex-balanced sampling changes the subtypes (ARI ≈ 0.5), shrinks the fast group to about
  25 %, raises women's AUC (baseline 0.57 → 0.62, year 1 0.63 → 0.70) and nearly closes the year-1 gap. With
  SexVaDER + balanced, women and men are equally often fast (25.9 vs 27.3 %). Stability equal for all four; every
  AUC verdict inconclusive.
- **Does not replicate:** the small narrowing with SexVaDER alone (here −0.134 → −0.128; men's AUC 0.707 → 0.704).
- **Conclusion:** conditioning on sex has no effect; sex-balanced sampling is what helps women, on two machines and
  two LTJMM fits. Same caveat as 12c: each variant is scored on its own subtype, not on real decline.

## 21. RQ1 on the expanded cohort (Maitreyee's laptop), 23–24 Nov (608 min)

Branch `mak/expanded-cohort` (PR #6): `export PPMI_COHORT=expanded`, then
`python -m src.pipelines.rq1_reproduce --ltjmm light`.

- **Why:** the by-sex verdicts were inconclusive because of the number of women (power simulation: about 2.25× as
  many needed). A quick feasibility run (`rq1_quick_ppmi2`, 22 Nov) showed that widening the enrollment window
  gives 1,098 patients and 375 women.
- **Cohort:** same rules as Hähnel's except enrollment 2010–2026 (adds PPMI 2.0, mostly 2021–2024), visits to 2026,
  and genetic-cohort enrollees (LRRK2, GBA, SNCA, PRKN, PINK1 flags) excluded. Steps: 1,802 with baseline → 1,442 not
  genetic → 1,236 diagnosis ≤ 2 years → 1,195 H&Y ≤ 2 → 1,120 untreated → **1,055 with ≥ 2 visits (358 women,
  2.65× the 135)**. New patients have about 3 years of follow-up (median), against 8–9 in the original 402.
- **LTJMM:** R-hat 1.015 (all), population 1.006; 0 divergences; `rhat_ok` true. 48,548 observations.
- **K:** K = 2 (PS 0.785 vs null 0.523).
- **Subtypes:** 315 fast / 740 slow (29.9 %); women 24.6 % fast, men 32.6 %; men 72.1 % of fast vs 63.5 % of slow
  (Hähnel: 18 %, 73.0 / 65.4 %); fast faster on 7/7 outcomes.
- **Prediction:** baseline AUC 0.641 ± 0.039; + year 1 0.743 ± 0.033 (Hähnel 0.68 / 0.79).

| By sex (W − M) | Hähnel cohort (run 4, 135 women) | Expanded (358 women) |
|---|---|---|
| Stability | +0.012 [−0.002, +0.025] → equal | +0.004 [−0.007, +0.014] → equal |
| Baseline AUC (W / M) | 0.574 / 0.723, −0.149 [−0.273, −0.022] → inconclusive | 0.604 / 0.653, −0.049 [−0.131, +0.033] → inconclusive |
| Year-1 AUC (W / M) | 0.636 / 0.763, −0.127 [−0.245, −0.009] → inconclusive | 0.735 / 0.743, −0.008 [−0.083, +0.061] → **equal** |

- **Checks (counts only, `expanded_check.py`):**
  - Fast share by follow-up length: < 2 y 30.4 % (n 115), 2–4 y 28.6 % (430), 4–6 y 32.6 % (224), 6 y+ 29.4 % (286).
    Flat, so the subtypes are not driven by follow-up length.
  - Original vs new patients: 35.6 % vs 26.3 % fast. Not explained by follow-up length (above), so probably a
    cohort difference (PPMI 2.0 patients milder or earlier).
  - Sex pattern in both parts: original women 29.6 % vs men 38.6 %; new women 21.5 % vs men 28.8 %.
  - The original 402 keep their run-16 label in 92.0 % (ARI 0.71).
- **Conclusion:** with 2.65× the women, subtype stability is equal and predicting the subtype from baseline + year 1
  is **equal** for women and men; from baseline alone the gap shrinks to −0.05 but stays inconclusive (lower bound
  −0.13). The large gap in the Hähnel cohort was mostly small-sample noise. The fast fraction (30 %) and the sex split
  of the subtypes come closer to Hähnel's.
- **Next on this cohort:** RQ2 prognosis (331 women with ≥ 2 years of follow-up, against 105 now), RQ3, RQ4,
  SexVaDER, using `PPMI_COHORT=expanded` and `--out` folders ending in `_expanded`.

## 22. RQ3 on the expanded cohort (labels from run 21), 24 Nov

`PPMI_COHORT=expanded python -m src.pipelines.rq3_biomarkers --labels vader --subtypes .../rq1_light_expanded/subtypes.csv --out .../rq3_vader_expanded`

- **Assays:** as runs 14 and 17 except **SAA: the largest baseline group is now Amprion-24h (project 237, 660
  patients)**, not project 155 (359), because PPMI 2.0 uses the 24-hour assay. Plasma NfL and GFAP have 543 patients.
  The CSF markers, serum NfL and plasma p-tau217 have the same patients as before (n 340–390, the original cohort),
  so for them this run is the original patients with run 21's labels, not an independent sample.
- **Cell sizes (fast women):** 20–54 per marker.

| Marker (family) | n | Fast vs slow [95 % CI] | p | q | Men | Women | Interaction p (q) |
|---|---|---|---|---|---|---|---|
| CSF Aβ42 (primary) | 385 | −79.7 [−166.0, +6.5] | 0.070 | 0.163 | −50.2 | −147.0 (p 0.064) | 0.309 (0.548) |
| CSF p-tau | 390 | 1.02 [0.95, 1.09] | 0.652 | 0.760 | 0.99 | 1.09 | 0.204 (0.548) |
| CSF t-tau | 390 | 1.01 [0.94, 1.08] | 0.833 | 0.833 | 0.98 | 1.08 | 0.199 (0.548) |
| CSF NfL | 210 | 1.07 [0.96, 1.20] | 0.216 | 0.303 | 1.03 | 1.17 | 0.313 (0.548) |
| Serum NfL | 369 | 1.09 [1.01, 1.18] | 0.022 | 0.076 | 1.09 (p 0.057) | 1.09 (p 0.199) | 0.988 (0.988) |
| Plasma NfL | 543 | 1.04 [0.98, 1.11] | 0.192 | 0.303 | 1.05 | 1.02 | 0.638 (0.833) |
| SAA positive (OR) | 660 | **0.31 [0.18, 0.52]** | 8 × 10⁻⁶ | **6 × 10⁻⁵** | 0.33 [0.17, 0.65], p 0.001 | 0.27 [0.12, 0.62], p 0.002 | 0.714 (0.833) |
| Plasma GFAP (exploratory) | 543 | 1.05 [0.97, 1.14] | 0.256 | 0.256 | 1.02 | 1.11 | 0.338 (0.392) |
| Plasma p-tau217 (exploratory) | 341 | **1.16 [1.06, 1.28]** | 0.002 | **0.004** | 1.13 (p 0.034) | 1.24 (p 0.017) | 0.392 (0.392) |

- **SAA positivity:** slow men 94.0 % (n 298), slow women 91.5 % (176), fast men 82.6 % (132), fast women 74.1 % (54).
- **Reading:** two markers pass FDR. Fast patients are less often SAA-positive (OR 0.31), equally in women and men:
  run 13's nominal trend (mostly women, about 7 SAA-negative fast women) holds with 660 patients, using the 24-hour
  assay. Plasma p-tau217 is 16 % higher in fast patients (same patients as before, run 21 labels). Serum NfL
  borderline. No subtype × sex interaction (all q ≥ 0.39).

## 23. RQ4 on the expanded cohort (labels from run 21), 24 Nov

`PPMI_COHORT=expanded python -m src.pipelines.rq4_rule_based --vader .../rq1_light_expanded/subtypes.csv --out .../rq4_expanded` (and `--ties mild`)

- **Data:** 1,041 of 1,055 classified (missing baseline: motor 6, MoCA 3, RBDSQ 5, SCOPA-AUT 9). Cut-offs recomputed
  on this cohort: motor 36, MoCA 26, RBDSQ 6, SCOPA-AUT 13. At a cut-off: MoCA 137, RBDSQ 53, SCOPA-AUT 51, motor 23;
  the tie rule moves 114 patients.
- **Split:** ties as intermediate 30.4 / 51.5 / 18.2 %; ties as mild 41.1 / 40.7 / 18.2 % (Fereshtehnejad 2017:
  53.0 / 34.7 / 12.4 %).
- **By sex:** diffuse malignant women 16.5 %, men 19.0 %, gap −0.025 [−0.071, +0.022] (same under both tie rules).
  VaDER fast women 24.8 %, men 32.5 %, gap **−0.077 [−0.134, −0.018]** (excludes 0). Rule minus VaDER gap +0.052
  [−0.018, +0.121].
- **Vs VaDER:** ARI 0.016; VaDER-fast share by rule subtype 20.6 % (65 / 316), 30.8 % (165 / 536), 42.9 % (81 / 189).
- **Reading:** with 2.6× the women, VaDER's fast subtype is significantly less often female; the rule-based severe
  group tilts toward men less (−0.025, narrow interval). The difference between methods is not significant but could
  be up to 12 points. Earlier (runs 9, 19) both methods tilted equally (−0.06 vs −0.05) with wide intervals.

## 25. SexVaDER vs VaDER on the expanded cohort (run 21's fit), 24 Nov

`python -m src.pipelines.sexvader --rq1 .../rq1_light_expanded --data-dir "$PPMI_DATA_DIR" --out .../sexvader_expanded`

1,055 patients, 358 women; same four variants as runs 12c and 20.

| Variant | Fast W / M | ARI vs RQ1 | Stability gap | Baseline AUC W / M, gap [95 % CI] | Year-1 AUC W / M, gap [95 % CI] |
|---|---|---|---|---|---|
| plain | 24.6 / 32.6 % | 1.00 | +0.004 equal | 0.604 / 0.653, −0.049 [−0.131, +0.033] | 0.735 / 0.743, −0.008 [−0.083, +0.061] → equal |
| plain + balanced | 10.6 / 13.3 % | 0.37 | +0.005 equal | 0.581 / 0.705, −0.123 [−0.234, −0.016] | 0.765 / 0.794, −0.029 [−0.129, +0.066] |
| SexVaDER | 24.6 / 32.7 % | 0.98 | +0.005 equal | 0.614 / 0.649, −0.035 [−0.117, +0.047] | 0.739 / 0.742, −0.002 [−0.077, +0.067] → equal |
| SexVaDER + balanced | 10.6 / 13.2 % | 0.36 | +0.001 equal | 0.586 / 0.706, −0.120 [−0.232, −0.014] | 0.765 / 0.799, −0.035 [−0.132, +0.060] |

- **Fast share W − M:** plain −0.080 [−0.137, −0.022]; SexVaDER −0.081 [−0.138, −0.025]; balanced variants about −0.026
  [−0.069, +0.015].
- **Reading:**
  - Conditioning on sex alone has no effect (ARI 0.98), as in runs 12c and 20.
  - **Sex-balanced sampling no longer helps women.** In the Hähnel cohort (runs 12c, 20) it raised women's AUC and
    nearly closed the year-1 gap; here it widens the baseline gap (−0.049 → −0.12) and lowers women's baseline AUC
    (0.604 → 0.581). The earlier benefit was most likely a small-sample effect.
  - Balanced sampling also changes the subtype: a small (12 %), more extreme fast group (fast − slow gaps about
    1.5× larger), so its AUCs answer a different question than the 30 % subtype.
  - Same caveat as 12c: each variant is scored on its own subtype, not on real decline.

## 24. RQ2 prognosis on the expanded cohort (Maitreyee's laptop), 24–25 Nov (about 20 h)

`PPMI_COHORT=expanded python -m src.pipelines.rq2_prognosis --ltjmm fast --parallel 2 --rq1-subtypes .../rq1_light_expanded/subtypes.csv --out .../rq2_fast_expanded`

- **Settings:** as run 8 (LTJMM `fast` = 4 × (1,000 + 1,000), thin 4; runs 8 and 11 agreed within 0.004), 5 folds
  stratified by sex, 844 training / 211 test patients per fold. Every fold LTJMM `rhat_ok` (max R-hat 1.017),
  0 divergences; fits took 284–464 min. Train fast fraction 28–36 %; ARI vs run 21 labels 0.76–0.92.
- **Outcome:** rapid = top quartile of annualised change in UPDRS II + III over 24–48 months (cut-off 5.5 points/year).
  807 scored, 202 rapid; **women 272 / 54 rapid (19.9 %)**, men 535 / 148 (27.7 %). In run 12a: 105 / 24 women.

| Predictor | All | Women | Men | Gap W − M [95 % CI] |
|---|---|---|---|---|
| P(fast subtype), baseline | 0.519 | 0.479 | 0.533 | −0.054 [−0.151, +0.049] → inconclusive |
| P(fast subtype), + year 1 | 0.675 | 0.657 | 0.675 | −0.018 [−0.113, +0.072] → inconclusive |
| P(rapid) direct, baseline | 0.584 | 0.548 | 0.589 | −0.041 [−0.147, +0.069] → inconclusive |
| P(rapid) direct, + year 1 | 0.757 | 0.795 | 0.738 | +0.056 [−0.025, +0.134] → inconclusive |

- **Paired DeLong tests:** direct beats subtype at baseline (−0.064, p = 0.034; bootstrap [−0.121, −0.003]) and with
  year 1 (−0.082, p = 3 × 10⁻⁵; [−0.119, −0.043]), the latter significant in women (−0.138, p = 1 × 10⁻⁴) and men
  (−0.064, p = 0.007). Year 1 adds +0.156 (subtype) and +0.174 (direct), both p < 10⁻¹¹; in women +0.177 and +0.247.
- **Risk by predicted subtype (P(fast) ≥ 0.5):** baseline 25.4 % vs 24.8 % rapid, risk ratio 1.02 (W 0.90, M 1.07).
  With year 1: 37.4 % vs 17.0 %, risk ratio 2.20 (W 1.73: 27.9 % vs 16.1 %; M 2.34).
- **Calibration (direct, balanced class weights, read the slope):** baseline slope 0.80 (W 0.50, M 0.83), Brier 0.243;
  year 1 slope 1.50 (W 1.92, M 1.34), Brier 0.212.
- **Reading:**
  - By sex, every gap is within about ±0.06 and intervals shrink from about ±0.15 (run 12a) to about ±0.10, but all
    still cross the ±0.10 margin: inconclusive. No consistent disadvantage for women; with year 1, direct prediction
    is better for women (0.795 vs 0.738).
  - The baseline subtype carries no prognostic signal (AUC 0.52, risk ratio 1.02); it does with year 1.
  - Predicting decline directly beats the subtype, now significantly in both sexes.

---

## 26. Enrolment-era-conditioned VaDER, quick check (Maitreyee's laptop), 29 Nov

- **Question:** are the expanded-cohort subtypes partly an artefact of enrolment era? Legacy patients (baseline
  2010–2013, n = 402) are fast more often than PPMI 2.0 patients (n = 653).
- **How:** a standalone script (`cohortvader.py`, kept outside the repo) reruns SexVaDER's four variants on run 21's
  LTJMM fit with the 0/1 sex input replaced by an enrolment-era flag (1 = baseline on or after 2014-01-01).
- **Only `--quick` was run** (3 runs × 10 epochs; plain VaDER matches run 21 only at ARI 0.82), so these numbers are a
  preview and are not reported. Fast share legacy vs PPMI 2.0: plain 40.5 vs 30.6 %; era-conditioned 49.3 vs 30.9 %
  (ARI 0.85 with plain). Conditioning on era did not remove the era difference.
- **Decision:** full run not done; the era difference is described in the report as a cohort difference.

## 27–28. LTJMM without the sex covariate (Maitreyee's laptop), 30 Nov–1 Dec

- **Why:** reviewer feedback on the midterm: "An LTJMM-without-sex refit would help, since sex may absorb the
  difference."
- **How:** a standalone script (`ltjmm_nosex.py`, kept outside the repo) imports the repo unchanged, drops the
  `female` column from the LTJMM fixed effects (intercept and age at diagnosis remain), and runs the normal RQ1
  pipeline (light MCMC). It then compares the labels with the matching run with sex (run 16 and run 21).
- **Mechanics:** the covariates shift each patient's level, not the slopes, and VaDER's input is change relative to
  the earliest latent time, so the level cancels. Sex can only reach the input indirectly, through the random
  intercepts, which are correlated with the random slopes.
- **Convergence:** R-hat ≤ 1.02 (Hähnel), ≤ 1.014 (expanded); no divergences. Both ran at the same time overnight, so
  the LTJMM times (509 and 887 min) are longer than usual.

| | Hähnel with sex (run 16) | Hähnel without sex (27) | Expanded with sex (run 21) | Expanded without sex (28) |
|---|---|---|---|---|
| K | 2 | 2 | 2 | 2 |
| Fast | 163 (40.5 %) | 162 (40.3 %) | 315 (29.9 %) | 345 (32.7 %) |
| Fast share women / men | 37.0 / 42.3 % | 35.6 / 42.7 % | 24.6 / 32.6 % | 26.0 / 36.2 % |
| Fast-share gap (women − men) | −0.053 [−0.157, +0.048] | −0.071 [−0.172, +0.029] | −0.080 [−0.137, −0.022] | −0.102 [−0.160, −0.042] |
| ARI with vs without sex | | 0.95 | | 0.88 |
| Same fast/slow label (women / men) | | 98.8 % (98.5 / 98.9) | | 97.0 % (98.0 / 96.4) |
| Stability gap | | +0.011 [−0.003, +0.024] equal | +0.004 equal | +0.015 [+0.002, +0.028] equal |
| Baseline AUC gap | | −0.107 [−0.229, +0.016] inconclusive | −0.049 inconclusive | −0.031 [−0.109, +0.049] inconclusive |
| Baseline + year-1 AUC gap | | −0.093 [−0.215, +0.026] inconclusive | −0.008 equal | +0.000 [−0.072, +0.069] equal |

- **Hähnel cohort:** essentially the same subtypes; fewer than 5 patients moved in each direction.
- **Expanded cohort:** 31 patients moved into the fast subtype (25 men, 6 women) and fewer than 5 out of it, so the
  fast subtype gets slightly more male without the covariate.
- **Conclusion:** the sex covariate absorbs a small part of the sex difference in *who* is classed as fast (expanded
  cohort), but none of the difference in *reliability*: every by-sex verdict is unchanged in both cohorts.

## 29. Sex-flip counterfactual test of SVaDER (Maitreyee's laptop), 1 Dec

- **Question:** does SVaDER use the sex input to decide subtypes? (Counterfactual fairness for a conditional
  generative model.)
- **How:** a standalone script (`sexflip.py`, kept outside the repo) trains 20 models per variant on run 21's LTJMM
  scores and predicts each patient twice: with their true sex input and with it flipped. Clusters are ordered slow →
  fast within each model, so "fast" means the same for both predictions. A `--quick` check (3 models × 10 epochs)
  gave change rates of about 7 %; undertrained models lean more on the sex input, so it is not reported.

| | SVaDER | SVaDER, sex-balanced |
|---|---|---|
| Patients whose label changes when sex is flipped | 1.3 % (women 1.0, men 1.5) | 0.6 % (women 0.5, men 0.7) |
| Change-rate gap (women − men) | −0.005 [−0.010, +0.001] equal | −0.002 [−0.005, +0.001] equal |
| Patients who change in most of the 20 models | 0 | 0 |
| Mean \|change in P(fast)\| | 0.009 | 0.009 |
| Fast share, women: as women → treated as men | 24.8 → 25.7 % | 12.0 → 11.7 % |
| Fast share, men: as men → treated as women | 33.4 → 32.0 % | 14.3 → 14.8 % |

- **Conclusion:** SVaDER barely uses sex. Women are less often fast because of their trajectories, not because the
  model treats the sex label differently: told they are men, women stay far less often fast than men. This explains
  why SVaDER did not change the subtypes (runs 12, 25).
- **Note:** single sex-balanced models put only about 13.5 % of patients in the fast cluster (the consensus of run 25
  differs); the change rate, not the fast share, is the quantity of interest here.

## 30. Subtypes in SAA-positive patients only (Maitreyee's laptop), 1 Dec

- **Question:** do SAA-negative patients explain why our fast subtype is larger than Hähnel's (30–40 % vs 18 %)?
- **How:** a standalone script (`saapos.py`, kept outside the repo) reads baseline CSF SAA status exactly as RQ3 does
  (Amprion 24-h assay, project 237, 660 patients with a result), describes run 21's subtypes by SAA status, then reruns
  the RQ1 subtyping (prediction strength for K = 2–5, 20 runs + consensus) on SAA-positive patients only, with run
  21's LTJMM scores (the LTJMM is not refitted).
- **SAA results:** 660 of 1,055 patients; 590 positive (201 women), 70 negative (29 women).
- **Run 21's subtypes by SAA status:** fast share 25.3 % in SAA-positive patients (women 19.9 %, men 28.0 %) vs
  52.9 % in SAA-negative patients. 80.1 % of fast vs 93.0 % of slow patients are SAA-positive.
- **Re-clustered on SAA-positive patients only:** K = 2 (prediction strength 0.81 vs null 0.50); fast share 40.5 %
  (women 36.8 %, men 42.4 %), gap −0.056 [−0.140, +0.024]; stability equal (+0.008 [−0.002, +0.019]); ARI 0.48 with
  run 21's labels in the same patients (84.7 % same label); fast faster on 7 of 7 outcomes.
- **Conclusion:** SAA-negative patients are twice as often fast, but removing them does not shrink the fast subtype:
  VaDER redraws the boundary and again calls the faster ~40 % "fast". The fast fraction is relative to the cohort
  being clustered, so comparing it across cohorts (ours vs Hähnel's) says less than it seems. Women remain less often
  fast among SAA-positive patients.
- **Caveats:** LTJMM not refitted on the subset; SAA available for 660 of 1,055 patients.

## Summary of what the runs established

1. The pipeline works on the real data and the LTJMM converges at every setting tried (R-hat ≤ 1.04).
2. Hähnel's two subtypes reproduce on 5 of 6 pre-set criteria; the fast subtype is 39 % here vs 18 % published, and
   the search (run 5) shows why.
3. Light and full MCMC give the same answers (runs 3 vs 4).
4. By sex: stability is equal in every run; prediction is lower for women in all eight model/feature/fit
   comparisons but inconclusive under the ±0.10 rule.
5. RQ2 (run 11, `light` LTJMM; run 8 with `fast` gives the same answers): in held-out patients the baseline subtype
   barely forecasts real decline (AUC 0.551); predicting decline directly does better (0.625; 0.676 vs 0.759 with
   year 1). By sex everything is inconclusive (about ±0.15).
6. RQ4 (run 9): rule-based and VaDER subtypes agree only weakly but tilt toward men by the same amount (difference
   −0.008 [−0.132, +0.113]).
7. Expanded cohort (runs 21–25, 358 women): stability and year-1 prediction are equal for women and men; baseline
   prediction and held-out prognosis stay inconclusive but with gaps within ±0.06.
8. Removing sex from the LTJMM (runs 27–28) leaves every by-sex verdict unchanged.
9. SVaDER barely uses the sex input: flipping it changes 1.3 % of labels (run 29).
10. The fast fraction is relative to the cohort: SAA-negative patients are twice as often fast, but re-clustering
    SAA-positive patients alone again gives a ~40 % fast subtype (run 30).

## Next (as of 1 Dec)

- Final report: all three reviewer points addressed (Related Work as prose with the subgroup-validity literature;
  cross-fitted prognosis as the RQ2 headline; LTJMM-without-sex refit, runs 27–28).
- Done: sex-flip counterfactual on SVaDER (run 29); subtypes in SAA-positive patients only (run 30).
- Still open: the VERIFY audit of `src/data/ppmi_config.py`; Meilin's contributions line in the report.

## Next (as of 23 Nov)

- Run 18 done: ON/OFF handling does not explain the fast fraction (39.1 % vs 40.5 %). The bootstrap run (12b) supports
  the remaining explanation: a Hähnel-sized fast group exists only in a much less stable K = 3 solution.
- Run 13's `rq3_rule/` matches run 14. Run 13's `rq3_vader/` is in the Drive; it is the table logged in section 17 (corrected 28 Nov).
- Run 12 written up (12a–12f). Optional extension: save the sex-balanced variants' labels and rerun RQ2 prognosis,
  RQ3 and RQ4 on them (12c).
- RQ1 audit, still open: check every "VERIFY" item in `src/data/ppmi_config.py` against the PPMI data dictionary
  (visit months, SEX coding, the 101 code, SCOPA code 9, ON/OFF page names); check the cohort rules against Hähnel's
  Methods (diagnosis window). Note: dropping `max_visit_date` adds visits, not patients; the patients are set by the
  2010–2013 baseline window.
- Write up run 12 here and in `status_by_rq.md`; fill the report `\todo`s.

## Next (as of 15 Nov)

Every coded analysis has now run (runs 12 and 13). Left:

- Write up runs 12 and 13 here (numbers from the `summary.json` files) and in
  [`status_by_rq.md`](status_by_rq.md).
- Fill the red `\todo`s in the final report draft (branch `final-report-draft`, `docs/report/final/`).
- RQ3: check each marker's chosen assay and patient count (run 13, "To check").
- Optional: the `--long` RQ1 ON/OFF sensitivity rerun (about 1.5 h).

## Next (as of 12 Nov)

Code for every item below now exists on branch `overnight-analyses` (synthetic tests only; see
[`overnight_analyses.md`](overnight_analyses.md)). Run `bash scripts/run_remaining_analyses.sh` in a plain terminal
and log the results here as runs 12 onward (run 11, the light RQ2 rerun, is done; the script now re-scores
`rq2_light` as well as `rq2` and skips the light rerun).
Status by research question: [`status_by_rq.md`](status_by_rq.md).

## Next (as of 11 Nov)

- RQ2: `light` rerun into `rq2_light/`; code the paired subtype-vs-direct test, calibration and bootstrap-resample
  stability, then re-score (cached fold fits, minutes); optional full-length fold fits.
- RQ3: run the new `--list-tests`, pin each marker to one assay, then run RQ3.
- RQ4: compare the subtype split with Fereshtehnejad et al. 2017.
- Report: RQ2 section, simulation figure, and the "five times as many women" sentence (`overleaf/analysis.tex`).

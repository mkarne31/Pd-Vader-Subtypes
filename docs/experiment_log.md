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
| 17 | 23 Nov | RQ3 with VaDER labels from run 16 | `rq3_vader_light/` (Maitreyee) |
| 18 | 23 Nov, running | RQ1 ON/OFF Part III sensitivity, light LTJMM (`--keep-on-part3`) | `rq1_light_onpart3/` (Maitreyee) |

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
- **Results:** not written up here yet. The aggregate `summary.json` files are in the team's shared Google Drive
  folder (shared only with the three of us); patient-level files stay in `$PPMI_RESULTS_DIR`.

## 13. RQ3 with the assay pins — 15 Nov

After merging `origin/rq3-assay-pins` (CSF Aβ42, p-tau and t-tau from PROJECTID 125; plasma NfL and GFAP from the
"Average (pg/ml)" rows; no QC exclusion):

```
python -m src.pipelines.rq3_biomarkers --labels vader --subtypes .../rq1/subtypes.csv --out .../rq3_vader
python -m src.pipelines.rq3_biomarkers --labels rule --subtypes .../rq4/rule_subtypes.csv --out .../rq3_rule
```

- **Results:** not written up here yet; `summary.json` files in the shared Google Drive folder, as for run 12.
- **To check:** the chosen assay and patient count for each marker in `rq3_vader/summary.json`. The pins come from
  the assay check on Maitreyee's 08 Nov download; ours is the 11 Nov biospecimen file.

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
- **To check:** `rhat_ok` in `rq1_light/summary.json`.

## 17. RQ3 with VaDER labels from run 16, 23 Nov

`python -m src.pipelines.rq3_biomarkers --labels vader --subtypes ~/PPMI/results/rq1_light/subtypes.csv --out ~/PPMI/results/rq3_vader_light`

- **Contrast:** VaDER fast (1) vs slow (0), labels from run 16 (light). The main RQ3 result should use run 13's
  `rq3_vader/` (labels from run 4); this run is the cross-check until that file is compared.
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

---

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

## Next (as of 23 Nov)

- Run 18 (ON/OFF Part III sensitivity) is running: compare its fast fraction with run 16's 40.5 %. A large drop would
  explain most of the gap to Hähnel's 18 %.
- Compare run 17 with run 13's `rq3_vader/` and run 14 with run 13's `rq3_rule/`; use run 13 in the report.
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

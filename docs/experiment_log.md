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

---

## Summary of what the runs established

1. The pipeline works on the real data and the LTJMM converges at every setting tried (R-hat ≤ 1.04).
2. Hähnel's two subtypes reproduce on 5 of 6 pre-set criteria; the fast subtype is 39 % here vs 18 % published, and
   the search (run 5) shows why.
3. Light and full MCMC give the same answers (runs 3 vs 4).
4. By sex: stability is equal in every run; prediction is lower for women in all eight model/feature/fit
   comparisons but inconclusive under the ±0.10 rule.

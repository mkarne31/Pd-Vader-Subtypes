# RQ1 results: reproducing Hähnel et al. 2024 on PPMI, and reliability by sex

*6 November 2026. Main numbers are from the full Hähnel LTJMM fit (4 chains × 25,000 iterations). Three further runs
are reported as robustness checks: the light fit (4 × 5,000), a hyperparameter search on the light fit, and a
random-forest predictor on the light fit. All numbers are cohort-level aggregates; no patient-level value appears here.*

## Setup

| | |
|---|---|
| Data | PPMI study-data cut of 03 November 2026; visits through 2020 |
| Cohort | 402 patients (135 women, 267 men) after Hähnel's rules; Hähnel had 409 |
| Timescale | LTJMM, 7 outcomes, time since diagnosis and age at diagnosis ÷ 10, sex as covariate, seed 1 |
| VaDER input | LTJMM predictions at −10, 0, +10 years on the common timescale, minus the −10-year value, ÷ SD across patients |
| VaDER | hidden 64, latent size 1, learning rate 1e-4, batch 16, 10 + 50 epochs with early stopping (Hähnel's published PPMI settings) |
| K | smallest K whose prediction strength beats random subtyping (10 repeats of 2-fold CV, 200 permutations, p < 0.05) |
| Final labels | 20 runs, consensus clustering (complete linkage); the cluster with faster mean progression is "fast" |
| Prediction | logistic regression (L2, class-weight balanced), nested 5-fold × 20 repeats; baseline predictors UPDRS I–III, PIGD, MoCA, SCOPA-AUT; "follow-up" adds the year-1 change of each |
| By-sex gaps | women − men, 95 % CI from 2,000 patient bootstrap resamples stratified by sex; verdict "equal" if the CI lies inside ±0.10, "different" if entirely outside, else "inconclusive" |

**Runs** (10-core MacBook):

| Run | LTJMM | R-hat (all / population) | Divergences | Time | Folder |
|---|---|---|---|---|---|
| Full (main) | 4 × 25,000 | 1.018 / 1.006 | 0 | 4.5 h Stan + 8 min | `rq1/` |
| Light | 4 × 5,000 | 1.015 / 1.010 | 0 | 67 min Stan + 26 min | `rq1_light/` |
| Search | light fit, cached; 24 random settings per K from Hähnel's grid | — | — | 14 min | `rq1_light_search/` |
| RF | light fit, cached; random forest with Hähnel's published settings added | — | — | 17 min | `rq1_light_rf/` |

## 1. Reproduction of Hähnel et al. (full fit)

Criteria were fixed before the first run (`handoff.md` section 7).

| Metric | Full fit | Light fit | Hähnel (PPMI) | Criterion | Met |
|---|---|---|---|---|---|
| Patients | 402 | 402 | 409 | near 409 | yes |
| Number of subtypes K | 2 | 2 | 2 | K = 2 by prediction strength | yes |
| Fast / slow | 158 / 244 | 166 / 236 | 74 / 335 | | |
| Fast fraction | 39.3 % | 41.3 % | 18 % | 10–30 % | **no** |
| Fast subtype faster on | 7 of 7 | 7 of 7 | 7 of 7 | ≥ 5 of 7 | yes |
| Men in fast vs slow subtype | 69.6 % vs 64.3 % | 69.9 % vs 64.0 % | 73.0 % vs 65.4 % | men over-represented in fast | yes |
| Baseline AUC (logistic) | 0.685 ± 0.055 | 0.676 ± 0.054 | 0.68 (best of logistic / RF / XGBoost) | within 0.08 | yes |
| Baseline + one visit AUC | 0.728 ± 0.048 | 0.721 ± 0.052 | 0.79 | within 0.08 | yes (0.062) |

**Prediction strength by K, full fit** (mean over 20 splits; null = permuted labels; p = 0.005 is the floor at
200 permutations):

| K | PS | null | p | failed splits |
|---|---|---|---|---|
| 2 | 0.725 | 0.510 | 0.005 | 0 / 20 |
| 3 | 0.565 | 0.350 | 0.005 | 0 / 20 |
| 4 | 0.535 | 0.249 | 0.005 | 0 / 20 |
| 5 | 0.432 | 0.201 | 0.005 | 2 / 20 |

Every K beats random subtyping; the rule (smallest significant K) gives K = 2, as in Hähnel.

**Subtype trajectories** (light fit; the full fit also gives 7 of 7). Mean progression score at +10 years on the common
timescale, in units of the SD across patients at −10 years; higher = worse for every outcome (MoCA inverted).

| Outcome | Fast | Slow | Fast − slow |
|---|---|---|---|
| MDS-UPDRS I | 4.01 | 1.36 | 2.65 |
| MDS-UPDRS II | 3.68 | 1.03 | 2.65 |
| MDS-UPDRS III | 3.37 | 1.47 | 1.90 |
| MDS-UPDRS IV | 2.50 | 1.56 | 0.94 |
| PIGD | 2.88 | 0.63 | 2.25 |
| MoCA (inverted) | 2.16 | −0.05 | 2.21 |
| SCOPA-AUT | 3.94 | 1.72 | 2.23 |

The fast subtype declines faster on every outcome; the largest separations are UPDRS I–II, PIGD, SCOPA-AUT and
cognition (the slow subtype shows essentially no cognitive decline). UPDRS IV separates least, as expected for a
late-emerging outcome.

**Full vs light fit.** Going from 5,000 to 25,000 iterations per chain moved 8 patients across the boundary and
changed every AUC by ≤ 0.01; all verdicts are identical. The light fit is adequate for this pipeline.

**Reading.** Five of six criteria are met. The structure reproduces: two subtypes, one faster on everything, more men
in it, predictable from baseline at the same AUC as Hähnel's best model. What differs is where the boundary falls: our
fast subtype holds 39 % of patients, theirs 18 %. The hyperparameter search below shows why.

## 2. Robustness: hyperparameters and the prediction model

**Hyperparameter search** (24 random settings per K from Hähnel's grid, scored by held-out loss, on the light fit).
The search preferred a learning rate of 0.01 (published: 1e-4). Under those settings:

| K | setting (lr, batch, hidden, latent) | PS | null | p | failed splits |
|---|---|---|---|---|---|
| 2 | 0.01, 16, 16, 2 | 0.648 | 0.679 | 1.000 | 0 / 20 |
| 3 | 0.01, 64, 64, 1 | 0.573 | 0.392 | 0.005 | 0 / 20 |
| 4 | 0.01, 16, 16, 2 | 0.486 | 0.293 | 0.005 | 11 / 20 |
| 5 | 0.01, 16, 16, 2 | 0.472 | 0.240 | 0.005 | 14 / 20 |

K = 2 is **not** better than random under the searched settings, so the rule picks **K = 3** with clusters of 144, 198
and 60 patients. The fastest cluster (60 patients, **14.9 %**, **73.3 % men** vs 65.2 % in the rest, faster on 7 of 7
outcomes) is predicted from baseline at AUC **0.702 ± 0.082** and with one follow-up visit at **0.784 ± 0.065** — in
size, sex composition and predictability almost exactly Hähnel's fast subtype (18 %, 73.0 %, 0.68 / 0.79). The cost is
stability: 20-run ARI 0.68 and 92 % of patients keep their cluster, against 0.90 and 98 % for the two-cluster solution.

So the fast-progressing tail that Hähnel describes is in the data. Whether it appears as the upper part of a two-way
split (~40 % of patients, very stable) or as the top cluster of a three-way split (~15 %, less stable) depends on
VaDER's learning rate. Under Hähnel's published settings and our pre-set rule the answer is K = 2 at 39 %; under a
search like the one Hähnel ran, the picture matches theirs more closely but with K = 3. We report both.

**Random forest** (Hähnel's published PPMI settings, no search; same subtypes as the light fit):

| Model | Baseline AUC | Baseline + one visit AUC |
|---|---|---|
| Logistic regression | 0.676 ± 0.054 | 0.721 ± 0.052 |
| Random forest | 0.636 ± 0.049 | 0.693 ± 0.051 |

Logistic regression is the better of our two models, so "best of our models" is the logistic number and the comparison
with Hähnel's best-of-three is like for like.

## 3. Reliability by sex (the research question)

**Full fit, two subtypes:**

| Measure | Women (n = 135) | Men (n = 267) | Gap W − M [95 % CI] | Verdict |
|---|---|---|---|---|
| Stability: share of patients in the same subtype across 20 runs | 99.0 % | 97.8 % | +0.012 [−0.002, +0.025] | **equal** |
| Baseline AUC (pooled out-of-fold) | 0.574 | 0.723 | −0.149 [−0.273, −0.022] | **inconclusive** |
| Baseline + one visit AUC (pooled) | 0.636 | 0.763 | −0.127 [−0.245, −0.009] | **inconclusive** |

Pooled overall AUCs 0.677 (baseline) and 0.725 (follow-up); compare the by-sex values with these. Fast subtype by sex:
36 % of women (48 / 135) and 41 % of men (110 / 267). 20-run ARI 0.90 ± 0.06.

**The same gaps in every other run:**

| Run | Stability gap | Baseline AUC gap (W − M) | Follow-up AUC gap (W − M) |
|---|---|---|---|
| Full fit, logistic | +0.012 [−0.002, +0.025] equal | −0.149 [−0.273, −0.022] | −0.127 [−0.245, −0.009] |
| Light fit, logistic | +0.011 [−0.003, +0.025] equal | −0.122 [−0.244, −0.000] | −0.106 [−0.224, +0.013] |
| Light fit, random forest | (same subtypes) | −0.123 [−0.237, −0.005] | −0.101 [−0.217, +0.016] |
| Search (K = 3, fastest vs rest), logistic | 0.000 [−0.028, +0.027] equal | −0.226 [−0.397, −0.053] | −0.058 [−0.265, +0.127] |

All prediction gaps are "inconclusive" under the pre-set rule.

**Reading.**
- **Stability is equally reliable for women and men**, in every run: the gap is at most 0.012 and its interval is far
  inside the ±0.10 margin.
- **Predictability is lower for women in every analysis, but not provably so.** Across two fits, two prediction models
  and two feature sets, the subtype of women is predicted less well than that of men, by 0.10–0.15 AUC (at baseline,
  women are close to chance: 0.57–0.59; in the three-cluster solution 0.52). Seven of eight intervals exclude zero,
  but all of them cross the −0.10 margin, so the rule fixed in advance returns "inconclusive" every time. With 135
  women (48 fast) the study cannot rule a gap of this size in or out — the power limit written into the proposal.
  The consistent direction is the finding to report; the magnitude needs a larger cohort.

## 4. Limitations

- Logistic regression and random forest only; Hähnel also used XGBoost (their best of three was 0.68, ours 0.685).
- Stability is over model reruns (seeds). Stability over patient bootstrap resamples, also planned in the proposal,
  is not implemented yet.
- The inner cross-validation chose the strongest regularisation in the grid (λ = 1000) in most folds. AUC is a ranking
  measure and is little affected; the grid could be extended downward.
- Hyperparameters were either Hähnel's published values or a 24-setting search, not their 360-setting × 20-repeat
  search; section 2 shows the result depends on this choice.
- Part III / PIGD use OFF-state exams only; visits with only an ON-state exam contribute no Part III (15–30 % of annual
  visits from year 1). `DROP_ON_ONLY_PART3 = False` is available as a sensitivity check.
- Follow-up predictors are complete for 286 of 402 patients; the rest are imputed inside the CV folds.
- Our PyTorch VaDER differs from Hähnel's TensorFlow one in minor architectural details (`src/model/vader.py`).
- Data use: all numbers here are cohort-level aggregates. Whether such aggregates may pass through an AI tool is still
  the open question for the instructor (`handoff.md` section 1).

## 5. One-paragraph summary

On 402 de novo PPMI patients (03 Nov 2026 cut) a lightweight re-implementation of Hähnel et al.'s LTJMM + VaDER
pipeline reproduces two progression subtypes: the fast subtype declines faster on all seven outcomes, contains more men
(69.6 % vs 64.3 %), and is predicted from baseline with AUC 0.685 (Hähnel 0.68) and 0.728 with one follow-up visit
(0.79). The fast subtype is larger than Hähnel's (39 % vs 18 %); a hyperparameter search recovers a cluster of their
size and composition (15 %, 73 % men, AUC 0.70 / 0.78) but as the top of a three-cluster, less stable solution. By sex,
subtype assignment is equally stable for women and men (gap +0.01, CI inside ±0.10). Prediction from early visits is
less accurate for women in every analysis (gap −0.10 to −0.15 AUC), but the intervals cross the ±0.10 margin, so by
the pre-set rule the difference is inconclusive: a consistent direction that this cohort is too small to confirm.

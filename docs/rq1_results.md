# RQ1 results: reproducing Hähnel et al. 2024 on PPMI, and reliability by sex

*6 November 2026. Preliminary: these numbers come from the light LTJMM fit (`--ltjmm light`, 4 chains × 5,000
iterations, R-hat 1.015, 0 divergences). The full Hähnel fit (4 × 25,000) started at 05:06 and will replace or confirm
them; a `--search 24` hyperparameter variant is also running. All numbers are aggregates; no patient-level value
appears here.*

## Setup

| | |
|---|---|
| Data | PPMI study-data cut of 03 November 2026; visits through 2020 |
| Cohort | 402 patients (135 women, 267 men) after Hähnel's rules; Hähnel had 409 |
| Timescale | LTJMM, 7 outcomes, time since diagnosis and age at diagnosis ÷ 10, sex as covariate, seed 1 |
| VaDER input | LTJMM predictions at −10, 0, +10 years on the common timescale, minus the −10-year value, ÷ SD across patients |
| VaDER | hidden 64, latent size 1, learning rate 1e-4, batch 16, 10 + 50 epochs with early stopping (Hähnel's published PPMI settings) |
| K | smallest K whose prediction strength beats random subtyping (10 repeats of 2-fold CV, 200 permutations) |
| Final labels | 20 runs, consensus clustering (complete linkage); the cluster with faster mean progression is "fast" |
| Prediction | logistic regression (L2, class-weight balanced), nested 5-fold × 20 repeats; baseline predictors UPDRS I–III, PIGD, MoCA, SCOPA-AUT; "follow-up" adds the year-1 change of each |
| By-sex gaps | women − men, 95 % CI from 2,000 patient bootstrap resamples stratified by sex; verdict "equal" if the CI lies inside ±0.10, "different" if entirely outside, else "inconclusive" |

Run time on a 10-core MacBook: LTJMM 67 min, VaDER (K selection + 20 runs) 1.5 min, prediction models 25 min.

## 1. Reproduction of Hähnel et al.

Criteria were fixed before the run (`handoff.md` section 7).

| Metric | Ours | Hähnel (PPMI) | Criterion | Met |
|---|---|---|---|---|
| Patients | 402 | 409 | near 409 | yes |
| Number of subtypes K | 2 | 2 | K = 2 by prediction strength | yes |
| Fast / slow | 166 / 236 | 74 / 335 | | |
| Fast fraction | 41.3 % | 18 % | 10–30 % | **no** |
| Fast subtype faster on | 7 of 7 outcomes | 7 of 7 | ≥ 5 of 7 | yes |
| Men in fast vs slow subtype | 69.9 % vs 64.0 % | 73.0 % vs 65.4 % | men over-represented in fast | yes |
| Baseline AUC | 0.676 ± 0.054 (100 folds) | 0.68 (best of logistic / RF / XGBoost) | within 0.08 | yes |
| Baseline + one visit AUC | 0.721 ± 0.052 | 0.79 | within 0.08 | yes (0.069) |

**Prediction strength by K** (mean over 20 splits; null = permuted labels; p = 0.005 is the floor at 200 permutations):

| K | PS | null | p | failed splits |
|---|---|---|---|---|
| 2 | 0.714 | 0.510 | 0.005 | 0 / 20 |
| 3 | 0.570 | 0.352 | 0.005 | 0 / 20 |
| 4 | 0.521 | 0.248 | 0.005 | 0 / 20 |
| 5 | 0.444 | 0.202 | 0.005 | 4 / 20 |

Every K beats random subtyping; the rule (smallest significant K) gives K = 2, as in Hähnel.

**Subtype trajectories.** Mean progression score at +10 years on the common timescale (units: SD across patients at
−10 years); higher = worse for every outcome (MoCA is inverted).

| Outcome | Fast | Slow | Fast − slow |
|---|---|---|---|
| MDS-UPDRS I | 4.01 | 1.36 | 2.65 |
| MDS-UPDRS II | 3.68 | 1.03 | 2.65 |
| MDS-UPDRS III | 3.37 | 1.47 | 1.90 |
| MDS-UPDRS IV | 2.50 | 1.56 | 0.94 |
| PIGD | 2.88 | 0.63 | 2.25 |
| MoCA (inverted) | 2.16 | −0.05 | 2.21 |
| SCOPA-AUT | 3.94 | 1.72 | 2.23 |

The fast subtype declines faster on every outcome. The largest separations are in UPDRS I–II, PIGD, SCOPA-AUT and
cognition: the slow subtype shows essentially no cognitive decline, the fast one does. UPDRS IV separates least, as
expected for a late-emerging outcome.

**Reading.** Five of six criteria are met. The structure reproduces: two subtypes, one faster on everything, more men in
it, predictable from baseline at the same AUC as Hähnel's best model. What differs is where the boundary falls: our fast
subtype holds 41 % of patients, theirs 18 %. With a one-dimensional latent space, VaDER splits a continuum of progression
rates into two Gaussians, and the cut point is sensitive to details we did not match exactly (PyTorch LSTM instead of
their peephole LSTM, no hyperparameter search, the 2026 data cut with longer follow-up for the same patients). This is
"same subtypes, more generous boundary", not a different structure, and it is itself a reliability finding: the fast /
slow split is stable within our setup (next section) but its size is not pinned down across implementations.

## 2. Reliability by sex (the research question)

| Measure | Women (n = 135) | Men (n = 267) | Gap W − M [95 % CI] | Verdict |
|---|---|---|---|---|
| Stability: share of patients in the same subtype across the 20 runs | 98.9 % | 97.8 % | +0.011 [−0.003, +0.025] | **equal** |
| Baseline AUC (pooled out-of-fold) | 0.589 | 0.711 | −0.122 [−0.244, −0.000] | **inconclusive** |
| Baseline + one visit AUC (pooled) | 0.641 | 0.747 | −0.106 [−0.224, +0.013] | **inconclusive** |

Overall: 20-run ARI 0.90 ± 0.06; 98.2 % of patients keep their subtype across runs. Pooled overall AUCs 0.674 (baseline)
and 0.715 (follow-up); compare the by-sex values with these, not with the fold means. Fast subtype by sex: 37 % of women
(50 / 135) and 43 % of men (116 / 267).

**Reading.**
- **Stability is equally reliable for women and men.** The gap is 0.01 with an interval ten times narrower than the
  margin.
- **Predictability is not settled.** In both feature sets the point estimate says women's subtype is harder to predict
  from early visits (by 0.11–0.12 AUC; at baseline women are close to chance, 0.59). The intervals are ±0.12 wide, so
  they straddle the ±0.10 margin and the pre-set rule returns "inconclusive". The direction is the same in both
  analyses, which is worth stating, but with 135 women (50 fast) the study cannot rule a gap of this size in or out —
  exactly the power limit written into the proposal.

## 3. Limitations of this result

- Light MCMC (5,000 iterations per chain) rather than Hähnel's 25,000. R-hat < 1.05 for every parameter, including the
  per-patient effects, so the posterior means VaDER uses are converged; the full fit will say how much they move.
- Logistic regression only. Hähnel's AUCs are the best of three models; a random-forest variant (`--rf`) is pending.
- Stability here is over model reruns (seeds). Stability over patient bootstrap resamples, also planned in the
  proposal, is not implemented yet.
- The inner cross-validation chose the strongest regularisation in the grid (λ = 1000) in most folds. AUC is a ranking
  measure and is little affected, but the grid could be extended downward.
- Part III / PIGD use OFF-state exams only; visits with only an ON-state exam contribute no Part III (15–30 % of annual
  visits from year 1). `DROP_ON_ONLY_PART3 = False` is available as a sensitivity check.
- Follow-up predictors are complete for 286 of 402 patients; the rest are imputed inside the CV folds.
- Data use: all numbers here are cohort-level aggregates. Whether such aggregates may pass through an AI tool is still
  the open question for the instructor (`handoff.md` section 1).

## 4. Pending

- Full LTJMM fit (`$PPMI_RESULTS_DIR/rq1/`, started 05:06 on 6 Nov, ~6 h).
- `--search 24` on the cached light fit (`rq1_light_search/`): does the fast fraction move under other hyperparameters?
- `--rf` on the cached light fit: random-forest AUCs on the same subtypes.
- A forced `--k 2` run is not needed: K = 2 was chosen.

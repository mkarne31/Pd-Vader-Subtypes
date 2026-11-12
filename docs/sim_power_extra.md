# More power simulations: what RQ2 and RQ3 can detect (synthetic data only)

*12 November 2026. Code: `src/pipelines/sim_power_extra.py` (uses `src/eval/power.py`, `src/eval/compare.py` and
`rq3_biomarkers.analyse`). Inputs are group sizes from the experiment log only; no PPMI data was used, so these
tables can be shared. Reproduce with `python -m src.pipelines.sim_power_extra --out <folder>` (about 5 minutes).*

## 1. RQ2: women-minus-men AUC gaps for later rapid progression

Same simulation and rule as `sim_detectable_gap.md` (binormal scores, 95 % bootstrap stratified by sex, ±0.10
margin, 400 cohorts × 1,000 resamples), with the RQ2 outcome groups: 105 women (24 rapid) and 226 men (61 rapid).
Men's AUC 0.65 or 0.73 (the range of the run 8 rows).

| auc_men | true_gap | auc_women | different_% | inconclusive_% | equal_% | excludes_0_% | mean_half_width |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.65 | 0 | 0.65 | 0 | 100 | 0 | 5 | 0.149 |
| 0.65 | -0.1 | 0.55 | 2 | 98 | 0 | 22.75 | 0.153 |
| 0.65 | -0.15 | 0.5 | 11 | 89 | 0 | 45.5 | 0.154 |
| 0.65 | -0.2 | 0.45 | 24.75 | 75.25 | 0 | 71.75 | 0.153 |
| 0.65 | -0.25 | 0.4 | 44.75 | 55.25 | 0 | 87.5 | 0.152 |
| 0.73 | 0 | 0.73 | 0 | 100 | 0 | 4.5 | 0.136 |
| 0.73 | -0.1 | 0.63 | 1.5 | 98.5 | 0 | 24 | 0.146 |
| 0.73 | -0.15 | 0.58 | 12.5 | 87.5 | 0 | 48.5 | 0.149 |
| 0.73 | -0.2 | 0.53 | 26.25 | 73.75 | 0 | 74.75 | 0.15 |
| 0.73 | -0.25 | 0.48 | 45.75 | 54.25 | 0 | 88.25 | 0.151 |

- The interval half-width is about **0.15** (RQ1: 0.11), as run 8 found. "Equal" never happens and "different"
  needs a true gap of about −0.25 to reach even a 45 % chance. Every RQ2 by-sex verdict was going to be
  "inconclusive" whatever the truth; the direction across rows is all the data can say.

## 2. RQ2: can the paired test tell subtype-mediated from direct prediction?

Power of the paired DeLong test (two-sided, α = 0.05) on 331 patients with 85 rapid, when the direct score has AUC
0.625 (baseline, run 8) or 0.76 (baseline + year 1) and the subtype score is lower by the given amount; `rho` is the
correlation of the two scores' noise. Both are logistic regressions on the same features, so a high `rho` is the
likely case. 500 cohorts per row.

| auc_reference | rho | true_difference | power_% | mean_estimate | sd_estimate |
|---:|---:|---:|---:|---:|---:|
| 0.625 | 0.3 | 0 | 5.2 | 0.002 | 0.043 |
| 0.625 | 0.3 | -0.05 | 21.6 | -0.048 | 0.043 |
| 0.625 | 0.3 | -0.075 | 44.6 | -0.077 | 0.044 |
| 0.625 | 0.3 | -0.1 | 63.8 | -0.102 | 0.043 |
| 0.625 | 0.3 | -0.15 | 94.6 | -0.153 | 0.043 |
| 0.625 | 0.5 | 0 | 4 | -0.002 | 0.035 |
| 0.625 | 0.5 | -0.05 | 27.8 | -0.049 | 0.036 |
| 0.625 | 0.5 | -0.075 | 50.2 | -0.073 | 0.035 |
| 0.625 | 0.5 | -0.1 | 78 | -0.102 | 0.037 |
| 0.625 | 0.5 | -0.15 | 97.2 | -0.15 | 0.038 |
| 0.625 | 0.7 | 0 | 5.2 | 0.001 | 0.029 |
| 0.625 | 0.7 | -0.05 | 40.2 | -0.05 | 0.028 |
| 0.625 | 0.7 | -0.075 | 74.8 | -0.075 | 0.028 |
| 0.625 | 0.7 | -0.1 | 94.8 | -0.1 | 0.027 |
| 0.625 | 0.7 | -0.15 | 100 | -0.151 | 0.029 |
| 0.76 | 0.3 | 0 | 5.2 | 0.003 | 0.036 |
| 0.76 | 0.3 | -0.05 | 26.6 | -0.048 | 0.038 |
| 0.76 | 0.3 | -0.075 | 51.2 | -0.077 | 0.039 |
| 0.76 | 0.3 | -0.1 | 71.8 | -0.102 | 0.04 |
| 0.76 | 0.3 | -0.15 | 98 | -0.153 | 0.039 |
| 0.76 | 0.5 | 0 | 5 | -0.001 | 0.03 |
| 0.76 | 0.5 | -0.05 | 34 | -0.049 | 0.032 |
| 0.76 | 0.5 | -0.075 | 62.8 | -0.074 | 0.032 |
| 0.76 | 0.5 | -0.1 | 85 | -0.101 | 0.033 |
| 0.76 | 0.5 | -0.15 | 99 | -0.15 | 0.034 |
| 0.76 | 0.7 | 0 | 4.8 | 0.001 | 0.025 |
| 0.76 | 0.7 | -0.05 | 49.6 | -0.05 | 0.025 |
| 0.76 | 0.7 | -0.075 | 81.2 | -0.075 | 0.026 |
| 0.76 | 0.7 | -0.1 | 97.8 | -0.099 | 0.025 |
| 0.76 | 0.7 | -0.15 | 100 | -0.151 | 0.027 |

![Power of the paired DeLong test](report/figures/fig_paired_power.png)
(`docs/report/figures/make_power_figure.py`; the dashed line is run 8's observed difference.)

- Run 8's differences were −0.074 (baseline) and −0.080 (baseline + year 1). At those sizes the paired test has
  about **45-75 %** power at baseline and **50-80 %** with year 1, depending on `rho`. A non-significant re-score
  would therefore not show that the two approaches are equal; a significant one would be a real finding.
- The standard deviation of the estimated difference (0.025-0.045) is the precision to quote next to the estimate.

## 3. RQ3: subtype × sex interactions

**Continuous markers.** Minimal detectable interaction (80 % power) in units of the residual SD, from the OLS
standard error with the RQ1 cells (women 48 fast / 87 slow; men 110 fast / 157 slow), when all, 75 % or 50 % of
patients have the marker; α = 0.05, and 0.05 / 6 as a rough stand-in for the FDR correction across six markers.

| coverage | n_patients | alpha | mde_interaction_sd | mde_overall_effect_sd | mde_effect_in_women_sd |
|---:|---:|---:|---:|---:|---:|
| 1 | 402 | 0.05 | 0.612 | 0.286 | 0.504 |
| 1 | 402 | 0.05/6 | 0.761 | 0.355 | 0.626 |
| 0.75 | 302 | 0.05 | 0.707 | 0.33 | 0.582 |
| 0.75 | 302 | 0.05/6 | 0.878 | 0.41 | 0.722 |
| 0.5 | 201 | 0.05 | 0.866 | 0.405 | 0.712 |
| 0.5 | 201 | 0.05/6 | 1.076 | 0.503 | 0.885 |

- With every patient measured, an overall subtype difference of about **0.3 SD** is detectable, but a sex
  *interaction* must be about **0.6-0.8 SD**, roughly twice as large (the interaction contrasts four cells and the
  women's fast cell has 48 patients). Coverage below 75 % pushes it towards 1 SD. RQ3's interaction tests can only
  find large sex-specific effects; report intervals, not just q-values.

**SAA status.** About 88 % of PD patients are SAA positive. Power for an interaction odds ratio (no main effects),
through the RQ3 model itself, so runs the pipeline would skip (a cell all positive, or separation) count as not
detected. 400 cohorts per row.

| coverage | prevalence | interaction_or | power_% | estimable_% |
|---:|---:|---:|---:|---:|
| 1 | 0.88 | 0.2 | 80.5 | 100 |
| 1 | 0.88 | 0.33 | 42 | 100 |
| 1 | 0.88 | 0.5 | 21.2 | 100 |
| 1 | 0.88 | 1 | 5 | 100 |
| 1 | 0.88 | 2 | 6.5 | 96 |
| 1 | 0.88 | 3 | 11 | 89 |
| 1 | 0.88 | 5 | 13.8 | 72 |
| 0.75 | 0.88 | 0.2 | 72.2 | 99.8 |
| 0.75 | 0.88 | 0.33 | 36.8 | 100 |
| 0.75 | 0.88 | 0.5 | 13.8 | 100 |
| 0.75 | 0.88 | 1 | 4.2 | 99.2 |
| 0.75 | 0.88 | 2 | 4.8 | 92.2 |
| 0.75 | 0.88 | 3 | 3.2 | 81.2 |
| 0.75 | 0.88 | 5 | 4 | 61 |

- Only a large *drop* in positivity among fast women (odds ratio 0.2, i.e. about 60 % positive instead of 88 %)
  is reliably detectable. Increases cannot be detected at all: positivity is already near the ceiling, so the
  women-fast cell saturates and the model often cannot be estimated (`estimable_%`). The SAA × sex interaction
  is essentially a descriptive result in this cohort.

## Caveats
- Binormal scores and Gaussian residuals; real data add classifier-fitting noise (RQ2) and skew (RQ3), so these are
  best cases, like `sim_detectable_gap.md`.
- The FDR stand-in (α / 6) is conservative for Benjamini-Hochberg when several markers have effects.

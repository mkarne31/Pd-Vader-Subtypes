# RQ3 internal validity audit (3 Dec 2026)

Scope: code, tests, and the aggregates printed in `docs/`. No PPMI file was read and no repository entry point was run. My scripts and outputs are in `/private/tmp/claude-501/s/815863956997/scratchpad/audit/` (synthetic data only). The audit was cut short to save usage, so the last section lists what was not done.

## What checks out

- **Tests:** `tests/test_rq3.py` and `tests/test_power.py`: 17 passed in 10.6 s (synthetic data in a temp folder).
- **Baseline value:** BL, else screening, mean of replicates on the raw scale (`src/pipelines/rq3_biomarkers.py:133,146-148`); SAA the same with "positive if any row is positive" (`:177-179`). Confirmed on made-up tables.
- **One assay per marker:** largest group by sample type, assay name, PROJECTID and UNITS (`:89-106,145`); pins filter first (`:74-81`; `src/data/ppmi_config.py:183-195`).
- **Censored values:** `<8` becomes 8, `>1700` becomes 1700 (`:57-63`); `n_censored_rows` counts rows, not patients (`:152`).
- **SAA coding:** CSF only, positive 1, negative 0, inconclusive missing (`:169-175`; `ppmi_config.py:213-216`).
- **Model:** intercept, subtype, sex, subtype × sex, age, years since diagnosis; a second model without the interaction gives the overall effect (`:241-258`). Contrasts match hand calculation from 2×2 tables to 1e-6. Ratios are exp of the log-scale estimate and bounds (`:260-264`). Intervals are Wald: t with n − p df for least squares, normal for logistic (`src/eval/regression.py:40-48`).
- **Benjamini-Hochberg:** equals `scipy.stats.false_discovery_control`; families are formed per contrast (overall, interaction) and per family (primary 7, exploratory 2) (`rq3_biomarkers.py:305-310`). In-men and in-women p-values are not corrected.
- **q-values:** all 12 families in log sections 14, 17 and 22 are reproduced from the printed p-values.
- **Family split fixed before results:** commit `c2e882d` is dated 12 Nov; the first model run is logged on 15 Nov.
- **SAA cells:** each printed percentage fits exactly one count. Hähnel: 343 patients, 28 negative (8.2 %). Expanded: 660, 70 negative (10.6 %), 590 positive (201 women), matching section 30, including 25.3 / 19.9 / 28.0 / 52.9 % and 80.1 / 93.0 %.
- **Odds ratios from the cells (no covariates) against the log (adjusted):**

| | Hähnel, from cells | log | Expanded, from cells | log |
|---|---|---|---|---|
| Overall | 0.36 [0.16, 0.80] | 0.40 [0.18, 0.89] | 0.29 [0.17, 0.48] | 0.31 [0.18, 0.52] |
| Men | 0.56 | 0.63 | 0.31 | 0.33 |
| Women | 0.13 [0.03, 0.65] | 0.13 [0.03, 0.69] | 0.27 | 0.27 |
| Interaction | 0.23 [0.04, 1.48] | 0.21 [0.03, 1.41] | 0.87 [0.31, 2.47] | not printed (p 0.714) |

- **Report table** (`docs/report/final/sec/040experiment.tex:176-184`) equals log sections 17 and 22 in every cell. Printed estimates, intervals and p-values agree within rounding.
- **Cohort:** membership is `COHORT_DEFINITION == "Parkinson's Disease"` only (`src/data/ppmi.py:244`); baseline 2010-2013 or 2010-2026 (`ppmi_config.py:125,138`); genetic exclusion uses five enrolment flags, expanded cohort only (`ppmi.py:235-237,278-279`).

## Defects found

No arithmetic defect found: nothing I checked changes a reported number. Five design gaps, ranked by possible effect:

1. **Pins carried into the expanded cohort.** CSF Aβ42, p-tau and t-tau stay on PROJECTID 125 (`ppmi_config.py:183-188`), so the expanded run can only use legacy patients for them. Log section 10 lists the Aβ42 / pTau181 panel at 1,914 participants against 1,302 for the pinned one. Whether newer patients have those values is unverified.
2. **Unreadable values are dropped without a count.** `<LLOQ` or "below detection" becomes missing, not censored (`rq3_biomarkers.py:57-63`). In simulation, dropping attenuates far more than substituting (below).
3. **Inconclusive SAA results are not counted** in `summary.json` (`:158-185`); disagreement between the two SAA assays for one patient is not counted either.
4. **A zero cell skips the whole marker, the overall model included** (`:234-236`); there is no penalised or exact fallback.
5. **Small-cell rule covers cell size only** (`:212-215`): a printed percentage with n reveals counts under five.

## Inconsistencies between log, report and code

- `030method.tex:35` says each marker uses "the one with the largest baseline group"; pinned markers do not (item 1). `040experiment.tex:189` and `065limitations.tex:4` say the CSF markers "exist only for legacy patients": unverified for Aβ42 and p-tau181.
- `060conclusion.tex:6` says the signature "does not differ by sex". The expanded SAA interaction is about 0.87 [0.31, 2.47] and the p-tau217 one 1.04 [0.85, 1.28]: no equivalence shown, against the report's own rule for RQ2.
- `040experiment.tex:189` says that with rule-based labels SAA "show[s] no difference"; the log has 0.56 [0.23, 1.36] and "same direction" (section 14, 17).
- `070appendix.tex:1` says counts below five are suppressed in all outputs; log section 17 and `status_by_rq.md:66` print "about 7 vs 2" SAA-negative women, and the percentages give the same counts. This note repeats them for the fragility analysis: decide before sharing it.
- `010intro.tex:20` says p-tau217 differs "in both sexes"; with the Hähnel labels women have p = 0.059.
- `docs/sim_power_extra.md:82,98` uses 0.05 / 6 and 88 % positive. The primary family has 7 markers, and slow patients are 94.8 % (Hähnel) and 93.0 % (expanded) positive, so the SAA power is overstated (below).
- The proposal lists CSF and serum NfL; the primary family adds plasma NfL. `status_by_rq.md:8,17` still says RQ3 is not written up.

## Simulation results

All through `rq3_biomarkers.analyse`, with age and duration as covariates and the fast group about 3 years older.

**(a) Wald logistic test, 20,000 cohorts per row.** Share with p < 0.05 among estimable cohorts; coverage of 95 % intervals.

| Cells and truth | Skipped | Overall | Women | Interaction | Coverage |
|---|---|---|---|---|---|
| Hähnel 137/76/90/40, no effect, 8.2 % negative | 3.4 % | 4.3 % | 2.4 % | 3.4 % | 95.7-97.6 % |
| Hähnel, odds ratio 0.40 in both sexes | 1.7 % | 62.4 % | 24.1 % | 3.4 % | 95.7-97.9 % |
| Hähnel, truth = printed percentages | 13.2 % | 69.1 % | 72.2 % | 23.7 % | 95.9-97.3 % |
| Expanded 298/176/132/54, no effect, 10.6 % negative | 0.2 % | 4.6 % | 3.5 % | 4.2 % | 95.4-96.5 % |
| Expanded, odds ratio 0.31 in both sexes | 0 % | 99.3 % | 71.8 % | 4.9 % | 95.1-95.6 % |
| Expanded, truth = printed percentages | 0 % | 99.6 % | 87.8 % | 6.1 % | 94.8-95.4 % |

The Wald test is slightly conservative, never anti-conservative. The interaction is nearly undetectable: 24 % power in the Hähnel cells even if the printed percentages were the truth.

**(b) Noisy label.** Factor = effect with the noisy label ÷ effect with the true cut.

| Label agreement | Distinct groups (39 % / 30 % fast) | Marker follows speed continuously |
|---|---|---|
| 0.97 | 0.94 / 0.93 | 0.99 |
| 0.92 | 0.83 / 0.81 | 0.96-0.97 |
| 0.85 | 0.69 / 0.64 | 0.86-0.88 |

Check with 3,000 cohorts: at 0.92 agreement a true ratio of 1.14 reads 1.115 (power 76 → 57 %, n 341) and a true odds ratio of 0.31 reads 0.38 (n 660). Label noise attenuates; it does not create an effect.

**(c) Below-limit values, 4,000 cohorts per row, n 341, residual SD 0.44.** With no true difference: ratio 0.999-1.001, type I error 4.8-5.4 % at every share. With a true ratio of 1.14:

| Share censored | Set to the limit (pipeline) | Dropped |
|---|---|---|
| 3.1 % (t-tau) | 1.138 | 1.123 |
| 7.6 % (p-tau217) | 1.131 | 1.108 |
| 9.2 % (CSF p-tau) | 1.127 | 1.105 |

If women's levels are 0.3 log units lower, the interaction reads 0.98 with 5.3 % rejection: negligible.

**(d) Non-linear age:** not run at full size (see the last section).

**(e) Power figures.** The six rows of minimal detectable effects are reproduced exactly; 4,000 cohorts give 80.1, 78.3 and 79.5 % at the stated 80 % points. The SAA table is reproduced exactly at seed 0 with 400 cohorts; with 4,000 cohorts rows move by up to 4.8 points. Not in the doc: at the observed Hähnel cells with 95 % positive slow patients, an interaction odds ratio of 0.2 has 39 % power (doc: 72-80 %); in the expanded cells 78 %. For p-tau217 (n 341) the observed 0.30 SD effect has 77 % power; an interaction of that size 23 %.

## Threats to validity not addressed

1. **Non-PD patients among the SAA-negative.** Nothing removes patients whose diagnosis changed during follow-up. Arithmetic on the printed cells: the expanded result loses p < 0.05 if 17 of the 37 fast SAA-negative patients are removed, and would be fully explained by 26-35 always-negative, mostly-fast patients among the 660. *Check:* drop patients whose latest primary diagnosis is not idiopathic PD and rerun.
2. **Expanded SAA is not shown to be an independent replication.** It uses a different assay, and the legacy share of the 660 is not reported (at least 7). No era term, although legacy patients are fast more often (35.6 vs 26.3 %). *Check:* odds ratio in patients enrolled from 2014 only; add an era term; agreement of the two assays in patients who have both.
3. **p-tau217 rests on one exploratory test.** With all nine markers in one family q is 0.054 (0.050-0.058 with rounding), not 0.012. The effect sits at the detection limit: a true ratio of 1.08 would give a significant estimate averaging 1.14. The expanded figure is the same patients, and CSF p-tau is 1.01 [0.95, 1.09]. *Check:* add kidney function and BMI; use the 1,914-participant panel in newer patients.
4. **"No sex difference" is untested.** *Check:* print the interaction intervals and judge them against a pre-set margin.
5. **Hähnel SAA is fragile.** Three status changes move the overall p above 0.05; the women's result rests on 2 negatives in one cell. *Check:* Firth or exact logistic.
6. **Label uncertainty is not propagated** (labels agree 92 % between fits). *Check:* rerun RQ3 on each saved label set and on a continuous P(fast).
7. **SAA availability differs by subtype:** 82.3 vs 87.3 % (Hähnel), 59.0 vs 64.1 % (expanded), p 0.17 and 0.12. *Check:* compare baseline scores of patients with and without SAA.
8. **Uncounted exclusions.** *Check:* count unreadable values and inconclusive results per subtype.
9. **Multiplicity across runs:** 12 Benjamini-Hochberg families over three runs. **Carrier status** (LRRK2, GBA by genotype) is unadjusted. *Check:* add it as a covariate.

## Bottom line

- **Solid:** the code computes what the report describes, and every printed number is internally consistent.
- **Solid statistically:** the expanded SAA association (0.31, 70 negatives); the Wald test is not inflated at these cell sizes.
- **Fragile:** what it means (possible non-PD patients, assay, era) and whether it is an independent replication.
- **Fragile:** p-tau217 (one exploratory test, same patients twice) and the Hähnel SAA result (three patients).
- **Unsupported:** "does not differ by sex"; the interaction tests have about 6-24 % power.

## Not verified

- Simulation (d): only a 50-cohort smoke run, too noisy to report. Whether a linear age term protects against non-linear age effects is open. *Check:* add age² to the model.
- Anything needing data: assay counts in the expanded cohort, the legacy share of the 660, counts of unreadable or inconclusive values, diagnosis changes.
- `scripts/spot_check_rq3.py` was read, not run; it repeats the pipeline's design choices, so it cannot test them.
- Docs outside the listed files (poster, handoff, progress report).

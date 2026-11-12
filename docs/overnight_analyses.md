# Analyses added on 12 November 2026 (branch `overnight-analyses`)

*Code and synthetic data only: nothing here has run on PPMI data yet. Run the commands in a plain terminal
(`scripts/run_remaining_analyses.sh` runs all of them in order). Every new step writes an aggregate
`summary.json` and a `run.log` into its own folder in `$PPMI_RESULTS_DIR`; files marked "patient level"
stay there and are never committed or shown to an AI tool.*

## What was still open after runs 1-10

The proposal (`docs/proposal/`), the experiment log ("Next, as of 11 Nov") and the midterm's limitations listed
these; each is now implemented and tested on made-up data.

| Open item | Where it was promised | New code | Run time on PPMI (estimate) |
|---|---|---|---|
| Stability over patient bootstrap resamples | proposal "Reliability"; `rq1_results.md` limitations | `src/pipelines/stability_bootstrap.py` | 10-20 min |
| RQ2 paired subtype-vs-direct test, calibration | experiment log run 8 "To do" | `rq2_prognosis.py --rescore` (and every new run) | seconds |
| RQ3: one assay per marker, SAA in CSF only, QC flag | experiment log run 10 "Problem" | `rq3_biomarkers.py`, `ppmi_config.BIOMARKERS` | 1-2 min |
| RQ4: compare the split with Fereshtehnejad 2017 | experiment log run 9 "To check" | `rq4_rule_based.py --ties`, `rule_based.classify(ties=...)` | 1 min |
| GMM baseline on baseline features | proposal "Baselines (a)"; midterm timeline week 7 | `src/pipelines/baseline_gmm.py` | 1-3 min |
| ON/OFF Part III sensitivity | midterm limitations "Pending" | `rq1_reproduce.py --keep-on-part3` | ~1.5 h (light LTJMM) |
| LEDD reporting, cohort description by subtype and sex | proposal "Data"; handoff "After RQ1" | `src/pipelines/describe_subtypes.py` | 1 min |
| Generative quality (real vs synthetic) | proposal evaluation table | `src/pipelines/generative_quality.py`, `src/eval/generative.py` | 1-5 min |
| SexVaDER (stretch) and sex-balanced sampling | proposal "SexVaDER" | `src/pipelines/sexvader.py`, `vader.fit(balance_sex=True)` | 30-45 min (mostly the 20 × 20 nested CV) |
| Which effects can RQ2 / RQ3 detect at our sizes? | proposal "simulation on synthetic data" | `src/pipelines/sim_power_extra.py` (run, see below) | 5 min, synthetic |

Still to do by hand: the light RQ2 rerun (`--long` in the script, about 3.5 h) and the write-up.

## How to run

```bash
cd ~/Desktop/genai/Pd-Vader-Subtypes && source .venv/bin/activate
python -m pytest                                   # about 6-7 minutes
bash scripts/run_remaining_analyses.sh             # quick steps, about 1.5-2 h (SexVaDER is half of it)
bash scripts/run_remaining_analyses.sh --long      # plus the ON/OFF RQ1 rerun and the light RQ2 rerun (~5 h)
```
The script expects the RQ1 full run in `"$PPMI_RESULTS_DIR"/rq1` and the RQ2 runs in `"$PPMI_RESULTS_DIR"/rq2_light`
(run 11, the main one) and `"$PPMI_RESULTS_DIR"/rq2` (run 8); it re-scores both.
Runs before 11 Nov wrote to `~/PPMI/results`: move those folders first if they are still there.

## The new analyses

### 1. Stability over patient bootstrap resamples (`stability_bootstrap`)
RQ1's stability (99.0 % women, 97.8 % men) was over VaDER seeds on the same 402 patients. Here patients are
resampled with replacement within sex, VaDER is refitted on each of 200 resamples (RQ1's K and hyperparameters,
read from the run's `summary.json`), and every patient is labelled; clusters are ordered by mean progression rate
("fast" = faster), as the proposal defines the matching. Per patient: the share of runs that agree with the RQ1
consensus, over all runs and over the ~37 % of runs whose resample left the patient out ("out of bag": a model that
never saw them). Women minus men with the usual 2,000-resample interval and ±0.10 verdict. It also shows how much
the fast fraction and the "more men in fast" difference move when the patients change (`fast_fraction` block).
Run it on `rq1_light_search` too: the K = 3 solution is the one whose stability is in doubt.

Output `stability_bootstrap_<run>/`: `summary.json`, `runs.csv` (aggregate), `patient_stability.csv` (patient level).

### 2. RQ2: paired tests and calibration (`rq2_prognosis --rescore`)
Run 8 found subtype-mediated prediction below direct prediction (0.551 vs 0.625 at baseline; 0.679 vs 0.759 with
year 1) but had no paired test. `--rescore` reads `oof_predictions.csv` and adds, without refitting anything:
- `paired_tests`: AUC differences on the same held-out patients, with the DeLong test and a sex-stratified
  bootstrap interval, overall and within each sex: subtype minus direct (baseline; baseline + year 1) and
  baseline + year 1 minus baseline (both approaches).
- `calibration`: Brier score, calibration intercept and slope, and quintile tables of the direct probabilities,
  overall and by sex. The classifiers use balanced class weights, so the intercept will be negative by design;
  read the slope.
- `risk_by_predicted_subtype`: rapid rate among patients predicted fast vs slow. P(fast) predicts the subtype, not
  rapid decline, so calibrating it against rapid decline would mean nothing.
New RQ2 runs compute all of this directly. They also train the direct model on labels whose top-quartile cut-off
comes from the training patients only (run 8 used the cohort-wide cut-off for training labels too; the scoring
label is unchanged), so a held-out outcome never enters training. The power simulation below says what the paired test can resolve.

### 3. RQ3: one assay per marker (`rq3_biomarkers`, `ppmi_config.BIOMARKERS`)
Run 10 found that the old patterns would average ABeta40 with ABeta42, the two p-tau panels, and plasma with serum
NfL. Now:
- assay names must match in full (`ABeta42`, `ABeta 1-42`, `pTau`, `pTau181`, `tTau`, `NFL`/`NfL`, `GFAP`,
  `pTau217`), so ABeta40 and eMTBR-TAU243 are never picked up;
- serum and plasma NfL are separate markers; plasma GFAP and p-tau217 are added as an **exploratory** family with its
  own FDR correction (the proposal's markers stay the primary family);
- if several assay groups (sample type × assay name × PROJECTID × UNITS) match a marker, the one with the most
  cohort patients at baseline is used and the others are listed in `summary.json` (`other_matching_assays`).
  Pin another with `"project": <PROJECTID>` or `"testname": "<name>"` in `BIOMARKERS`. The choice depends only on
  how many patients have a value, never on subtypes or outcomes;
- SAA: CSF samples only, one SAAMethod / PROJECTID group chosen the same way;
- lab QC: `BIO_QC_EXCLUDE` lists flag values to drop. It is **empty** because the flag's values are unknown; read
  them in `--list-tests` and fill it in.
Read `--list-tests` before trusting RQ3: it shows which entry each assay feeds ("used by").

### 4. RQ4: ties at the cut-offs (`rq4_rule_based`)
Fereshtehnejad et al. 2017 (Brain 140:1959) report 223 mild motor-predominant / 146 intermediate / 52 diffuse
malignant of 421 PPMI patients (53 / 35 / 12 %); run 9 gave 32 / 50 / 18 %. MoCA, RBDSQ and the UPDRS are integer
scores, so many patients sit exactly at a percentile cut-off, and our rule ("strictly below" for mild) sends all of
them to intermediate. The summary now has `tie_sensitivity`: patients exactly at each cut-off, and the split and the
sex gap when a score at the cut-off counts as not severe (`--ties mild`), next to the paper's split. Diffuse
malignant needs scores above a cut-off, so ties move classified patients only between mild and intermediate. A
patient with a missing score can, however, switch between intermediate and unclassified (e.g. motor exactly at the
cut-off and MoCA missing), so the classified denominator and the diffuse-malignant sex gap can move slightly.
The paper's composite motor and cognition scores may also differ from ours (abstract only;
the full text is not open access).

### 5. GMM baseline (`baseline_gmm`)
The proposal's baseline (a), not started before: a full-covariance Gaussian mixture on the six baseline predictors,
K = 2 (BIC for K = 2-5 reported), clusters ordered by a severity score. Reported: the sex split of the severe cluster
(as RQ4 does), agreement with VaDER, bootstrap stability by sex, and leakage-free prognosis on the same five folds as
RQ2 (P(severe cluster) for held-out patients, with a direct model on the same folds and, given `--rq2-oof`, paired
DeLong tests against RQ2's VaDER-subtype probabilities). Plus a GMM on the VaDER input itself (shallow vs deep on
the same data, next section).

### 6. A property of the VaDER input worth knowing
The LTJMM is linear in time, so Hähnel's VaDER input (predictions at latent times −10, 0, +10 years minus the
−10-year value, divided by an SD) is all zeros at −10 years and exactly twice the 0-year values at +10 years. The
"trajectory" VaDER clusters is therefore the 7 per-outcome LTJMM slopes, scaled: 7 numbers per patient, not 21.
`baseline_gmm` reports how well a plain GMM on those 7 numbers reproduces the VaDER split
(`gmm_on_ltjmm_scores.ari_vs_vader`); if it is close to 1, the deep model adds little to the subtypes themselves.
It also shapes the generative check: synthetic patients with observation noise are not linear in time, so a
classifier can tell them from real ones almost by construction (next section).

### 7. Generative quality (`generative_quality`)
The proposal's "real vs synthetic" check. VaDER is trained 5 times; for each subtype, and for women and men
separately, synthetic patients (with and without observation noise) are compared with real ones: standardised mean
difference and KS statistic per column, the difference in correlation structure, and a real-vs-synthetic classifier
AUC next to a real-vs-real noise floor (random halves of the real group, so at half the group size: a rough
reference). By sex, women are also compared against men subsampled to the women's group
size, because small groups look worse by chance. Expect the classifier AUC near 1 with noise (section 6); the
per-column and correlation numbers and the women-vs-men contrast are the informative parts. Nothing synthetic is
saved: samples from a model trained on PPMI count as patient-level data.

### 8. SexVaDER (`sexvader`)
Four variants on the same input, K and seeds: plain (reproduces the RQ1 consensus), plain with sex-balanced
sampling (each epoch draws women and men equally often), sex-conditioned (sex fed to encoder and decoder), and both.
Per variant: fast share by sex, seed stability by sex with the verdict, ARI against RQ1, and the baseline /
follow-up AUC of each variant's own fast subtype by sex. The question is only whether these make subtypes more
reliable for women; LTJMM already adjusts for sex, so no invariance claim.

### 9. Cohort description, treatment and LEDD (`describe_subtypes`)
Table 1 by subtype × sex (age, disease duration, H&Y, the 7 baseline outcomes, visits, follow-up, education if the
Socio-Economics table is present), with women-minus-men standardised mean differences; time to starting dopaminergic
treatment (Kaplan-Meier from the visits' treatment flag, log-rank tests); LEDD at 1, 2 and 3 years if the LEDD log is
present. Cells under 5 patients are hidden. **VERIFY** first with `--list-columns`: the LEDD table and column names
(`LEDTRT`, `LEDD`, `STARTDT`, `STOPDT`), the "LD x 0.33" COMT format, and `EDUCYRS` come from memory.

### 10. ON/OFF sensitivity (`rq1_reproduce --keep-on-part3`)
Visits that only have an ON-medication Part III exam keep that exam's Part III and PIGD scores (otherwise missing,
15-30 % of annual visits from year 1). The LTJMM input changes, so this refits the LTJMM; with `--ltjmm light` it
takes about 1.5 h and writes `rq1_light_onpart3/`. Compare its K, fast fraction, AUCs and by-sex verdicts with
`rq1_light/`.

## Power simulations (synthetic data; already run)

Full tables and reading: [`sim_power_extra.md`](sim_power_extra.md). In short:
- **RQ2 by sex:** with 105 women (24 rapid) the AUC-gap interval is about ±0.15, so the by-sex verdicts were bound to
  be "inconclusive"; "equal" is impossible and "different" needs a gap of about −0.25 for even odds.
- **RQ2 subtype vs direct:** the paired DeLong test has roughly 45-80 % power for run 8's differences (−0.07 to
  −0.08), depending on how correlated the two scores are. A significant re-score would be a finding; a
  non-significant one would not show equality.
- **RQ3:** with all 402 patients measured, an overall subtype difference of about 0.3 SD is detectable but a
  subtype × sex interaction must be about 0.6-0.8 SD. For SAA (about 88 % positive) only a large drop in
  positivity among fast women is detectable; increases cannot be, because the cell saturates.

## Checks done on this branch
- **Tests:** new tests for every addition (made-up data only); the full suite passes (149 tests, 12 Nov, after the
  review fixes).
- **Code review:** an independent review of the branch found three crashes (RQ3 with a pinned project and blank
  PROJECTID cells, the GMM baseline with an all-missing predictor, a log line in `describe_subtypes` when a
  log-rank test is not estimable), small cells recoverable by subtraction in Table 1, and the cohort-wide rapid
  cut-off used for the direct model's training labels; all are fixed with regression tests. It confirmed the
  DeLong variance, Kaplan-Meier and log-rank (against scipy), the LEDD COMT arithmetic, the fast-is-last ordering
  everywhere, and the runbook's flags.
- **Dry run:** `scripts/run_remaining_analyses.sh` ran end to end on a made-up PPMI download (80 patients, every
  optional table: RBD, biospecimen, SAA, LEDD, Socio-Economics; quick RQ1 and RQ2 runs as inputs). Every step
  finished and wrote a valid `summary.json`; the steps changed by the review were rerun afterwards, and
  `--keep-on-part3` was checked with a quick RQ1 run. On 80 made-up patients the SexVaDER step took 25 min, almost
  all of it subtype prediction; sklearn prints many warnings there when a subtype is tiny (harmless; not expected
  at K = 2 on PPMI).
- **Unchanged defaults:** RQ1 without `--keep-on-part3`, RQ4 with the default tie rule, and `vader.fit` without
  `balance_sex` (tested bit-identical) behave as before. `--rescore` leaves run 8's stored probabilities untouched;
  a new RQ2 run trains the direct model on training-only cut-offs, so its numbers can differ slightly from run 8.
  RQ3 will give different numbers from any earlier attempt, on purpose (one assay per marker).

# Pipelines
- `rq1_reproduce.py`: RQ1, reproduce Hahnel et al. 2024 on PPMI (lightweight version).
  ```
  python -m src.pipelines.rq1_reproduce [--quick] [--k K] [--search N] [--rf] [--ltjmm {hahnel,light}]
                                        [--refit-ltjmm] [--seed S] [--data-dir DIR] [--out DIR]
  ```
  Default output: `$PPMI_RESULTS_DIR/rq1` (`rq1_light` with `--ltjmm light`, `rq1_quick` with `--quick`).
  `--k` must be at least 2. `summary.json` ends with a "comparison" block against Hahnel et al. (including `n_outcomes_fast_faster`) and has `subtype_trajectories`; prediction entries have `auc_pooled`.
  Outputs also include `subtype_trajectories.csv` and `stan_csv/` (Stan's raw draws, patient level: never share).
  See the top-level README and `docs/handoff.md`.
- `rq2_prognosis.py`: RQ2, leakage-free prognosis test (subtypes fitted on training folds only, scored on held-out patients' real later UPDRS II+III decline).
  ```
  python -m src.pipelines.rq2_prognosis [--folds 5] [--ltjmm {light,fast,hahnel}] [--parallel N] [--quick]
                                        [--refit-ltjmm] [--rq1-subtypes PATH] [--seed S] [--data-dir DIR] [--out DIR]
  ```
  Default output: `$PPMI_RESULTS_DIR/rq2` (`rq2_quick` with `--quick`). Light fit is about 67 min per fold (`--ltjmm fast`: about 25 min); `--parallel 2` runs two fold fits at once (about 3.5 h in all). `oof_predictions.csv` is patient level: never commit.
- `rq4_rule_based.py`: RQ4, rule-based subtypes (Fereshtehnejad et al. 2017: mild motor-predominant, intermediate,
  diffuse malignant) from baseline MDS-UPDRS II+III, MoCA, RBDSQ and SCOPA-AUT, compared with the RQ1 VaDER subtypes by sex.
  ```
  python -m src.pipelines.rq4_rule_based [--vader PATH] [--n-boot 2000] [--seed S] [--data-dir DIR] [--out DIR]
  ```
  Needs the REM Sleep Behavior Disorder Questionnaire CSV in `$PPMI_DATA_DIR` as well; `--vader` defaults to
  `$PPMI_RESULTS_DIR/rq1/subtypes.csv` (skips the comparison if it is missing). Runs in about a minute, no CmdStan.
  Output: `$PPMI_RESULTS_DIR/rq4/summary.json` (counts and metrics, cells below 5 shown as "<5") and `rule_subtypes.csv`
  (patient level: never commit). VERIFY the RBDSQ column names and the rule against the data dictionary and the paper.
- `sim_detectable_gap.py`: detectable-gap simulation for RQ2 (synthetic data only, no PPMI): which women-minus-men AUC gaps
  the bootstrap and ±0.10 rule can call "different" or "equal" with 135 women and 267 men, and how the interval narrows
  with more women. `python -m src.pipelines.sim_detectable_gap [--quick]`, about 3 minutes. Results: `docs/sim_detectable_gap.md`.
- `rq3_biomarkers.py`: RQ3, baseline biomarkers (CSF Aβ42, p-tau, total tau, NfL; serum NfL; α-synuclein SAA) by
  subtype × sex: one model per marker with a subtype × sex interaction, adjusted for age and disease duration, FDR across
  markers. Labels: `--labels vader` (RQ1 `subtypes.csv`, fast vs slow), `rule` (RQ4 `rule_subtypes.csv`, diffuse
  malignant vs the rest), or `auto` (VaDER if available).
  ```
  python -m src.pipelines.rq3_biomarkers --list-tests          # check sample types / assay names first (counts only)
  python -m src.pipelines.rq3_biomarkers [--labels {auto,vader,rule}] [--subtypes PATH] [--data-dir DIR] [--out DIR]
  ```
  Needs "Current Biospecimen Analysis Results" and "SAA Biospecimen Analysis Results" in `$PPMI_DATA_DIR`. About a
  minute, no CmdStan. Output: `$PPMI_RESULTS_DIR/rq3_<labels>/summary.json` and `results.csv` (aggregate; cells under 5
  hidden) and `biomarker_values.csv` (patient level: never commit). VERIFY the BIO_* and SAA_* names in `ppmi_config.py`.

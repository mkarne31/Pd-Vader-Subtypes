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

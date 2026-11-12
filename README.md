# PD VaDER Subtypes

Sex-aware deep generative subtyping of Parkinson's disease progression using PPMI.
CMU Generative AI for Biomedicine, Fall 2026.

**New to the project? Start with [`docs/handoff.md`](docs/handoff.md).**
**Where each research question stands (12 Nov): [`docs/status_by_rq.md`](docs/status_by_rq.md).**

## Question
Are VaDER progression subtypes of Parkinson's disease equally reliable for men and women, does a sex-conditioned VaDER help, and do subtypes differ in molecular biomarkers?
The plan is in [`docs/proposal/`](docs/proposal/) (LaTeX copy of our Overleaf proposal).

## Repository layout
```
docs/proposal/     project proposal (LaTeX)
src/data/          PPMI loading, Hahnel et al. cohort rules, file/column config (ppmi_config.py)
src/ltjmm/         LTJMM disease-timescale alignment (Stan model from the ltjmm R package, run via CmdStanPy)
src/model/         VaDER in PyTorch (vader.py), published PPMI hyperparameters and optional random search (tuning.py)
src/eval/          label matching, consensus, prediction strength, stability, bootstrap + margin, baseline prediction, cross-fitting
src/pipelines/     end-to-end scripts: rq1_reproduce, rq2_prognosis, rq3_biomarkers, rq4_rule_based, and the
                   follow-up analyses (stability_bootstrap, baseline_gmm, describe_subtypes, generative_quality,
                   sexvader, sim_detectable_gap, sim_power_extra)
scripts/           setup_cmdstan.sh; run_remaining_analyses.sh (runs the follow-up analyses in order)
tests/             pytest suite (no real data)
```
**Follow-up analyses (12 Nov):** bootstrap stability, RQ2 paired tests and calibration, RQ3 one-assay-per-marker,
RQ4 tie sensitivity, GMM baseline, ON/OFF sensitivity, Table 1 / treatment / LEDD, generative quality, SexVaDER and
more power simulations. What each does and how to run them: [`docs/overnight_analyses.md`](docs/overnight_analyses.md).
PPMI data and all results live **outside** the repo (see the data rule below).

## Setup
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
bash scripts/setup_cmdstan.sh      # one time, ~10 min: CmdStan for the LTJMM step
python -m pytest                   # all tests should pass (about 2-3 minutes; the LTJMM fit test runs once CmdStan is installed)
```

## Running RQ1 (reproduce Hahnel et al. 2024) once the PPMI data is in
Run these in your own terminal, never through Claude Code or another AI tool (see the data rule).
1. Make two folders outside the repo and tell the code where they are (once per machine, e.g. in `~/.zshrc`):
   ```bash
   export PPMI_DATA_DIR=~/PPMI/data          # the PPMI study-data CSVs go here
   export PPMI_RESULTS_DIR=~/PPMI/results    # every output goes here
   ```
   These are also the defaults when the variables are not set. The scripts refuse folders inside the repo.
2. Check that every file and column is found, and look at the cohort counts (Hahnel et al. had 409 patients):
   ```bash
   python -m src.data.check_data
   ```
   If something is missing, fix the names in `src/data/ppmi_config.py` (PPMI renames files between downloads).
3. Crash check, then the real run:
   ```bash
   python -m src.pipelines.rq1_reproduce --quick                  # ~15 min, results not meaningful -> rq1_quick
   python -m src.pipelines.rq1_reproduce                          # full Hahnel MCMC, 8-14 h -> rq1
   python -m src.pipelines.rq1_reproduce --ltjmm light            # shorter MCMC, ~2-3 h -> rq1_light
   python -m src.pipelines.rq2_prognosis --parallel 2             # RQ2 leakage-free prognosis test, 5 folds, ~3.5 h -> rq2
   ```
   Full command line:
   ```
   python -m src.pipelines.rq1_reproduce [--quick] [--k K] [--search N] [--rf] [--ltjmm {hahnel,light}]
                                         [--refit-ltjmm] [--seed S] [--data-dir DIR] [--out DIR]
   ```
   - `--ltjmm hahnel` (default): 4 chains x 25,000 iterations, 8-14 h on a 10-core MacBook (timed on PPMI: 600
     iterations per chain took about 19 min).
   - `--ltjmm light`: 4 chains x 5,000 iterations, about 2-3 h. The R-hat < 1.05 check in the output says whether
     it was enough.
   - `--search N`: small random hyperparameter search (N settings per K over Hahnel's grid, about 2 s per fit)
     instead of the published settings. `--rf`: also fit a random forest. `--k K`: fix K instead of choosing it (K must be at least 2).
   - `--refit-ltjmm`: ignore the cached LTJMM fit. The cache (`ltjmm.npz`) is reused only if the data fingerprint
     (a hash of the Stan input arrays, the outcomes and the Stan file text) matches and the pipeline finds the same MCMC
     settings (chains, warm-up, sampling, thinning) and seed.
4. Outputs in the results folder: `summary.json` (counts and metrics only), `subtypes.csv` (patient level: never
   commit or share), `cohort_audit.csv`, `prediction_strength.csv`, `vader_trials.csv` (with `--search`),
   `subtype_trajectories.csv` (mean progression score at +10 years per subtype and outcome), `trajectories.png`,
   `ltjmm.npz` (patient level), `stan_csv/` (Stan's raw draws, patient level: never share), `run.log`.
5. Read the `"comparison"` block at the end of `summary.json` (it includes `n_outcomes_fast_faster`, Hahnel: 7). Targets from Hahnel et al.:

   | | Hahnel et al. |
   |---|---|
   | Patients | 409 |
   | K | 2 |
   | Fast / slow | 74 / 335 (18% fast) |
   | Men | 73.0% in fast, 65.4% in slow |
   | Baseline AUC | 0.68 (best of their three models) |
   | Baseline + 1 follow-up visit AUC | 0.79 |

   The criteria for calling it "reproduced" are in [`docs/handoff.md`](docs/handoff.md); decide them before the run.

### What "lightweight" means
Same steps as Hahnel et al. 2024, but cheaper:
- Their published final PPMI hyperparameters (Supplementary Table 9: K = 2, learning rate 1e-4, batch 16, hidden layers
  [64, 1]) instead of their 360-setting x 20-repeat search (about 30 CPU-hours).
- Logistic regression (plus optional random forest with their published settings) instead of logistic + random forest + XGBoost.
- Our PyTorch VaDER (standard LSTM, z fed at every decoder step) instead of their TensorFlow peephole LSTM.
- 200 permutations and 10 repeats of 2-fold CV for prediction strength, instead of 1000 and 20.
- Consensus by complete-linkage clustering of co-assignment, as in the VaDER package.

The other deviations and the reasons are in [`docs/progress_report.md`](docs/progress_report.md) (5 November section).
Choices the paper leaves open are in its section 5.

## ⚠️ Data rule
PPMI data must never be committed, pushed, or uploaded anywhere (PPMI Data Use Agreement).
- The data and all results are kept **outside the repo**, in `$PPMI_DATA_DIR` and `$PPMI_RESULTS_DIR`
  (default `~/PPMI/data` and `~/PPMI/results`), on our own devices. `git status` is run before every commit.
- The Data Use Agreement (Appendix A) also forbids applying AI tools to individual-level PPMI data, even tools that
  promise privacy. AI coding tools (Claude Code, Copilot, ChatGPT) are used only on code and synthetic data: never open
  PPMI files or patient-level outputs (`subtypes.csv`, `ltjmm.npz`, model weights) with them, and run the data
  commands in a plain terminal.
- Models trained on PPMI, and trajectories sampled from them, count as patient-level data: do not share them.

## Team
One student (Vikram Mani), working with Claude Code on code and synthetic data. Meilin Scott and Maitreyee Karne
contributed earlier (the evaluation fixes merged from Maitreyee's branch) and are no longer on the project.

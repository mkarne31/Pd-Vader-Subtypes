# PD VaDER Subtypes

Sex-aware deep generative subtyping of Parkinson's disease progression using PPMI.
CMU Generative AI for Biomedicine, Fall 2026.

**New to the project? Start with [`docs/handoff.md`](docs/handoff.md).**

## Question
Are VaDER progression subtypes of Parkinson's disease equally reliable for men and women, does a sex-conditioned VaDER help, and do subtypes differ in molecular biomarkers?
The plan is in [`docs/proposal/`](docs/proposal/) (LaTeX copy of our Overleaf proposal).

## Repository layout
```
docs/proposal/     project proposal (LaTeX)
src/data/          PPMI loading, Hahnel et al. cohort rules, file/column config (ppmi_config.py)
src/ltjmm/         LTJMM disease-timescale alignment (Stan model from the ltjmm R package, run via CmdStanPy)
src/model/         VaDER in PyTorch (vader.py), hyperparameter search (tuning.py)
src/eval/          label matching, consensus, prediction strength, stability, bootstrap + margin, baseline prediction, cross-fitting
src/pipelines/     end-to-end scripts (rq1_reproduce.py)
tests/             pytest suite (no real data)
```
PPMI data and all results live **outside** the repo (see the data rule below).

## Setup
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
bash scripts/setup_cmdstan.sh      # one time, ~10 min: CmdStan for the LTJMM step
python -m pytest                   # all tests should pass (the LTJMM fit test runs once CmdStan is installed)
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
3. Smoke test (minutes, results not meaningful), then the real run:
   ```bash
   python -m src.pipelines.rq1_reproduce --quick    # writes $PPMI_RESULTS_DIR/rq1_quick
   python -m src.pipelines.rq1_reproduce            # writes $PPMI_RESULTS_DIR/rq1
   ```
   The real LTJMM fit uses Hahnel's MCMC settings (4 chains x 25,000 iterations) and can take hours; it is cached in
   `$PPMI_RESULTS_DIR/rq1/ltjmm.npz`, so later runs reuse it (`--refit-ltjmm` to redo). Time it once early.
4. Read `$PPMI_RESULTS_DIR/rq1/summary.json` (counts and metrics only) and compare with Hahnel et al.: K = 2,
   18% fast-progressing, baseline AUC about 0.68. `subtypes.csv` is patient level: never commit or share it.

Choices the paper leaves open (e.g. how "t = 0" is defined for progression scores, `--reference diagnosis|baseline`,
and how hyperparameters are scored) are listed in [`docs/progress_report.md`](docs/progress_report.md), section 5,
together with the known open issues.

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
| Member | Role |
|---|---|
| Vikram Mani | Data lead |
| Meilin Scott| Modeling lead |
| Maitreyee Karne | Evaluation lead |

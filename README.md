# PD VaDER Subtypes

Sex-aware deep generative subtyping of Parkinson's disease progression using PPMI.
CMU Generative AI for Biomedicine, Fall 2026.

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
data/              PPMI files, LOCAL ONLY (blocked by .gitignore)
results/           outputs, LOCAL ONLY (blocked by .gitignore)
```

## Setup
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
bash scripts/setup_cmdstan.sh      # one time, ~10 min: CmdStan for the LTJMM step
python -m pytest                   # all tests should pass (the LTJMM fit test runs once CmdStan is installed)
```

## Running RQ1 (reproduce Hahnel et al. 2024) once the PPMI data is in
1. Put the PPMI study-data CSVs anywhere under `data/`.
2. Check that every file and column is found, and look at the cohort counts (Hahnel et al. had 409 patients):
   ```bash
   python -m src.data.check_data --data-dir data
   ```
   If something is missing, fix the names in `src/data/ppmi_config.py` (PPMI renames files between downloads).
3. Smoke test (minutes, results not meaningful), then the real run:
   ```bash
   python -m src.pipelines.rq1_reproduce --data-dir data --out results/rq1_quick --quick
   python -m src.pipelines.rq1_reproduce --data-dir data --out results/rq1
   ```
   The real LTJMM fit uses Hahnel's MCMC settings (4 chains x 25,000 iterations) and can take hours; it is cached in
   `results/rq1/ltjmm.npz`, so later runs reuse it (`--refit-ltjmm` to redo). Time it once early.
4. Read `results/rq1/summary.json` (counts and metrics only) and compare with Hahnel et al.: K = 2, 18% fast-progressing,
   baseline AUC about 0.68. `subtypes.csv` is patient level: never commit or share it.

Choices the paper leaves open (e.g. how "t = 0" is defined for progression scores, `--reference diagnosis|baseline`,
and how hyperparameters are scored) are listed in [`docs/progress_report.md`](docs/progress_report.md), section 5,
together with the known open issues.

## ⚠️ Data rule
PPMI data must never be committed, pushed, or uploaded anywhere (PPMI Data Use Agreement).
The data is kept in `data/` on our own devices, and `git status` is run before every commit.
Everything under `results/` is ignored too, because subtype tables are patient level.

## Team
| Member | Role |
|---|---|
| Vikram Mani | Data lead |
| Meilin Scott| Modeling lead |
| Maitreyee Karne | Evaluation lead |

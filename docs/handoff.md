# Handoff: where the project stands

*3 November 2026. Start here. The details are in [`progress_report.md`](progress_report.md).*

## In short
- **Built:** the RQ1 pipeline (reproduce Hähnel et al. 2024). It's tested on made-up data and merged into `main`. It has **not** run on
  real PPMI data yet.
- **Before the real run:** the PPMI download, fixing the known bugs, and matching a few details to Hähnel's published code
  (section 6).
- **Read section 1 before you touch PPMI data.** Breaking the Data Use Agreement ends PPMI access for all of us.

## 1. Rules first (PPMI Data Use Agreement, v5.0)
- **Register with PPMI and sign the Data Use Agreement yourself** before you use the data (paragraph 4). Each of us uses our
  own download.
- **No AI tools on PPMI data:** not Claude Code, Copilot, ChatGPT, or Gemini in Colab.
  - Appendix A bans applying AI agents to individual-level PPMI data, even tools that promise privacy.
  - AI is fine for writing code and for synthetic data.
  - Run every command that reads real data in a plain terminal, not inside an AI tool, and not in an editor with AI
    autocomplete turned on.
- **Data and results live outside the repo**, in `$PPMI_DATA_DIR` and `$PPMI_RESULTS_DIR` (default `~/PPMI/data` and
  `~/PPMI/results`). The scripts refuse folders inside the repo (`src/paths.py`).
- **Patient-level outputs count as PPMI data:** never commit them, share them, or show them to an AI tool. These are
  `subtypes.csv`, `ltjmm.npz`, trained model weights, and trajectories sampled from a model trained on PPMI.
- **No Colab or other cloud services for PPMI data.** Bridges-2 is fine with private folder permissions (section 5).
- **Write down the date you download the data.** Any write-up must state the data version.
- **Open question for the instructor:** may summary numbers (counts, %, AUC) be pasted into an AI tool? Until we hear back,
  don't.

## 2. Set up (about 20 minutes)
```bash
git pull                                              # main has everything
python -m venv .venv && source .venv/bin/activate     # we use Python 3.13
pip install -r requirements.txt
bash scripts/setup_cmdstan.sh                         # once, ~10 min (CmdStan for LTJMM)
python -m pytest                                      # 34 tests, ~1 min, all should pass
```
Once you have your own PPMI download, run these in a plain terminal:
```bash
export PPMI_DATA_DIR=~/PPMI/data PPMI_RESULTS_DIR=~/PPMI/results   # put these in ~/.zshrc or ~/.bashrc
python -m src.data.check_data                 # missing files and columns, patients left after each cohort rule
python -m src.pipelines.rq1_reproduce --quick # crash check, ~15-20 min
python -m src.pipelines.rq1_reproduce         # real run, LTJMM takes hours
```

## 3. What exists
```
src/data/       PPMI loading and Hähnel's cohort rules (all file/column names: ppmi_config.py)
src/ltjmm/      LTJMM in Stan (from the ltjmm R package), run through CmdStanPy
src/model/      VaDER in PyTorch (vader.py), hyperparameter search (tuning.py)
src/eval/       choosing K, consensus, stability, bootstrap gap with the ±0.10 margin, AUC, cross-fitting
src/pipelines/  rq1_reproduce.py runs it all
src/paths.py    where data and results live (outside the repo)
tests/          one test file per area, made-up data only
```
The proposal (revised to address the feedback) is in `docs/proposal/`.

## 4. What's verified and what isn't
- **Verified on made-up data:**
  - every module
  - the Stan model, which compiles and recovers known slopes
  - the whole RQ1 pipeline end to end on fake PPMI-format files
- **Not verified:**
  - the PPMI file and column names, which come from memory, not a real download
  - whether our cohort comes out at Hähnel's 409 patients
  - anything on real data
- **LTJMM speed** (made-up data at PPMI size, 10-core Mac): 600 iterations took 11 min, so a full fit at Hähnel's 25,000
  iterations is roughly **7.5 hours**.
  - The `--quick` run's LTJMM fit has not converged (R-hat 1.6). It is a crash check only.

## 5. Compute
- **A laptop is enough** for VaDER (seconds per fit) and for one overnight LTJMM fit.
- **Bridges-2** (course allocation `cis260266p`, ~11,000 GPU SU left, ends 2027-03-15) is for running many LTJMM fits at
  once. RQ2 needs 5 more.
  - Cost: 1 SU per GPU-hour, so about 8 SU per fit.
  - Don't use the 15-418 allocation (`cis260304p`); it belongs to another course.
- **On Bridges-2:**
  - The allocation is shared with the whole class, so keep your PPMI folder private (`chmod 700 ~/PPMI`, then check with
    `ls -ld ~/PPMI`).
  - Install CmdStan there too.
  - Don't use AI tools on the cluster (including Copilot over VS Code Remote-SSH).

## 6. Open work (suggested owners, by proposal role; reassign freely)

**Before the real RQ1 run**

| Task | Suggested owner | Where |
|---|---|---|
| PPMI download, `check_data`, fix names, cohort audit | Vikram | `src/data/ppmi_config.py` |
| Fix data bugs 1–6 and 11 (treated patients counted as untreated, PIGD and SCOPA codes, date math) | Vikram | `progress_report.md` §6 |
| Match the pipeline to Hähnel's published code (list below) | Meilin | `src/pipelines`, `src/model`, `src/ltjmm` |
| Fix pipeline and model bugs 8, 10, 13–15 | Meilin | `progress_report.md` §6 |
| Fix evaluation bugs 7, 9, 12 (prediction strength, consensus, JSON) | Maitreyee | `src/eval/` |
| Agree in writing what counts as "reproduced", **before** seeing results | Team | suggestion: K = 2, 10–30% fast, fast group declines faster on most outcomes, AUC within ~0.05 of 0.68 |
| Bridges-2 job script for the full run | whoever runs it | |

**Hähnel's code vs ours.** Their code is on GitHub at `SCAI-BIO/PD-progression-types`. The VaDER settings below were
checked in `model_training/vader_training.py`; the LTJMM settings come from a first read.

| | Hähnel's code | Ours now |
|---|---|---|
| VaDER input | LTJMM predictions at latent times −1, 0, +1 (time is divided by 10, so −10, 0, +10 years), z-scored by the SD at the earliest time, NaN → 0 | LTJMM predictions at each patient's visit times |
| K searched | 2, 3, 4 | 2–5 |
| Hyperparameter search | 360 samples; hidden layers = 2-layer combinations of 1–64 nodes; 50 epochs; early stopping (ratio 0.03, 8 batches) | 10 samples per K; one hidden size; no early stopping |
| Prediction strength | 2-fold splits × 20 repeats, 1,000 permutations | half-splits × 10, 200 permutations |
| LTJMM | thin = 5, seed 1, time and age at diagnosis divided by 10 | thin = 50, seed 0, years |

Check their LICENSE before reusing anything. A first read says CC BY-NC-ND 4.0, which means: read it, but write our own
version rather than copying modified code into our repo.

**After RQ1** (proposal timeline, weeks 3–7)

| Task | Suggested owner |
|---|---|
| Baselines: GMM on baseline features, rule-based subtypes (RQ4), direct prediction without subtypes | Maitreyee |
| Stability over patient bootstrap resamples (the code does random seeds only so far) | Maitreyee |
| Synthetic-data generator from *published* summary numbers, plus a simulation of which sex gaps are detectable. Start from `write_ppmi()` in `tests/test_ppmi.py`. | Maitreyee |
| RQ2 cross-fitted prognosis script (building blocks in `src/eval/crossfit.py`) | Meilin + Maitreyee |
| RQ3 biomarkers (SAA, NfL, CSF Aβ42 and p-tau): extract the tables, fit subtype × sex models | Vikram |
| Medication (LEDD) reporting | Vikram |
| SexVaDER, a stretch goal (`vader.fit(..., cond=True)` already exists) | Meilin |

## 7. Decisions already made
- **Leakage:**
  - The full-cohort fit is used for the reproduction and the biomarkers.
  - The prognosis test uses 5-fold cross-fitting.
  - Held-out patients never pass through LTJMM or VaDER; a baseline-only classifier scores them.
- **LTJMM:** kept, and done as faithfully to Hähnel as possible.
- **Sex:** no claim that the latent space is sex-invariant. SexVaDER is a stretch goal; the question is only whether
  stratifying on sex gives better results.
- **Reliability:**
  - **Stability** is how often a patient lands in the same subtype.
  - **Prediction** is how well the first visits predict the subtype and later decline.
  - Women minus men gaps are judged against ±0.10, with 2,000 patient bootstrap resamples. The verdict is equal,
    different, or inconclusive.
- **Data:** data stays outside the repo, and no AI tools touch PPMI data.

## 8. How we work in git
- **One branch per task**, with a pull request into `main`. Keep PRs small.
- **Run `git status` before every commit.** The `.gitignore` also blocks `.csv`, `.npz`, `.pt` and `results/` as a backstop.
- **Run `python -m pytest` before pushing.**

## 9. Where to look
- [`README.md`](../README.md): setup and how to run RQ1
- [`progress_report.md`](progress_report.md): proposal changes, our choices (§5), the 15 review findings (§6)
- [`proposal/`](proposal/): the plan

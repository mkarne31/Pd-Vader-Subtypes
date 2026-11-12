# Handoff: where the project stands

*5 November 2026. Start here. The details are in [`progress_report.md`](progress_report.md).*

*Update 12 Nov: this file describes the state before the real-data runs. For where RQ1-4 stand now, read
[`status_by_rq.md`](status_by_rq.md).*

The project is now one student (Vikram) working with Claude Code. 

## In short
- **Built:** the RQ1 pipeline (reproduce Hähnel et al. 2024), in a "lightweight" form (see section 6). It is tested on
  made-up data and lives on branch `lightweight-hahnel`. It has **not** run on real PPMI data yet.
- **Review findings 1-15** are fixed on that branch. The PPMI file names and coding rules are still unchecked against
  the data dictionary (section 8, step 3).
- **Read section 1 before you touch PPMI data.** Breaking the Data Use Agreement ends PPMI access.

## 1. Rules first (PPMI Data Use Agreement, v5.0)
- **Register with PPMI and sign the Data Use Agreement yourself** before you use the data (paragraph 4).
- **No AI tools on PPMI data:** not Claude Code, Copilot, ChatGPT, or Gemini in Colab.
  - Appendix A bans applying AI agents to individual-level PPMI data, even tools that promise privacy.
  - AI is fine for writing code and for synthetic data.
  - Run every command that reads real data in a plain terminal, not inside an AI tool, and not in an editor with AI
    autocomplete turned on.
- **Data and results live outside the repo**, in `$PPMI_DATA_DIR` and `$PPMI_RESULTS_DIR` (default `~/PPMI/data` and
  `~/PPMI/results`). The scripts refuse folders inside the repo (`src/paths.py`).
- **Patient-level outputs count as PPMI data:** never commit them, share them, or show them to an AI tool. These are
  `subtypes.csv`, `ltjmm.npz`, `stan_csv/` (Stan's raw draws), trained model weights, and trajectories sampled from a model trained on PPMI.
- **No Colab or other cloud services for PPMI data.** Bridges-2 is fine with private folder permissions (section 5).
- **Write down the date you download the data.** Any write-up must state the data version.
- **Open question for the instructor:** may summary numbers (counts, %, AUC) be pasted into an AI tool? Until we hear back,
  don't.

## 2. Set up (about 20 minutes)
```bash
git checkout lightweight-hahnel                       # or merge it into main first
python -m venv .venv && source .venv/bin/activate     # we use Python 3.13
pip install -r requirements.txt
bash scripts/setup_cmdstan.sh                         # once, ~10 min (CmdStan for LTJMM)
python -m pytest                                      # all tests should pass (about 2-3 minutes; the LTJMM fit test needs CmdStan)
```
Once you have your own PPMI download, run these in a plain terminal:
```bash
export PPMI_DATA_DIR=~/PPMI/data PPMI_RESULTS_DIR=~/PPMI/results   # put these in ~/.zshrc or ~/.bashrc
python -m src.data.check_data                 # missing files and columns, patients left after each cohort rule
python -m src.pipelines.rq1_reproduce --quick # crash check, ~15 min
python -m src.pipelines.rq1_reproduce         # real run, 8-14 h on the MacBook (add --ltjmm light for ~2-3 h)
```

## 3. What exists
```
src/data/       PPMI loading and Hähnel's cohort rules (all file/column names: ppmi_config.py)
src/ltjmm/      LTJMM in Stan (from the ltjmm R package), run through CmdStanPy
src/model/      VaDER in PyTorch (vader.py), published PPMI hyperparameters and optional random search (tuning.py)
src/eval/       choosing K, consensus, stability, bootstrap gap with the ±0.10 margin, AUC (logistic, optional random forest), cross-fitting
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
- **Verified on the real PPMI download (03 Nov 2026 cut, 6 Nov):** all file and column names; the cohort comes out at
  402 patients (Hähnel: 409); `--quick` runs end to end. Details in `progress_report.md` section 10.
- **Not verified:** the coding rules (SCOPA-AUT 9, code 101, valid ranges, `PAG_NAME`) against the data dictionary;
  the coding rules only. RQ1 itself is done: full fit, light fit, a hyperparameter search and a random-forest variant,
  all in `rq1_results.md`.
- **LTJMM speed on PPMI** (10-core MacBook): 2 chains x 600 iterations = 19.6 min, so **8-14 hours** for Hähnel's
  4 chains x 25,000 iterations and **2-3 hours** for `--ltjmm light` (4 x 5,000). Stan uses one core per chain and no
  GPU, so a cluster does not shorten a single fit.
  - The `--quick` run's VaDER numbers are meaningless (10 epochs). It is a crash check only.

## 5. Compute
- **A laptop is enough** for VaDER (seconds per fit) and for one overnight LTJMM fit.
- **Bridges-2** (course allocation `cis260266p`, ~11,000 GPU SU left, ends 2027-03-15) is only worth it for running many
  LTJMM fits at once (RQ2 needs 5 more). RQ1 does not need it.
  - Cost: 1 SU per GPU-hour, so about 8 SU per fit.
  - Don't use the 15-418 allocation (`cis260304p`); it belongs to another course.
- **On Bridges-2:**
  - The allocation is shared with the whole class, so keep your PPMI folder private (`chmod 700 ~/PPMI`, then check with
    `ls -ld ~/PPMI`).
  - Install CmdStan there too.
  - Don't use AI tools on the cluster (including Copilot over VS Code Remote-SSH).

## 6. What changed on branch `lightweight-hahnel`
Same steps as Hähnel et al. 2024, but cheaper. Details and reasons: `progress_report.md`, section "Lightweight Hähnel pipeline".

**Differences from the paper (on purpose)**
- Their published final PPMI hyperparameters (Supplementary Table 9: K = 2, learning rate 1e-4, batch 16, hidden layers
  [64, 1], so our `hidden=64`, `latent_dim=1`) instead of the 360-setting x 20-repeat search (about 30 CPU-hours).
  `--search N` runs a small random search instead.
- Logistic regression (plus optional random forest with their published settings, `--rf`) instead of logistic + random
  forest + XGBoost.
- Our PyTorch VaDER (standard LSTM, z fed at every decoder step) instead of their TensorFlow peephole LSTM.
- 200 permutations and 10 repeats of 2-fold CV for prediction strength, instead of 1000 and 20.
- Consensus by complete-linkage clustering of co-assignment, as in the VaDER package.

**Changed to match their code**
- Time since diagnosis and age at diagnosis are divided by 10 and not centred.
- VaDER input: LTJMM predictions at latent times -10, 0, +10 years on the common timescale, minus each patient's value at
  -10 years, divided by the SD across patients at -10 years. Their code subtracts the earliest time point although the
  paper's text says t = 0.
- Early stopping (ratio 0.03 over 8 epochs), 10 pretraining epochs, no KL warm-up, seed 1.
- Our choice (the paper does not say): all scheduled PPMI visits BL-V17 through 2020 feed the LTJMM; the grid is months
  since baseline.

**Bugs.** Review findings 1-15 (`progress_report.md` section 6) are fixed on this branch: 7, 9 and 12 by Maitreyee's merged
branch, 13 by removing the baseline reference option, 14 is moot (VaDER always sees 3 fixed time points), 15 by taking the
outcome order from the LTJMM result.

**Still to verify against the PPMI data dictionary** (these come from memory):
- file and column names
- SCOPA-AUT code 9 recoding (3 on SCAU8-13, missing elsewhere)
- code 101 ("unable to rate") on the PIGD items
- valid ranges of the items
- event IDs V01-V17 and their months
- the page name column PAG_NAME (NUPDRS3A = ON exam), used to break Part III ties

**Their code.** `SCAI-BIO/PD-progression-types`. Check its LICENSE before reusing anything: a first read says
CC BY-NC-ND 4.0, so read it, but write our own version.

## 7. Reproduction criteria (decide before the run)
Write these down, and change them if you disagree, **before** you see any result. This is a proposal.

| Check | Criterion |
|---|---|
| K | K = 2, chosen by prediction strength |
| Fast fraction | between 10% and 30% (Hähnel: 74 of 409 = 18%) |
| Direction | the fast subtype declines faster on at least 5 of the 7 outcomes (`n_outcomes_fast_faster` in the comparison block; Hähnel: 7) |
| Sex | men over-represented in the fast subtype (direction only; Hähnel: 73.0% vs 65.4%) |
| Baseline AUC | within 0.08 of 0.68 (read `auc_mean` in the comparison block) |
| Follow-up AUC | within 0.08 of 0.79 (baseline + 1 follow-up visit; read `auc_mean`) |

Anything outside is reported as "not reproduced", with the number. It is not reported as "failed to run".

The by-sex AUCs (women, men) are pooled out-of-fold AUCs. Compare them with `auc_pooled`, not `auc_mean`. `summary.json` also has `subtype_trajectories` (mean progression score at +10 years per subtype and outcome, fast minus slow, and `n_outcomes_fast_faster`), and the same table is written to `subtype_trajectories.csv`.

## 8. Runbook: RQ1 in one day
All data commands in a plain terminal (not Claude Code).
1. **Get the code.** Merge `lightweight-hahnel` into `main` (or check it out). `pip install -r requirements.txt`,
   `bash scripts/setup_cmdstan.sh`, `python -m pytest`.
2. **Set the env vars** `PPMI_DATA_DIR` and `PPMI_RESULTS_DIR` (outside the repo). Write down the download date.
3. **Check the data.** `python -m src.data.check_data`. Fix names in `src/data/ppmi_config.py` until all files and
   columns are found and the cohort is near 409. Also read `n_part3_ties` and `n_duplicate_rows` in its output. If the PD
   cohort count is 0, the COHORT_DEFINITION text differs (e.g. curly apostrophe) - fix COHORT_VALUE. The tool then
   prints the per-rule counts and a hint. Check these in the PPMI data dictionary (VERIFY checklist):
   - File name patterns.
   - Column names: PATNO, EVENT_ID, INFODT, COHORT_DEFINITION, SEX, BIRTHDT, PDDXDT, NHY, PDSTATE, PDTRTMNT, PAG_NAME,
     NP1RTOT, NP1PTOT, NP2PTOT, NP3TOT, NP4TOT, NP2WALK, NP2FREZ, NP3GAIT, NP3FRZGT, NP3PSTBL, MCATOT, SCAU1-SCAU25.
   - Codes: SCOPA-AUT 9 on SCAU8-13 = catheter, recoded to 3, and missing elsewhere; 101 = unable to rate on the
     UPDRS items (becomes missing). PAG_NAME: NUPDRS3A = ON exam.
   - Event IDs V01-V17 and their months since baseline.
   - SEX coding (0 = female in current PPMI).
4. **Crash check.** `python -m src.pipelines.rq1_reproduce --quick` (~15 min).
5. **Full run.** `python -m src.pipelines.rq1_reproduce` (8-14 h on the MacBook: start it overnight, plugged in, lid
   open, or `sudo pmset -a disablesleep 1`; prefix with `nohup ... &` so a closed terminal does not kill it). If time is
   short, use `--ltjmm light` (~2-3 h) and look at the R-hat lines in the output (`rhat_max_population`, `rhat_max_all`).
   R-hat covers all parameters, including the per-patient time shifts, intercepts and slopes; `rhat_ok` uses the maximum
   over all. Stan's raw draws go to `$PPMI_RESULTS_DIR/<run>/stan_csv/` (patient level: never share).
6. **Read** the `"comparison"` block at the end of `$PPMI_RESULTS_DIR/rq1/summary.json` (or `rq1_light`) against the
   criteria in section 7.
7. **Write up.** Counts and metrics only, the data version, and the list of deviations from section 6.

## After RQ1
- RQ2: cross-fitted prognosis script (building blocks in `src/eval/crossfit.py`).
- RQ3: biomarkers (SAA, NfL, CSF Aβ42 and p-tau), subtype x sex models.
- RQ4: rule-based subtypes, and the other baselines (GMM on baseline features, direct prediction without subtypes).
- Stability over patient bootstrap resamples (the code does random seeds only so far).
- Medication (LEDD) reporting.
- Stretch: SexVaDER (`vader.fit(..., cond=True)` already exists).

## Decisions already made
- **Leakage:**
  - The full-cohort fit is used for the reproduction and the biomarkers.
  - The prognosis test uses 5-fold cross-fitting.
  - Held-out patients never pass through LTJMM or VaDER; a baseline-only classifier scores them.
- **LTJMM:** kept, and done as faithfully to Hähnel as the compute allows.
- **Sex:** no claim that the latent space is sex-invariant. SexVaDER is a stretch goal; the question is only whether
  stratifying on sex gives better results.
- **Reliability:**
  - **Stability** is how often a patient lands in the same subtype.
  - **Prediction** is how well the first visits predict the subtype and later decline.
  - Women minus men gaps are judged against ±0.10, with 2,000 patient bootstrap resamples. The verdict is equal,
    different, or inconclusive.
- **Data:** data stays outside the repo, and no AI tools touch PPMI data.
- **Scope:** with one person, the minimum deliverable comes first (reproduction, by-sex evaluation, biomarkers).

## How to work in version control
- One branch per task, with a pull request into `main`. No coordination needed.
- Run `git status` before every commit. The `.gitignore` also blocks `.csv`, `.npz`, `.pt` and `results/` as a backstop.
- Run `python -m pytest` before pushing.

## 9. Where to look
- [`README.md`](../README.md): setup and how to run RQ1
- [`progress_report.md`](progress_report.md): proposal changes, our choices (§5), the 15 review findings and their status (§6)
- [`proposal/`](proposal/): the plan

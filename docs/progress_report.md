# Progress report: proposal revision and RQ1 code

*1 November 2026, with updates from 3 November marked. This covers the work on branch `docs/add-proposal` (7 commits),
done with Claude Code. For the current state and who does what next, start with [`handoff.md`](handoff.md).*

## 1. Status at a glance

- **Proposal:** copied from Overleaf into `docs/proposal/` and revised to address all four feedback points.
- **Code:** everything needed to run RQ1 (reproduce Hähnel et al. 2024) once the PPMI files are in the data folder (outside the repo, see section 4):
  PPMI loader, LTJMM step, VaDER fixes, evaluation code, and one command that runs the whole pipeline.
- **Tests:** 29 pass, 1 is skipped (the LTJMM fit, which needs CmdStan installed). The tests use small made-up tables in
  PPMI format, never real data.
- **Not done yet:**
  - The code has not run on real PPMI data.
  - The Stan model had never been compiled. *(Update 3 Nov: it compiles and its test passes.)*
  - A code review found 15 problems that are not fixed yet (section 6).

## 2. Proposal changes (`docs/proposal/`)

The LaTeX sources were copied from Overleaf. The template files (`preprint.cls`, `logo/`) were not copied, so compile on
Overleaf or copy them over first.

| Feedback point | What we changed |
|---|---|
| 1. Future visits leak into prognosis | **"One pipeline, used two ways"** (Evaluation section). (1) The full-cohort fit, exactly as in Hähnel, is used for the reproduction, biomarkers, and describing subtypes by sex. (2) The prognosis test uses 5-fold cross-fitting, stratified by sex. LTJMM, VaDER, and a baseline-only classifier are fit on the training folds only. Held-out patients never pass through LTJMM or VaDER: the classifier gives them a subtype probability from visits before a cutoff (baseline, or baseline + year 1), and that is scored against their later raw outcomes. |
| 2. Say what is reproduced | We keep **LTJMM**, as in Hähnel. Their cohort rules and 7 outcomes are used (MDS-UPDRS I–IV, PIGD, MoCA, SCOPA-AUT). The medication rule is OFF-medication Part III where recorded. DaTscan, RBD, ESS, and biofluids are used for validation only, never as inputs. The Methods section now lists what is the same, simplified, not reproduced, and added. |
| 3. Sex conditioning is not sex invariance | We dropped the invariance claim. Our question is only whether stratifying on sex gives better results. SexVaDER is now a stretch goal. Cluster labels are matched across runs before comparing stability (the fast subtype is always the one with faster mean decline). |
| 4. Margin and bootstrap for sex gaps | Gap = women minus men. Its 95% interval comes from 2,000 patient bootstrap resamples, stratified by sex. Margin ±0.10: the interval inside → **equally reliable**, entirely outside → **different**, otherwise **inconclusive**. With ~25 fast-progressing women the AUC gap interval is about ±0.15, so only large gaps can be ruled out. Biomarkers use a subtype × sex interaction with FDR correction. |

The two reliability measures are now defined:
- **Stability** is how often a patient lands in the same subtype across reruns.
- **Prediction** is how well early visits predict a patient's subtype and later decline (AUC).

**Other fixes:**
- RQs are renumbered 1–4 (RQ4 is the rule-based comparison).
- The figure now says "LTJMM + VaDER".
- Typos and a stray "1" in `main.tex` are fixed.
- The timeline, compute, and risks in the Plan section are updated.

## 3. Code

| Folder | What it does |
|---|---|
| `src/data/ppmi_config.py` | All PPMI file names, column names, outcome definitions, and Hähnel's cohort rules, in one file. **Names come from memory: check them against your download.** |
| `src/data/ppmi.py`, `check_data.py` | Loads the PPMI CSVs, builds visits and the 7 outcomes, and applies the cohort rules (diagnosis ≤ 2 years before baseline, H&Y 0–2, untreated, age > 30, ≥ 1 follow-up). `check_data` lists missing files and columns and prints patient counts at each rule. |
| `src/ltjmm/` | The LTJMM Stan model, copied from the `ltjmm` R package (atri-biostats/ltjmm, commit 750af0b). Priors and likelihood are unchanged; only which values get saved was changed. `ltjmm.py` normalizes outcomes, runs Stan through CmdStanPy with Hähnel's MCMC settings, checks R-hat < 1.05, and computes the progression scores VaDER uses. |
| `src/model/vader.py` | Fixes to the scaffold VaDER, closer to the original VaDER code:<br>- missing-value imputation per visit and feature, started at the observed means<br>- gradient clipping<br>- seeded runs<br>- a mixture-prior start that doesn't crash when the latent space collapses<br>- noisy synthetic samples |
| `src/model/tuning.py` | Random hyperparameter search over Hähnel's grid. Settings that diverge or collapse are skipped. |
| `src/eval/` | Label matching across runs, consensus clustering, prediction strength for choosing K, per-patient stability, bootstrap gap with the ±0.10 verdict, AUC and calibration, nested-CV baseline prediction, and the cross-fitting needed for RQ2. |
| `src/pipelines/rq1_reproduce.py` | The whole RQ1 run: cohort → LTJMM → progression scores → VaDER tuning → K by prediction strength → 20 final runs + consensus → fast/slow labels → baseline-only AUC overall and by sex. |
| `tests/` | 5 test files. Each part is checked on made-up data, including the RQ1 pipeline end to end. |

## 4. How to run RQ1

The full steps are in the main `README.md`. Run steps 2–4 in your own terminal, never through an AI tool (section 8).
1. Install the requirements, then CmdStan once: `bash scripts/setup_cmdstan.sh`. Then run `python -m pytest`.
2. Put the PPMI CSVs in `$PPMI_DATA_DIR` (default `~/PPMI/data`, outside the repo; folders inside the repo are refused).
   Run `python -m src.data.check_data`. You should see about 423 PD patients before the rules and about 409 after.
3. Run `python -m src.pipelines.rq1_reproduce --quick` to smoke test (writes `$PPMI_RESULTS_DIR/rq1_quick`), then without
   `--quick` (writes `$PPMI_RESULTS_DIR/rq1`). The full LTJMM fit may take hours. Quick and full runs use different folders
   by default; keep it that way (see issue 10).
4. Compare `$PPMI_RESULTS_DIR/rq1/summary.json` with Hähnel: K = 2, about 18% fast-progressing, baseline AUC about 0.68.

## 5. Our choices where the paper is not specific

| Choice | Where |
|---|---|
| "t = 0" for progression scores means time of diagnosis (`--reference baseline` uses the first visit instead) | `src/ltjmm/ltjmm.py` |
| MCMC draws thinned by 50 (1,000 draws kept) to keep files small | `src/ltjmm/ltjmm.py` |
| Hyperparameters scored by loss on 20% of patients held out from training. 10 settings per K instead of Hähnel's 360 | `src/model/tuning.py` |
| 50 training epochs (Hähnel) plus 20 pretraining epochs (ours) | `src/pipelines/rq1_reproduce.py` |
| Prediction-strength null: shuffle the judging model's labels. Choose the smallest K with p < 0.05 whose clusters are all used | `src/eval/prediction_strength.py` |
| Consensus: average-linkage clustering on 1 − co-assignment (Monti et al. 2003) | `src/eval/consensus.py` |
| Cohort window: baselines 2010–2013, visits up to 2020 | `src/data/ppmi_config.py` |
| 5 annual visits (BL, V04, V06, V08, V10) | `src/data/ppmi_config.py` |
| Part III: keep the OFF exam. If a visit only has an ON exam, Part III and PIGD count as missing | `src/data/ppmi_config.py` |
| SCOPA-AUT code 9 treated as missing (probably wrong, see issue 3) | `src/data/ppmi_config.py` |
| Rapid progression (RQ2) = top-quartile change in MDS-UPDRS II+III at 24–48 months | proposal, `src/eval/crossfit.py` |

## 6. Known problems

### Not yet verified
- ~~The Stan model has never been compiled or run.~~ *Update 3 Nov:* CmdStan is installed, and the model compiles and
  recovers known slopes on simulated data (`python -m pytest tests/test_ltjmm.py -k fit`).
- **The PPMI file and column names are unchecked.** `check_data` will show what is missing.
- **The full LTJMM run time.** *Update 3 Nov:* on made-up data at PPMI size, 600 iterations took 11 min on a 10-core Mac,
  so a full fit is roughly 7.5 hours. Confirm on real data.

### Code review findings (open, not fixed)
The review read every change on the branch and ran small examples. Issues 2, 3 and 6 rely on PPMI coding rules recalled
from memory, so check those against the PPMI data dictionary.

| # | Problem | Where | Affects RQ1? |
|---|---|---|---|
| 1 | An ON-medication baseline Part III row is dropped whole, including the "on treatment" flag, so a treated patient can pass as untreated | `src/data/ppmi.py:84` | Yes: wrong patients |
| 2 | PIGD averages in the "unable to rate" code 101, so one 101 gives PIGD = 21 on a 0–4 scale | `src/data/ppmi_config.py:60` | Yes: wrong scores |
| 3 | On the SCOPA-AUT urinary items, 9 means "uses a catheter" (worst). The code treats it as missing, so that visit's whole SCOPA score is lost | `src/data/ppmi_config.py:65` | Yes: sickest patients lose SCOPA |
| 4 | Month-only dates are converted with days ÷ 365.25, so patients right at the 2-year or 1-month edge are kept or dropped depending on month length | `src/data/ppmi.py:185` | Yes: a few patients |
| 5 | Visits with no date count toward "≥ 2 visits" but are then dropped from the model | `src/data/ppmi.py:204` | Yes: a few patients |
| 6 | When two Part III exams have no ON/OFF recorded, the one kept depends on row order | `src/data/ppmi.py:80` | Possibly |
| 7 | If the judging model fails, prediction strength scores a perfect 1.0 for that K | `src/eval/prediction_strength.py:63` | Yes: can pick wrong K |
| 8 | If every setting fails at one K (say K = 5), the whole run crashes instead of skipping that K | `src/model/tuning.py:49` | Yes: crash |
| 9 | Consensus can return fewer than K groups when distances tie, which crashes the AUC step (most likely with `--quick`) | `src/eval/consensus.py:25` | Yes: crash |
| 10 | A cached LTJMM fit is reused even if it was a quick fit or the data coding changed | `src/pipelines/rq1_reproduce.py:184` | Yes: stale results |
| 11 | `.gitignore` now protects only the top-level `data/` folder. A nested `notebooks/data/` would not be ignored | `.gitignore:223` | Data safety |
| 12 | A NaN is written into `summary.json` as `NaN`, which is not valid JSON | `src/pipelines/rq1_reproduce.py:153` | Minor |
| 13 | `--reference baseline` silently uses the diagnosis reference for patients missing a BL visit | `src/ltjmm/ltjmm.py:184` | Only with that flag |
| 14 | VaDER can only score sequences with the same number of visits it was trained on | `src/model/vader.py:81` | No |
| 15 | The outcome order is defined in two places, so plot labels could go out of sync | `src/pipelines/rq1_reproduce.py:139` | Minor |

Issues 1–3 and 7–10 should be fixed before the real RQ1 run. Each fix is small.

## 7. Not started

- **RQ2 run script.** The building blocks exist (`src/eval/crossfit.py`, `src/eval/baseline_prediction.py`).
- **Bootstrap stability.** The proposal measures stability over seeds *and* patient bootstrap resamples; the code does seeds only so far.
- **RQ3:** biomarkers (SAA, NfL, Aβ42, p-tau) by subtype × sex.
- **RQ4:** rule-based subtypes.
- **Other:** reporting medication (LEDD), the synthetic-data check of which sex gaps are detectable, the generative-quality
  evaluation, and SexVaDER (stretch goal).

## 8. Reminders

- **PPMI data must never be committed, pushed, or uploaded anywhere (PPMI Data Use Agreement).** Data and results live
  outside the repo, in `$PPMI_DATA_DIR` and `$PPMI_RESULTS_DIR` (`src/paths.py`). Run `git status` before every commit.
- **No AI tools on PPMI data.** The Data Use Agreement (Appendix A) forbids applying AI agents to individual-level PPMI
  data, even ones that promise privacy. AI tools work only on code and synthetic data. Patient-level outputs
  (`subtypes.csv`, `ltjmm.npz`, model weights, samples from models trained on PPMI) count as PPMI data.
- `src/ltjmm/ltjmm_mvnorm_ranef.stan` is GPL-3 (from the `ltjmm` package; the notice is kept in the file). If the repo is
  public, that license applies to that file.

## Commits

| Commit | What |
|---|---|
| `7ad2b2a` | Proposal LaTeX copied from Overleaf |
| `e6f1025` | Proposal revised to address the feedback |
| `d18a0ae` | VaDER fixes and hyperparameter search |
| `2eda59c` | Evaluation code |
| `d2a7c07` | LTJMM step |
| `90ba43a` | PPMI loader and RQ1 pipeline |
| `86bc4b1` | Tests, setup instructions, `.gitignore` update |

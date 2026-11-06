# Progress report: proposal revision and RQ1 code

*1 November 2026, with updates from 3 and 5 November marked. This covers the work on branch `docs/add-proposal` (7 commits),
done with Claude Code. For the current state and what to do next, start with [`handoff.md`](handoff.md). The project is now one student
(Vikram) working with Claude Code; Meilin and Maitreyee are no longer contributing.*

## 1. Status at a glance

- **Proposal:** copied from Overleaf into `docs/proposal/` and revised to address all four feedback points.
- **Code:** everything needed to run RQ1 (reproduce Hähnel et al. 2024) once the PPMI files are in the data folder (outside the repo, see section 4):
  PPMI loader, LTJMM step, VaDER fixes, evaluation code, and one command that runs the whole pipeline.
- **Tests:** small made-up tables in PPMI format, never real data. (Run `python -m pytest`; all tests should pass, about 2-3 minutes.)
- **Not done yet:**
  - The code has not run on real PPMI data.
  - The Stan model had never been compiled. *(Update 3 Nov: it compiles and its test passes.)*
  - ~~A code review found 15 problems that are not fixed yet (section 6).~~ *Update 5 Nov:* all 15 are fixed on branch
    `lightweight-hahnel` (section 6).
  - *Update 5 Nov:* the pipeline is now the "lightweight Hähnel" version (section 9). The PPMI file names and coding
    rules are still unchecked against the data dictionary.
  - *Update 6 Nov:* the code ran on the real PPMI download (section 10). All file and column names were found as
    configured; the cohort is 402 patients (Hähnel: 409); `--quick` ran end to end in 20 minutes. The light MCMC run
    finished at 04:52 (93 min); its results are in [`rq1_results.md`](rq1_results.md): K = 2, five of six
    reproduction criteria met (the fast fraction is 41 % vs Hähnel's 18 %); by sex, stability is "equal" and the
    prediction gaps are "inconclusive". The full run (05:06–09:42) confirms it: K = 2, fast 39 %, AUC 0.685 / 0.728,
    same verdicts. A hyperparameter search recovers a Hähnel-sized fast cluster (15 %, 73 % men) but as K = 3; a
    random forest does not beat logistic regression. RQ1 is answered; see `rq1_results.md`.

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

*Update 5 Nov:* rows below are marked "5 Nov" where they changed, see also section 9.

| Folder | What it does |
|---|---|
| `src/data/ppmi_config.py` | All PPMI file names, column names, outcome definitions, and Hähnel's cohort rules, in one file. **Names come from memory: check them against your download.** |
| `src/data/ppmi.py`, `check_data.py` | Loads the PPMI CSVs, builds visits and the 7 outcomes, and applies the cohort rules (diagnosis ≤ 2 years before baseline, H&Y 0–2, untreated, age > 30, ≥ 1 follow-up). `check_data` lists missing files and columns and prints patient counts at each rule. *5 Nov:* uses every scheduled visit BL–V17 (grid = months since baseline), month-precision date math, recodes per item (101 and SCOPA-AUT 9), the treatment flag is the maximum over all exams of a visit, and `followup_features()` was added. |
| `src/ltjmm/` | The LTJMM Stan model, copied from the `ltjmm` R package (atri-biostats/ltjmm, commit 750af0b). Priors and likelihood are unchanged; only which values get saved was changed. `ltjmm.py` normalizes outcomes, runs Stan through CmdStanPy with Hähnel's MCMC settings, checks R-hat < 1.05, and computes the progression scores VaDER uses. *5 Nov:* Hähnel's scaling (time and age at diagnosis ÷ 10, not centred, seed 1); `latent_time_scores()` gives the VaDER input at latent times −10, 0, +10 years; `LIGHT_MCMC` (4 × 5,000) for a same-day fit; `data_hash` and `matches()` detect a stale cached fit (data fingerprint only; the pipeline also compares MCMC settings and seed); the `reference="baseline"` option is gone. |
| `src/model/vader.py` | Fixes to the scaffold VaDER, closer to the original VaDER code:<br>- missing-value imputation per visit and feature, started at the observed means<br>- gradient clipping<br>- seeded runs<br>- a mixture-prior start that doesn't crash when the latent space collapses<br>- noisy synthetic samples<br>*5 Nov:* Hähnel-like defaults (10 pretraining + 50 epochs, no KL warm-up, early stopping 0.03 over 8 epochs), `latent_dim=1` supported |
| `src/model/tuning.py` | Random hyperparameter search over Hähnel's grid. Settings that diverge or collapse are skipped. *5 Nov:* `HAHNEL_GRID` now has latent sizes; `HAHNEL_PPMI_PARAMS` holds the published final PPMI settings (Supplementary Table 9); `random_search` returns `None` instead of crashing when nothing works. |
| `src/eval/` | Label matching across runs, consensus clustering, prediction strength for choosing K, per-patient stability, bootstrap gap with the ±0.10 verdict, AUC and calibration, nested-CV baseline prediction, and the cross-fitting needed for RQ2. *5 Nov:* prediction strength by repeated 2-fold CV in both directions; consensus with complete linkage; logistic regression with Hähnel's lambda grid; optional random forest with their published PPMI settings. |
| `src/pipelines/rq1_reproduce.py` | The whole RQ1 run: cohort → LTJMM → progression scores → VaDER (published settings, or a small search) → K by prediction strength → 20 final runs + consensus → fast/slow labels → baseline-only AUC overall and by sex, and a "comparison" block against Hähnel. *5 Nov:* finished (see section 9). |
| `tests/` | One test file per area. Each part is checked on made-up data, including the RQ1 pipeline end to end. |

## 4. How to run RQ1

The full steps are in the main `README.md`. Run steps 2–4 in your own terminal, never through an AI tool (section 8).
1. Install the requirements, then CmdStan once: `bash scripts/setup_cmdstan.sh`. Then run `python -m pytest`.
2. Put the PPMI CSVs in `$PPMI_DATA_DIR` (default `~/PPMI/data`, outside the repo; folders inside the repo are refused).
   Run `python -m src.data.check_data`. You should see about 423 PD patients before the rules and about 409 after.
3. Run `python -m src.pipelines.rq1_reproduce --quick` as a crash check (~15 min, `$PPMI_RESULTS_DIR/rq1_quick`). Then the
   real run:
   ```
   python -m src.pipelines.rq1_reproduce [--quick] [--k K] [--search N] [--rf] [--ltjmm {hahnel,light}]
                                         [--refit-ltjmm] [--seed S] [--data-dir DIR] [--out DIR]
   ```
   - default: full Hähnel MCMC (4 chains × 25,000 iterations, 8–14 h on a 10-core MacBook, timed on PPMI; see section 10, not
     PPMI size) → `$PPMI_RESULTS_DIR/rq1`
   - `--ltjmm light`: 4 chains × 5,000 iterations (~2–3 h); the R-hat < 1.05 check says whether it was enough →
     `$PPMI_RESULTS_DIR/rq1_light`
   - `--search N`: N random settings per K over Hähnel's grid (~2 s per fit) instead of the published settings;
     `--rf`: also random forest; `--k`: fix K; `--refit-ltjmm`: ignore the cached LTJMM fit (reused only if the data
     fingerprint matches and the pipeline finds the same MCMC settings and seed). `--k` must be at least 2.
4. Outputs: `summary.json` (counts and metrics only, ending in a `"comparison"` block), `subtypes.csv` and `ltjmm.npz`
   (patient level), `cohort_audit.csv`, `prediction_strength.csv`, `vader_trials.csv` (with `--search`),
   `subtype_trajectories.csv`, `trajectories.png`, `stan_csv/` (Stan's raw draws, patient level: never share), `run.log`.
5. Compare with Hähnel using the criteria in `handoff.md` section 7.

## 5. Our choices where the paper is not specific

*Updated 5 Nov. Rows that were replaced are struck through.*

| Choice | Where |
|---|---|
| ~~"t = 0" for progression scores means time of diagnosis (`--reference baseline` uses the first visit instead)~~ Now follows Hähnel's code: predictions at latent times −10, 0, +10 years, minus the value at −10 years, divided by the SD at −10 years. The paper's text says t = 0; their code subtracts the earliest time point | `src/ltjmm/ltjmm.py` |
| ~~MCMC draws thinned by 50~~ Thinning only reduces file size. Hähnel thinned by 5. Ours: `thin = 50` for the Hähnel run (1,000 draws kept of 50,000), `thin = 10` for `--ltjmm light`; set in `ltjmm.py` | `src/ltjmm/ltjmm.py` |
| ~~Hyperparameters scored by loss on 20% held-out, 10 settings per K~~ Default: the published final PPMI settings (K = 2, lr 1e-4, batch 16, hidden [64, 1]). With `--search N`: N settings per K, each scored by loss on 20% of patients held out (our choice; the paper does not say) | `src/model/tuning.py` |
| 10 pretraining epochs and 50 training epochs with early stopping (ratio 0.03 over 8 epochs), no KL warm-up (as in their code) | `src/model/vader.py` |
| Prediction strength: repeated 2-fold CV in both directions (as in the VaDER package). Null: shuffle the judging model's labels. Smallest K with p < 0.05. A model that collapses to fewer than K clusters counts as a failed split in both roles (judge and test model); a K is eligible only if at most half of its splits failed and its mean prediction strength beats the permutation null (p < 0.05). 10 repeats, 200 permutations (Hähnel: 20 and 1000) | `src/eval/prediction_strength.py` |
| Consensus: complete-linkage clustering on 1 − co-assignment, as in the VaDER package (the paper does not say) | `src/eval/consensus.py` |
| Cohort window: baselines 2010–2013, visits up to 2020 | `src/data/ppmi_config.py` |
| ~~5 annual visits (BL, V04, V06, V08, V10)~~ All scheduled visits BL–V17 through 2020 feed the LTJMM, grid = months since baseline. Our choice | `src/data/ppmi_config.py` |
| Part III: keep the OFF exam. If a visit only has an ON exam, Part III and PIGD count as missing. When the ON/OFF state is blank, the page name (PAG_NAME, NUPDRS3A = ON exam; **VERIFY**) breaks the tie; remaining ties are counted (`n_part3_ties`). Duplicate rows in other visit tables keep the most complete row (`n_duplicate_rows`). The visit's treatment flag uses all its exams | `src/data/ppmi_config.py` |
| ~~SCOPA-AUT code 9 treated as missing~~ Recoded per item: 3 on SCAU8–13, missing elsewhere. **VERIFY against the data dictionary** | `src/data/ppmi_config.py` |
| PIGD: code 101 ("unable to rate") becomes missing. **VERIFY** | `src/data/ppmi_config.py` |
| Rapid progression (RQ2) = top-quartile change in MDS-UPDRS II+III at 24–48 months | proposal, `src/eval/crossfit.py` |

## 6. Known problems

### Not yet verified
- ~~The Stan model has never been compiled or run.~~ *Update 3 Nov:* CmdStan is installed, and the model compiles and
  recovers known slopes on simulated data (`python -m pytest tests/test_ltjmm.py -k fit`).
- ~~The PPMI file and column names are unchecked.~~ *Update 6 Nov:* all found on the 03 Nov 2026 data cut (section 10).
  The coding rules (SCOPA-AUT 9, code 101, valid ranges, PAG_NAME) are still not checked against the data dictionary.
- **The full LTJMM run time.** *Update 3 Nov:* on made-up data at PPMI size, 600 iterations took 11 min on a 10-core Mac,
  so a full fit is roughly 7.5 hours. *Update 6 Nov, on PPMI:* 2 chains × 600 iterations took 19.6 min, so the full fit
  (4 × 25,000) is **8–14 hours** on the MacBook and `--ltjmm light` (4 × 5,000) about **2–3 hours**.

### Code review findings (all fixed on branch `lightweight-hahnel`, 5 Nov)
The review read every change on the branch and ran small examples. Issues 2, 3 and 6 rely on PPMI coding rules recalled
from memory, so check those against the PPMI data dictionary.

Status as of 5 Nov. The table is kept for the record; line numbers are from 1 November.

| # | Problem | Where | Affects RQ1? | Status |
|---|---|---|---|---|
| 1 | An ON-medication baseline Part III row is dropped whole, including the "on treatment" flag, so a treated patient can pass as untreated | `src/data/ppmi.py:84` | Yes: wrong patients | Fixed (data, lightweight commit) |
| 2 | PIGD averages in the "unable to rate" code 101, so one 101 gives PIGD = 21 on a 0–4 scale | `src/data/ppmi_config.py:60` | Yes: wrong scores | Fixed (data); VERIFY code 101 |
| 3 | On the SCOPA-AUT urinary items, 9 means "uses a catheter" (worst). The code treats it as missing, so that visit's whole SCOPA score is lost | `src/data/ppmi_config.py:65` | Yes: sickest patients lose SCOPA | Fixed (data); VERIFY recoding |
| 4 | Month-only dates are converted with days ÷ 365.25, so patients right at the 2-year or 1-month edge are kept or dropped depending on month length | `src/data/ppmi.py:185` | Yes: a few patients | Fixed (month arithmetic) |
| 5 | Visits with no date count toward "≥ 2 visits" but are then dropped from the model | `src/data/ppmi.py:204` | Yes: a few patients | Fixed (undated visits) |
| 6 | When two Part III exams have no ON/OFF recorded, the one kept depends on row order | `src/data/ppmi.py:80` | Possibly | Fixed (PAG_NAME fallback; residual ties counted) |
| 7 | If the judging model fails, prediction strength scores a perfect 1.0 for that K | `src/eval/prediction_strength.py:63` | Yes: can pick wrong K | Fixed (Maitreyee's merged branch) |
| 8 | If every setting fails at one K (say K = 5), the whole run crashes instead of skipping that K | `src/model/tuning.py:49` | Yes: crash | Fixed (`random_search` returns `None`) |
| 9 | Consensus can return fewer than K groups when distances tie, which crashes the AUC step (most likely with `--quick`) | `src/eval/consensus.py:25` | Yes: crash | Fixed (Maitreyee's merged branch) |
| 10 | A cached LTJMM fit is reused even if it was a quick fit or the data coding changed | `src/pipelines/rq1_reproduce.py:184` | Yes: stale results | Fixed (`data_hash` covers the Stan input arrays, outcomes and Stan file text; `matches()` checks the data, the pipeline checks MCMC settings and seed) |
| 11 | `.gitignore` now protects only the top-level `data/` folder. A nested `notebooks/data/` would not be ignored | `.gitignore:223` | Data safety | Fixed (`.gitignore` depth) |
| 12 | A NaN is written into `summary.json` as `NaN`, which is not valid JSON | `src/pipelines/rq1_reproduce.py:153` | Minor | Fixed (Maitreyee's merged branch) |
| 13 | `--reference baseline` silently uses the diagnosis reference for patients missing a BL visit | `src/ltjmm/ltjmm.py:184` | Only with that flag | Fixed (baseline reference option removed) |
| 14 | VaDER can only score sequences with the same number of visits it was trained on | `src/model/vader.py:81` | No | Moot (VaDER always sees 3 fixed time points) |
| 15 | The outcome order is defined in two places, so plot labels could go out of sync | `src/pipelines/rq1_reproduce.py:139` | Minor | Fixed (order taken from the LTJMM result) |

Still open: the PPMI coding rules behind issues 2, 3 and 6 come from memory. Check them against the data dictionary before the real run.

## 7. Not started

- **RQ2 run script.** The building blocks exist (`src/eval/crossfit.py`, `src/eval/baseline_prediction.py`).
- **Bootstrap stability.** The proposal measures stability over seeds *and* patient bootstrap resamples; the code does seeds only so far.
- **RQ3:** biomarkers (SAA, NfL, Aβ42, p-tau) by subtype × sex.
- **RQ4:** rule-based subtypes.
- **Results on real PPMI data.** The light and full runs are in progress (section 10); the reproduction criteria check
  (`handoff.md` section 7) and the write-up come after.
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

## 9. Lightweight Hähnel pipeline (5 November 2026)

*Branch `lightweight-hahnel`. Commit `b68b2bf` changed the four building blocks (data, LTJMM, VaDER, evaluation); the
pipeline script and its test were then rewritten for them.*

**Why.** The team is now one student. Hähnel et al.'s full search (360 settings × 20 repeats) costs about 30 CPU-hours,
and the LTJMM fit alone is 8–14 hours on a laptop. We keep the same steps and drop the parts that cost most and add least to a
reproduction.

### Hähnel → ours

| | Hähnel et al. 2024 | Ours | Reason |
|---|---|---|---|
| Hyperparameters | 360-setting × 20-repeat search | Their published final PPMI values (Supplementary Table 9: K = 2, lr 1e-4, batch 16, hidden [64, 1] → `hidden=64`, `latent_dim=1`); optional `--search N` | Cost (~30 CPU-hours) |
| Baseline classifiers | logistic + random forest + XGBoost | Logistic regression; optional random forest with their published PPMI settings (`--rf`) | Cost, and XGBoost adds little |
| VaDER | TensorFlow, peephole LSTM | PyTorch, standard LSTM, z fed at every decoder step | TensorFlow code is outdated; peephole LSTM has no PyTorch layer |
| Prediction strength | 1000 permutations, 20 repeats of 2-fold CV | 200 permutations, 10 repeats | Cost |
| Consensus | method not stated in the paper | Complete linkage on 1 − co-assignment, as in the VaDER package | Follows the package they used |
| LTJMM time scaling | time and age at diagnosis ÷ 10, not centred | Same (we had years, centred) | Match their code |
| VaDER input | LTJMM predictions at latent times −10, 0, +10 years, minus the value at −10 years, ÷ SD at −10 years | Same. The paper's text says t = 0, their code uses the earliest point | Match their code |
| VaDER training | early stopping (ratio 0.03, 8 epochs), 10 pretraining epochs, no KL warm-up | Same (we had 20 pretraining epochs and a KL warm-up option on) | Match their code |
| LTJMM seed | 1 | 1 | |
| LTJMM outcome order | alphabetical (ltjmm R package) | Same: moca, pigd, scopa, updrs1, updrs2, updrs3, updrs4 (matched). The sum-to-zero intercept constraint falls on the last, UPDRS IV | Match their code |
| Visits | n/a | All scheduled PPMI visits BL–V17 through 2020 feed the LTJMM, grid = months since baseline | Our choice |
| LTJMM MCMC | 4 chains × 25,000 iterations | Default the same. `--ltjmm light`: 4 × 5,000 (~2–3 h), checked by R-hat < 1.05 | Same-day option |

### Reproduction targets and criteria
Targets from the paper: 409 patients, K = 2, fast 74 / slow 335 (18%), 73.0% men in fast vs 65.4% in slow, baseline AUC
0.68 (their best of three models), baseline + 1 follow-up visit AUC 0.79. `summary.json` ends with a `"comparison"`
block with ours next to these. The proposed criteria for "reproduced" are in `handoff.md` section 7. Anything outside is
reported as "not reproduced" with the number.

### Still to verify
~~File and column names~~ (verified 6 Nov, section 10). SCOPA-AUT code 9 recoding, code 101 on the PIGD items, item
valid ranges, `PAG_NAME` values, and event IDs V01–V17 with their months: against the PPMI data dictionary
(`Code_List_-__Annotated__03Nov2026.csv` in the download).

## 10. First runs on real PPMI data (6 November 2026)

**Data.** PPMI study-data cut of **03 November 2026**, downloaded by Vikram, kept outside the repo. All ten tables and
every configured column were found with the file patterns and column names as written in `src/data/ppmi_config.py`
(nothing had to be renamed). The download also contains PPMI's annotated code list and the Data User Guide.

**Cohort audit** (`python -m src.data.check_data`, counts only):

| Rule | Patients left |
|---|---|
| Participants in the download | 9,451 |
| PD cohort | 2,270 |
| Has a baseline visit | 1,800 |
| Baseline between 2010-01-01 and 2013-12-31 | 432 |
| Diagnosis ≤ 2 years before baseline | 420 |
| Hoehn & Yahr ≤ 2 at baseline | 418 |
| Untreated at baseline | 418 |
| Age > 30; sex recorded | 418 |
| ≥ 2 visits with data | **402** (135 women) |

Hähnel et al. had 409. We accept the 7-patient gap: PPMI has re-classified some participants since their 2020–21
download, and the exact rules they used for "at least one additional visit" are not published. Other counts: 354 of the
402 have a V04 (year-1) visit; 10 visits have Part III exams that still tie after every tie-break; 1 duplicate visit row.

**Missingness pattern** (from the audit by visit; percentages, no small cells): Part III and PIGD are missing at 15–30 %
of the annual visits from V04 on. That is the OFF-only rule: a treated patient whose visit has only an ON-state exam gets
no Part III for that visit. We keep the rule (mixing ON scores in would make patients look like they improve when they
start medication). `DROP_ON_ONLY_PART3 = False` is available as a sensitivity check. The semiannual visits (V05, V07,
V09, V11) have Parts I–II but mostly no Part III, MoCA or SCOPA-AUT (remote/questionnaire visits); LTJMM simply has fewer
rows there. Part IV is 100 % missing at baseline and decreases afterwards, as Hähnel noted. MoCA is complete at baseline
through the screening-visit fallback. The large "items set to missing" count for SCOPA-AUT is the sex-specific items
(code 9 = not applicable) on men's visits, as expected.

**Crash check** (`--quick`, 20 min): the whole pipeline ran end to end on the real data and wrote every output file.
The quick LTJMM (2 chains × 600 iterations) already converged (R-hat 1.04 over all parameters, 0 divergences); the
`lkj_corr_cholesky` messages Stan prints during warm-up are rejected proposals, not errors. The quick run's VaDER and K
numbers are **not results** (10 training epochs, 4 splits, 20 permutations): it chose K = 3 with a "fast" cluster of
two-thirds of the cohort and K = 2 scored below its null, which is what an untrained model looks like.

**Timing on the MacBook (10 cores):** 2 chains × 600 iterations = 19.6 min, so the full Hähnel MCMC is **8–14 h** and
`--ltjmm light` **2–3 h**. Stan runs one chain per core and cannot use GPUs, so a cluster (PSC Bridges-2, the ECE
servers) or the home desktop (Ryzen 5 1600X, 1.5–2× slower per core) does not shorten a single fit; they only help for
many fits at once (RQ2) or as always-on machines.

**Light run (03:20–04:52, `rq1_light/`).** LTJMM converged (R-hat 1.015 over all parameters, 0 divergences, 67 min).
K = 2 by prediction strength; 166 fast / 236 slow; fast faster on 7/7 outcomes; men 69.9 % of fast vs 64.0 % of slow;
baseline AUC 0.676, follow-up AUC 0.721. By sex: stability gap +0.011 [−0.003, +0.025] → equal; baseline AUC gap −0.122
[−0.244, −0.000] and follow-up gap −0.106 [−0.224, +0.013] → inconclusive. Full tables, interpretation and limitations:
[`rq1_results.md`](rq1_results.md).

**Full run (05:06–09:42, `rq1/`).** LTJMM 4 × 25,000 converged (R-hat 1.018 over all parameters, 0 divergences,
269 min). K = 2; 158 fast / 244 slow (39 %); men 69.6 % vs 64.3 %; baseline AUC 0.685, follow-up 0.728; by sex the
stability gap is +0.012 (equal) and the AUC gaps −0.149 and −0.127 (inconclusive). Compared with the light fit: 8
patients moved, AUCs within 0.01, identical verdicts.

**Robustness runs on the cached light fit** (the cache is per output folder: copy `ltjmm.npz` into the new `--out`
folder first). `--search 24`: searched settings (lr 0.01) make K = 2 no better than random and pick K = 3, whose fastest
cluster (60 patients, 15 %, 73 % men, AUC 0.70 / 0.78) matches Hähnel's fast subtype in size and composition, at lower
stability (ARI 0.68). `--rf`: random forest 0.636 / 0.693, below logistic. Full tables and interpretation:
[`rq1_results.md`](rq1_results.md).

**Data use.** The counts above are aggregates. Whether such numbers may be pasted into an AI tool is still the open
question for the instructor (handoff, section 1); no patient-level file has left the data folder.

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
| `2843594` | Evaluation bugs 7, 9, 12 fixed (Maitreyee) |
| `b68b2bf` | Data, LTJMM, VaDER and evaluation matched to Hähnel (lightweight) |
| `7ca4836` | RQ1 pipeline rewritten; docs updated |
| `8746aa6` | Review fixes (cache fingerprint, R-hat over all parameters, exam ties, K selection) |

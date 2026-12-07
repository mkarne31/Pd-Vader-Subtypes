# Are Parkinson's progression subtypes equally reliable for women and men?

**CMU Generative AI for Biomedicine, Fall 2026** · Vikram Mani, Meilin Scott, Maitreyee Karne

📄 **[Final report](docs/report/final/)** · 📊 **[Results by research question](docs/status_by_rq.md)** · 🧪 **[Experiment log](docs/experiment_log.md)** · 📝 [Proposal](docs/proposal/)

## Overview

Parkinson's disease (PD) progresses at very different rates. [Hähnel et al. (2024)](https://doi.org/10.1038/s41531-024-00712-3)
found fast- and slow-progressing PD subtypes in the PPMI cohort by aligning patients on a latent disease timescale
(**LTJMM**, a Bayesian model in Stan) and clustering their trajectories with **VaDER**, a variational autoencoder with a
Gaussian-mixture latent prior. Their results are pooled over both sexes, and about two thirds of PPMI patients are men.

We re-implemented the pipeline and asked whether the subtypes work **equally well for women and men**:

| | Research question |
|---|---|
| **RQ1** | Can we reproduce the fast and slow subtypes of Hähnel et al. on PPMI? |
| **RQ2** | Are the subtypes equally reliable for women and men: stable, predictable from early visits, and useful for forecasting real decline in held-out patients? |
| **RQ3** | Do the subtypes differ in baseline biomarkers (CSF, plasma, α-synuclein SAA), and does that depend on sex? |
| **RQ4** | Do VaDER subtypes and clinical rule-based subtypes (Fereshtehnejad 2017) split women and men differently? |

We also tested **SVaDER**, a sex-conditioned VaDER with sex-balanced sampling.

![Pipeline](docs/report/figures/fig_pipeline.png)

## How we judged "equal"

"No significant difference" is not evidence that two groups are the same. So for every measure we computed the
**women-minus-men gap** with a patient-bootstrap 95 % interval and compared it with a margin of **±0.10**, fixed
before the first run:

- interval entirely inside ±0.10 → **equal**
- interval entirely outside 0 and past the margin → **different**
- anything else → **inconclusive** (not enough data to tell)

Prognosis was tested **leakage-free**: subtypes were fitted on training folds only (5-fold cross-fitting) and scored on
held-out patients' real later decline in MDS-UPDRS II+III.

## Two cohorts

| | Hähnel cohort | Expanded cohort |
|---|---|---|
| Who | PPMI de novo PD, enrolled 2010-2013, Hähnel et al.'s rules | same rules, enrolled 2010-2026 (adds PPMI 2.0), genetic-cohort enrollees excluded |
| Patients | 402 (Hähnel et al.: 409) | 1,055 |
| Women | 135 | 358 |

Simulations showed that 135 women were too few to settle RQ2, so we built the expanded cohort with 2.6 times as many women
and repeated every analysis.

## Main findings

| | Hähnel cohort | Expanded cohort |
|---|---|---|
| **RQ1** reproduction | 5 of 6 pre-set criteria met; fast subtype 39 % (Hähnel 18 %) | fast subtype 30 %, 72.1 % men (Hähnel 73.0 %) |
| **RQ2** stability | equal | equal |
| **RQ2** prediction, baseline + year 1 | inconclusive | **equal** (gap −0.008 [−0.083, +0.061]) |
| **RQ2** prediction, baseline only | inconclusive (gap −0.15) | inconclusive (gap −0.05) |
| **RQ2** prognosis, held-out patients | baseline subtype adds little (AUC 0.55); predicting decline directly is better | baseline subtype adds little (AUC 0.52); predicting decline directly is better, in both sexes |
| **RQ3** biomarkers | higher plasma p-tau217 in fast (q = 0.012); SAA same direction, not significant | fast less often SAA-positive (OR 0.31, q < 0.001), higher p-tau217; **no sex interaction** |
| **RQ4** VaDER vs rules | both tilt toward men by about the same amount | women less often in VaDER's fast subtype; difference between schemes not significant |
| **SVaDER** | no change to the subtypes | no change; the apparent benefit of sex-balanced sampling disappears |

![Women-minus-men gaps in both cohorts](docs/report/figures/fig_gaps_two_cohorts.png)

**In short:** the published subtypes largely reproduce, and with enough women they are equally stable and equally
predictable for both sexes. But the baseline subtype adds little to forecasting real decline, and sex conditioning is
not needed. Fast progression has a biomarker signature (less α-synuclein SAA positivity, higher p-tau217) that is the
same in women and men.

## Repository layout

```
src/data/        PPMI loading, cohort rules (Hähnel and expanded), file/column config (ppmi_config.py)
src/ltjmm/       LTJMM disease-timescale alignment (Stan model, run via CmdStanPy)
src/model/       VaDER in PyTorch, published hyperparameters, optional random search
src/eval/        label matching, consensus, prediction strength, bootstrap + margin, cross-fitting
src/pipelines/   one script per analysis (RQ1-RQ4, SVaDER, GMM baseline, generative quality, power simulations)
scripts/         CmdStan setup; run_remaining_analyses.sh
tests/           pytest suite (synthetic data only)
docs/            report, proposal, experiment log, status by RQ, simulations
```

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
bash scripts/setup_cmdstan.sh          # one time, ~10 min
python -m pytest                       # ~2-3 min
```

Access to PPMI data requires an approved application at [ppmi-info.org](https://www.ppmi-info.org/). Put the CSVs in a
folder **outside** the repo and run everything in your own terminal:

```bash
export PPMI_DATA_DIR=~/PPMI/data
export PPMI_RESULTS_DIR=~/PPMI/results

python -m src.data.check_data                                  # finds every file and column, prints cohort counts
python -m src.pipelines.rq1_reproduce --ltjmm light            # RQ1 + by-sex stability and prediction, ~2-3 h
python -m src.pipelines.rq2_prognosis --parallel 2             # leakage-free prognosis, ~3.5 h
python -m src.pipelines.rq3_biomarkers                         # biomarkers, minutes
python -m src.pipelines.rq4_rule_based                         # rule-based subtypes, ~1 min
python -m src.pipelines.sexvader                               # SVaDER variants
```

**Expanded cohort:** put `PPMI_COHORT=expanded` in front of a command (needs a download that includes PPMI 2.0
visits). `rq1_reproduce` then writes to `rq1_light_expanded`; for the other scripts pass `--out` so the results go to
their own folder, and point RQ3 and RQ4 at the expanded subtypes (`--subtypes` / `--vader`). For example:

```bash
PPMI_COHORT=expanded python -m src.pipelines.rq1_reproduce --ltjmm light                    # ~10 h
PPMI_COHORT=expanded python -m src.pipelines.rq4_rule_based \
    --vader $PPMI_RESULTS_DIR/rq1_light_expanded/subtypes.csv --out $PPMI_RESULTS_DIR/rq4_expanded
```

The expanded prognosis run (`rq2_prognosis --ltjmm fast`) takes about 20 h on an 8-core laptop.

Every option, output file and run time: [`src/pipelines/README.md`](src/pipelines/README.md).
Setting up from scratch: [`docs/handoff.md`](docs/handoff.md).

<details>
<summary><b>How our reproduction differs from Hähnel et al.</b></summary>

- Their published PPMI hyperparameters (K = 2, learning rate 1e-4, batch 16, hidden layers [64, 1]) instead of their
  360-setting × 20-repeat search.
- Logistic regression (optional random forest) instead of logistic + random forest + XGBoost.
- A PyTorch VaDER (standard LSTM) instead of their TensorFlow peephole LSTM.
- 200 permutations and 10 repeats for prediction strength, instead of 1000 and 20.
- Full LTJMM: 4 chains × 25,000 iterations (`--ltjmm hahnel`, the default); light: 4 × 5,000.

More in [`docs/progress_report.md`](docs/progress_report.md) and the final report.
</details>

## ⚠️ Data rule

PPMI data must never be committed, pushed or uploaded anywhere (PPMI Data Use Agreement).

- Data and all results stay **outside the repo**, in `$PPMI_DATA_DIR` and `$PPMI_RESULTS_DIR`. The scripts refuse folders inside the repo.
- AI tools are used only on code and synthetic data. Never open PPMI files or patient-level outputs (`subtypes.csv`,
  `ltjmm.npz`, `stan_csv/`, model weights) with them.
- Only aggregate results (counts, percentages, AUCs) appear in this repo; cells below 5 are suppressed.

## Acknowledgements

Data used in this project were obtained from the Parkinson's Progression Markers Initiative (PPMI) database
([www.ppmi-info.org/access-data-specimens/download-data](https://www.ppmi-info.org/access-data-specimens/download-data)).
The LTJMM Stan model comes from the `ltjmm` R package. VaDER is from de Jong et al. (2019).

## Team

Carnegie Mellon University.

- **Vikram Mani**: wrote most of the code, including the data pipeline and the LTJMM and VaDER implementations.
- **Meilin Scott**: designed the poster and drafted the report.
- **Maitreyee Karne**: ran most of the code and analyses, including the LTJMM and VaDER runs and all follow-up experiments; wrote the final report and maintained the repository.

More detail is in the Team Member Contributions section of the [final report](docs/report/final/).

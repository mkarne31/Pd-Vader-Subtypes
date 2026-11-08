# Detectable-gap simulation (synthetic data only)

*8 November 2026. Code: `src/eval/power.py`, `src/pipelines/sim_detectable_gap.py`. Figure:
`docs/report/figures/fig_detectable_gap.png`. No PPMI data was used.*

**Question.** With the RQ1 group sizes, which women-minus-men gaps in the baseline AUC can our pre-set rule
(95 % patient bootstrap stratified by sex, ±0.10 margin) call "different" or "equal"?

**Setup.** 135 women (48 fast) and 267 men (110 fast), as in the full fit. Men's AUC 0.72 (observed 0.723). For each
sex, classifier scores come from a binormal model (non-fast ~ N(0, 1), fast ~ N(d, 1), AUC = Φ(d/√2)). Each simulated
cohort goes through the same bootstrap and verdict rule as the real analysis (`src/eval/bootstrap.verdict`). 400
cohorts per setting, 1,000 resamples each.

**Caveat.** The simulation leaves out the noise of fitting the classifier inside cross-validation, so real intervals
are at least this wide (the observed full-fit half-width was about 0.12 against 0.11 here). The results are a best case.

## Verdicts by true gap (women minus men)

|   true_gap |   auc_women |   different_% |   inconclusive_% |   equal_% |   excludes_0_% |   mean_half_width |
|-----------:|------------:|--------------:|-----------------:|----------:|---------------:|------------------:|
|       0    |        0.72 |          0    |            99.5  |       0.5 |           6.25 |             0.108 |
|      -0.05 |        0.67 |          0.75 |            99.25 |       0   |          10.5  |             0.113 |
|      -0.1  |        0.62 |          3.25 |            96.75 |       0   |          36.75 |             0.116 |
|      -0.15 |        0.57 |         13    |            87    |       0   |          68    |             0.118 |
|      -0.2  |        0.52 |         39.25 |            60.75 |       0   |          90    |             0.118 |
|      -0.25 |        0.47 |         68.75 |            31.25 |       0   |          99    |             0.119 |
|      -0.3  |        0.42 |         94    |             6    |       0   |         100    |             0.118 |

## Interval half-width by number of women (true gap 0, men fixed)

|   women_factor |   n_women |   n_fast_women |   mean_half_width |   equal_% |
|---------------:|----------:|---------------:|------------------:|----------:|
|            1   |       135 |             48 |             0.108 |      0.25 |
|            1.5 |       202 |             72 |             0.095 |      6.75 |
|            2   |       270 |             96 |             0.088 |     15.75 |
|            3   |       405 |            144 |             0.08  |     41.5  |
|            4   |       540 |            192 |             0.076 |     49.5  |
|            6   |       810 |            288 |             0.071 |     59.5  |

## What it means

1. **"Inconclusive" was the expected outcome.** With 135 women the interval half-width is about 0.11 even when there is
   no gap, wider than the 0.10 margin, so "equal" is essentially impossible (0.5 % of cohorts) whatever the truth.
2. **Only large gaps can be called "different".** A true gap of −0.15 (our observed full-fit gap was −0.149) is called
   "different" in only 13 % of cohorts; reaching a 50 % chance needs a gap of about −0.22, and 90 % about −0.30.
3. **The interval often excludes 0.** At a true gap of −0.15, 68 % of cohorts have an interval that excludes 0, which
   matches what we saw (five of eight real intervals excluded 0). Excluding 0 is weaker than the pre-set "different".
4. **More women alone has diminishing returns.** 1.5 times as many women brings the half-width under 0.10 (0.095), as
   the midterm estimated. But with the 267 men fixed, even six times as many women only reaches about 0.07, because
   the men's uncertainty becomes the limit. The midterm's "about six times as many women for 0.05" assumed both groups
   grow; with only women added, 0.05 is out of reach.

## Reproduce

    python -m src.pipelines.sim_detectable_gap            # about 3 minutes
    python -m src.pipelines.sim_detectable_gap --quick    # about 20 seconds

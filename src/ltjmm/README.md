# LTJMM
`ltjmm_mvnorm_ranef.stan` is the model from the `ltjmm` R package (Donohue & Li, GPL >= 3) that Hahnel et al. used,
with output-size changes only (see the file header). `ltjmm.py` prepares the data as in their code (theoretical-range
normalisation, MoCA inverted, time since diagnosis and age at diagnosis divided by 10 and not centred, sex as covariate,
seed 1), runs it with CmdStanPy, and turns the fit into the VaDER input (`latent_time_scores`: predictions at latent
times -10, 0, +10 years, minus each patient's value at -10 years, divided by the SD at -10 years).
- Default MCMC: 4 chains x 25,000 iterations (Hahnel), about 7.5 h. `LIGHT_MCMC`: 4 x 5,000, about 1.5 h. R-hat < 1.05 is checked.
- `data_hash` and `matches()` tell whether a cached fit fits the current data and MCMC settings.
- The `reference="baseline"` option was removed.

Install CmdStan once with `bash scripts/setup_cmdstan.sh`.

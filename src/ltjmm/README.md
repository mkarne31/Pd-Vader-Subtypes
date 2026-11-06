# LTJMM
`ltjmm_mvnorm_ranef.stan` is the model from the `ltjmm` R package (Donohue & Li, GPL >= 3) that Hahnel et al. used,
with output-size changes only (see the file header). `ltjmm.py` prepares the data as in their code (theoretical-range
normalisation, MoCA inverted, time since diagnosis and age at diagnosis divided by 10 and not centred, sex as covariate,
seed 1), runs it with CmdStanPy, and turns the fit into the VaDER input (`latent_time_scores`: predictions at latent
times -10, 0, +10 years, minus each patient's value at -10 years, divided by the SD at -10 years).
- Default MCMC: 4 chains x 25,000 iterations (Hahnel), about 7.5 h. `LIGHT_MCMC`: 4 x 5,000, about 1.5 h. R-hat < 1.05 is checked for all parameters: the population parameters and the per-patient time shifts, intercepts and slopes. `summary.json` reports `rhat_max_population` and `rhat_max_all`; `rhat_ok` uses the maximum over all.
- Outcome order in Stan is Hähnel's alphabetical order (moca, pigd, scopa, updrs1, updrs2, updrs3, updrs4), because the `ltjmm` R package numbers outcomes alphabetically and the sum-to-zero intercept constraint falls on the last one (UPDRS IV). Plots and tables take the order from the LTJMM result.
- Thinning: `thin = 50` for the Hähnel run (1,000 draws kept of 50,000), `thin = 10` for `LIGHT_MCMC`. Thinning changes output size only.
- Stan's CSV draws go to `$PPMI_RESULTS_DIR/<run>/stan_csv/` (patient level: never share).
- `data_hash` is a hash of the actual Stan input arrays, the outcomes and the Stan file text. `matches()` checks this data fingerprint only. The pipeline compares the MCMC settings (chains, warm-up, sampling, thinning) and the seed.
- The `reference="baseline"` option was removed.

Install CmdStan once with `bash scripts/setup_cmdstan.sh`.

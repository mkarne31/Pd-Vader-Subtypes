# LTJMM
`ltjmm_mvnorm_ranef.stan` is the model from the `ltjmm` R package (Donohue & Li, GPL >= 3) that Hahnel et al. used,
with output-size changes only (see the file header). `ltjmm.py` prepares the data exactly as the paper describes
(theoretical-range normalisation, MoCA inverted, time since diagnosis, age at diagnosis and sex as covariates), runs it
with CmdStanPy, and turns the fit into VaDER inputs (`progression_scores`). Install CmdStan once with
`bash scripts/setup_cmdstan.sh`.

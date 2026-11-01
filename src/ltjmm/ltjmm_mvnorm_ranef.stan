// Latent time joint mixed-effects model (LTJMM) with multivariate normal random effects.
//
// Model, priors and likelihood are copied from the R package ltjmm by Michael C. Donohue and
// Dan Li, file src/stan/ltjmm_mvnorm_ranef.stan, https://github.com/atri-biostats/ltjmm
// (commit 750af0b), licensed GPL (>= 3). Hahnel et al. 2024 fit their LTJMM with this package.
//
// Changes, for output size only (the posterior is unchanged):
//   - the linear predictor `mu` and the random-effect matrices are local variables of the model
//     block instead of transformed parameters, so they are not written for every draw;
//   - `delta`, `alpha0` and `alpha1` are recomputed in generated quantities from the same draws;
//   - the pointwise `log_lik` vector is dropped.
//
// y[n] = X[n] . beta[outcome] + gamma[outcome] * (t[n] + delta[subject])
//        + alpha0[subject, outcome] + alpha1[subject, outcome] * t[n] + noise
functions {
  // returns [alpha0 | alpha1] as an N_sub x (2 * N_out) matrix; intercepts sum to zero per subject
  matrix random_effects(matrix z_alpha, vector sigma_diag, matrix Lcorr, int N_sub, int N_out) {
    matrix[N_sub, 2 * N_out - 1] alpha = (diag_pre_multiply(sigma_diag, Lcorr) * z_alpha)';
    matrix[N_sub, 2 * N_out] out;
    for (s in 1:N_sub) {
      for (j in 1:(N_out - 1))
        out[s, j] = alpha[s, j];
      out[s, N_out] = -sum(alpha[s, 1:(N_out - 1)]);
      for (j in 1:N_out)
        out[s, N_out + j] = alpha[s, N_out - 1 + j];
    }
    return out;
  }
}

data {
  int<lower=1> N_obs;                 // Number of observations
  int<lower=1> N_sub;                 // Number of subjects
  int<lower=2> N_out;                 // Number of outcomes

  int<lower=1> N_X;
  matrix[N_obs, N_X] X;               // Fixed effects

  vector[N_obs] y;                    // Outcome
  vector[N_obs] obs_time;             // Observation times (should be centered)

  array[N_obs] int<lower=1, upper=N_out> outcome;
  array[N_obs] int<lower=1, upper=N_sub> subject;
}

parameters {
  // Fixed effects
  matrix[N_out, N_X] beta;
  vector<lower=0>[N_out] gamma;
  vector<lower=0>[N_out] sigma_y;

  // Global time-shift random effect (non-centered)
  vector[N_sub] delta_raw;
  real<lower=0> sigma_delta;

  // Multivariate random effects: (N_out - 1) intercepts + N_out slopes
  cholesky_factor_corr[2 * N_out - 1] Lcorr;
  vector<lower=0>[2 * N_out - 1] sigma_diag;
  matrix[2 * N_out - 1, N_sub] z_alpha;
}

model {
  matrix[N_sub, 2 * N_out] re = random_effects(z_alpha, sigma_diag, Lcorr, N_sub, N_out);
  vector[N_sub] delta = sigma_delta * delta_raw;
  vector[N_obs] mu;

  for (n in 1:N_obs) {
    int j = outcome[n];
    int s = subject[n];
    mu[n] =
      dot_product(X[n], beta[j]) +
      gamma[j] * (obs_time[n] + delta[s]) +
      re[s, j] +
      re[s, N_out + j] * obs_time[n];
  }

  // Priors
  to_vector(beta) ~ normal(0, 10);
  gamma ~ normal(0, 1);

  delta_raw ~ normal(0, 1);
  sigma_delta ~ normal(0, 1);

  to_vector(z_alpha) ~ normal(0, 1);
  Lcorr ~ lkj_corr_cholesky(2);
  sigma_diag ~ normal(0, 1);

  sigma_y ~ normal(0, 1);

  // Likelihood (vectorized)
  y ~ normal(mu, sigma_y[outcome]);
}

generated quantities {
  vector[N_sub] delta = sigma_delta * delta_raw;
  matrix[N_sub, N_out] alpha0;
  matrix[N_sub, N_out] alpha1;
  matrix[2 * N_out - 1, 2 * N_out - 1] Sigma =
    quad_form_diag(multiply_lower_tri_self_transpose(Lcorr), sigma_diag);
  {
    matrix[N_sub, 2 * N_out] re = random_effects(z_alpha, sigma_diag, Lcorr, N_sub, N_out);
    alpha0 = re[, 1:N_out];
    alpha1 = re[, (N_out + 1):(2 * N_out)];
  }
}

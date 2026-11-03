"""LTJMM step of the Hahnel et al. 2024 pipeline, run from Python with CmdStanPy.

What Hahnel et al. did (Methods, "Latent time joint mixed-effects model"):
  - outcomes UPDRS I-IV, PIGD, MoCA, SCOPA-AUT, min-max normalised on their theoretical ranges,
    MoCA inverted so every outcome rises with disease
  - time = time since diagnosis; one time shift per patient shared across outcomes
  - age at diagnosis and sex as covariates; random intercepts and slopes per patient and outcome
  - MCMC with 4 chains, 25,000 iterations, 12,500 warm-up; R-hat below 1.05
  - VaDER input ("progression scores"): predicted outcome minus the predicted outcome at t = 0,
    divided by the SD across patients of the predicted outcome at t = 0

Our reading of "t = 0" is time since diagnosis = 0 (`reference="diagnosis"`). Because the model is
linear in time, the score is then each patient's slope times their time since diagnosis.
`reference="baseline"` (the patient's first visit) is available as a sensitivity analysis.

CmdStan must be installed once: see scripts/setup_cmdstan.sh.
"""
from dataclasses import dataclass, field
from pathlib import Path
import shutil

import numpy as np
import pandas as pd

STAN_FILE = Path(__file__).with_name("ltjmm_mvnorm_ranef.stan")
REPO_ROOT = Path(__file__).resolve().parents[2]

OUTCOMES = ["updrs1", "updrs2", "updrs3", "updrs4", "pigd", "moca", "scopa"]
THEORETICAL_RANGE = {
    "updrs1": (0, 52), "updrs2": (0, 52), "updrs3": (0, 132), "updrs4": (0, 24),
    "pigd": (0, 4), "moca": (0, 30), "scopa": (0, 69),
}
INVERTED = {"moca"}

# Hahnel et al. settings. 12,500 sampling draws per chain are thinned to keep output files small.
HAHNEL_MCMC = dict(chains=4, iter_warmup=12500, iter_sampling=12500, thin=50)


def normalize(values, outcome):
    """Min-max normalise on the theoretical range; invert outcomes where higher is better."""
    lo, hi = THEORETICAL_RANGE[outcome]
    y = (np.asarray(values, dtype=float) - lo) / (hi - lo)
    return 1.0 - y if outcome in INVERTED else y


@dataclass
class StanInput:
    data: dict
    subjects: np.ndarray          # PATNO for subject index 1..N_sub
    outcomes: list
    time_center: float
    age_mean: float
    age_sd: float
    X_sub: np.ndarray             # covariates per subject (N_sub, 3), same order as `subjects`
    covariates: list = field(default_factory=lambda: ["intercept", "age_dx", "female"])


def build_stan_input(long, patients, outcomes=OUTCOMES):
    """long: rows (PATNO, outcome, value, years_since_dx); patients: PATNO-indexed with age_dx, female."""
    long = long[long["outcome"].isin(outcomes)].dropna(subset=["value", "years_since_dx"]).copy()
    subjects = np.array(sorted(long["PATNO"].unique()))
    sub_index = {p: i + 1 for i, p in enumerate(subjects)}
    out_index = {o: j + 1 for j, o in enumerate(outcomes)}
    present = [o for o in outcomes if (long["outcome"] == o).any()]
    if len(present) < len(outcomes):
        raise ValueError(f"no observations for outcomes: {sorted(set(outcomes) - set(present))}")

    pat = patients.loc[subjects]
    age_mean, age_sd = float(pat["age_dx"].mean()), float(pat["age_dx"].std(ddof=0) or 1.0)
    cov = pd.DataFrame({
        "intercept": 1.0,
        "age_dx": (pat["age_dx"] - age_mean) / age_sd,
        "female": pat["female"].astype(float),
    }, index=subjects)
    if cov.isna().any().any():
        raise ValueError("age_dx or female is missing for some patients")

    time_center = float(long["years_since_dx"].mean())
    y = np.empty(len(long))
    for o in outcomes:
        sel = (long["outcome"] == o).to_numpy()
        y[sel] = normalize(long.loc[sel, "value"], o)
    data = {
        "N_obs": int(len(long)),
        "N_sub": int(len(subjects)),
        "N_out": int(len(outcomes)),
        "N_X": 3,
        "X": cov.loc[long["PATNO"]].to_numpy(),
        "y": y,
        "obs_time": (long["years_since_dx"] - time_center).to_numpy(dtype=float),
        "outcome": long["outcome"].map(out_index).to_numpy(dtype=int),
        "subject": long["PATNO"].map(sub_index).to_numpy(dtype=int),
    }
    return StanInput(data, subjects, list(outcomes), time_center, age_mean, age_sd, cov.to_numpy())


@dataclass
class LTJMMResult:
    """Posterior means of what VaDER needs, per patient (rows) and outcome (columns), in normalised units."""
    subjects: np.ndarray
    outcomes: list
    slope: np.ndarray        # change per year: gamma + alpha1
    level_dx: np.ndarray     # predicted value at time since diagnosis = 0
    delta: np.ndarray        # time shift (years) on the common disease timescale
    diagnostics: dict

    def save(self, path):
        np.savez(path, subjects=self.subjects, outcomes=np.array(self.outcomes), slope=self.slope,
                 level_dx=self.level_dx, delta=self.delta, diagnostics=np.array([self.diagnostics], dtype=object))

    @classmethod
    def load(cls, path):
        z = np.load(path, allow_pickle=True)
        return cls(z["subjects"], list(z["outcomes"]), z["slope"], z["level_dx"], z["delta"],
                   z["diagnostics"][0])

    def predict(self, years_since_dx):
        """Predicted (normalised) outcomes at the given times: (N, T) -> (N, T, D)."""
        t = np.asarray(years_since_dx, dtype=float)[:, :, None]
        return self.level_dx[:, None, :] + self.slope[:, None, :] * t


def summarize_draws(beta, gamma, delta, alpha0, alpha1, X_sub, time_center):
    """Posterior means of slope and level at diagnosis from draws.

    beta (S, D, P), gamma (S, D), delta (S, N), alpha0/alpha1 (S, N, D), X_sub (N, P).
    With centred time u = t - c, the prediction at t is
        X beta + gamma (u + delta) + alpha0 + alpha1 u,
    so at t = 0 (u = -c) the level is X beta + gamma (delta - c) + alpha0 - alpha1 c.
    """
    xb = np.einsum("np,sdp->snd", X_sub, beta)
    slope = gamma[:, None, :] + alpha1
    level = xb + gamma[:, None, :] * (delta[:, :, None] - time_center) + alpha0 - alpha1 * time_center
    return slope.mean(0), level.mean(0), delta.mean(0)


def fit(long, patients, outcomes=None, chains=4, iter_warmup=12500, iter_sampling=12500, thin=50, seed=0,
        build_dir=None, output_dir=None, show_progress=False, rhat_threshold=1.05):
    """Fit LTJMM and return an LTJMMResult. Pass only TRAINING patients when used inside cross-fitting."""
    try:
        import cmdstanpy
    except ImportError as e:
        raise ImportError("pip install cmdstanpy, then run scripts/setup_cmdstan.sh") from e

    inp = build_stan_input(long, patients, outcomes or OUTCOMES)
    build_dir = Path(build_dir or REPO_ROOT / "build" / "stan")   # compiled model only, no data
    build_dir.mkdir(parents=True, exist_ok=True)
    stan_copy = build_dir / STAN_FILE.name
    if not stan_copy.exists() or stan_copy.read_text() != STAN_FILE.read_text():
        shutil.copy(STAN_FILE, stan_copy)
    model = cmdstanpy.CmdStanModel(stan_file=str(stan_copy))
    run = model.sample(data=inp.data, chains=chains, parallel_chains=chains, iter_warmup=iter_warmup,
                       iter_sampling=iter_sampling, thin=thin, seed=seed, output_dir=output_dir,
                       show_progress=show_progress)

    summ = run.summary()
    key = summ.index.str.match(r"^(beta|gamma|sigma_y|sigma_delta|sigma_diag)(\[|$)")
    rhat_col = next(c for c in summ.columns if c.lower().replace("_", "") == "rhat")
    rhat_max = float(summ.loc[key, rhat_col].max())
    slope, level, delta = summarize_draws(
        run.stan_variable("beta"), run.stan_variable("gamma"), run.stan_variable("delta"),
        run.stan_variable("alpha0"), run.stan_variable("alpha1"), inp.X_sub, inp.time_center)
    diagnostics = {"rhat_max_population": rhat_max, "rhat_ok": rhat_max < rhat_threshold,
                   "chains": chains, "iter_warmup": iter_warmup, "iter_sampling": iter_sampling,
                   "thin": thin, "n_obs": inp.data["N_obs"], "n_patients": inp.data["N_sub"]}
    if not diagnostics["rhat_ok"]:
        print(f"WARNING: LTJMM max R-hat {rhat_max:.3f} >= {rhat_threshold}; run longer before trusting it")
    return LTJMMResult(inp.subjects, inp.outcomes, slope, level, delta, diagnostics)


def progression_scores(result, years_since_dx, visit_mask, reference="diagnosis", sd=None):
    """VaDER inputs from an LTJMM fit.

    years_since_dx: (N, T) time of each grid visit (NaN where the visit is missing), rows in
    result.subjects order. visit_mask: (N, T) 1 if the patient attended that grid visit.
    sd: reference SD per outcome; pass the training-patient SD when scoring other patients.
    Returns X (N, T, D), M (N, T, D), sd (D,).
    """
    t = np.asarray(years_since_dx, dtype=float)
    pred = result.predict(np.nan_to_num(t))
    if reference == "diagnosis":
        ref = result.level_dx
    elif reference == "baseline":
        ref = pred[:, 0, :]
    else:
        raise ValueError("reference must be 'diagnosis' or 'baseline'")
    if sd is None:
        sd = ref.std(axis=0, ddof=1)
    sd = np.where(np.asarray(sd) > 0, sd, 1.0)
    X = (pred - ref[:, None, :]) / sd[None, None, :]
    M = np.repeat((np.asarray(visit_mask) > 0)[:, :, None], X.shape[2], axis=2).astype(float)
    M[np.isnan(t)] = 0.0
    X[M == 0] = np.nan
    return X, M, sd

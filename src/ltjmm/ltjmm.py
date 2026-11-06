"""LTJMM step of the Hahnel et al. 2024 pipeline, run from Python with CmdStanPy.

What Hahnel et al. did (Methods, "Latent time joint mixed-effects model"), as seen in their R code:
  - outcomes UPDRS I-IV, PIGD, MoCA, SCOPA-AUT, min-max normalised on their theoretical ranges,
    MoCA inverted so every outcome rises with disease
  - time since diagnosis and age at diagnosis are divided by 10 (decades) and NOT centred or z-scored
  - one time shift per patient shared across outcomes; sex as covariate; random intercepts and
    slopes per patient and outcome
  - MCMC with 4 chains, 25,000 iterations (12,500 warm-up), seed 1; R-hat below 1.05
  - VaDER input ("outcome progression scores"): LTJMM predictions at latent times -10, 0, +10 years
    on the common timescale, minus each patient's prediction at the earliest latent time, divided
    by the SD across patients at that earliest time (see `latent_time_scores`).

Inside Stan everything is in decades (time_scale = 10); the result object is converted back to
years: slope per year, level at diagnosis, and delta in years.

CmdStan must be installed once: see scripts/setup_cmdstan.sh.
"""
from dataclasses import dataclass, field
from pathlib import Path
import hashlib
import shutil
import time

import numpy as np
import pandas as pd

from src.paths import outside_repo

STAN_FILE = Path(__file__).with_name("ltjmm_mvnorm_ranef.stan")
REPO_ROOT = Path(__file__).resolve().parents[2]

# Stan outcome order = Hahnel's. The ltjmm R package numbers outcomes alphabetically (as.factor), and the
# model's sum-to-zero-constrained intercept is the last outcome, which is therefore UPDRS IV in their fit
# (SCOPA with our former order). THEORETICAL_RANGE / INVERTED are keyed by name, so nothing else depends on it.
OUTCOMES = ["moca", "pigd", "scopa", "updrs1", "updrs2", "updrs3", "updrs4"]
THEORETICAL_RANGE = {
    "updrs1": (0, 52), "updrs2": (0, 52), "updrs3": (0, 132), "updrs4": (0, 24),
    "pigd": (0, 4), "moca": (0, 30), "scopa": (0, 69),
}
INVERTED = {"moca"}
TIME_SCALE = 10.0   # Stan works in decades

# Hahnel et al. ran 4 chains x 12,500 post-warm-up draws (they thinned by 5). Thinning here (50) only
# reduces the size of the output files; it does not change the sampler or the posterior means much.
HAHNEL_MCMC = dict(chains=4, iter_warmup=12500, iter_sampling=12500, thin=50)
# About 1/5 of Hahnel's run, for a same-day result; the R-hat < 1.05 check decides if it is good enough.
LIGHT_MCMC = dict(chains=4, iter_warmup=2500, iter_sampling=2500, thin=10)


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
    X_sub: np.ndarray             # covariates per subject (N_sub, 3), same order as `subjects`
    data_hash: str = ""
    time_scale: float = TIME_SCALE
    covariates: list = field(default_factory=lambda: ["intercept", "age_dx", "female"])


def _data_hash(data, outcomes, subjects):
    """sha1 over the actual Stan input (so a change of THEORETICAL_RANGE / INVERTED / TIME_SCALE changes it),
    the outcome list and the Stan program. Arrays are rounded and in subject-sorted order. No seed."""
    order = np.lexsort((np.round(data["y"], 6), np.round(data["obs_time"], 6), data["outcome"], data["subject"]))
    h = hashlib.sha1()
    h.update(("|".join(outcomes) + "\n").encode())
    h.update(np.asarray(subjects, dtype=np.int64).tobytes())
    for name, dec in (("subject", None), ("outcome", None), ("obs_time", 6), ("y", 6)):
        a = np.asarray(data[name])[order]
        a = a.astype(np.int64) if dec is None else np.round(a.astype(float), dec) + 0.0
        h.update(name.encode() + a.tobytes())
    X = np.round(np.asarray(data["X"], dtype=float)[order], 6) + 0.0
    h.update(b"X" + X.tobytes())
    h.update(STAN_FILE.read_text().encode())
    return h.hexdigest()


def build_stan_input(long, patients, outcomes=OUTCOMES):
    """long: rows (PATNO, outcome, value, years_since_dx); patients: PATNO-indexed with age_dx, female.

    As in Hahnel: time since diagnosis and age at diagnosis are divided by 10, not centred.
    """
    long = long[long["outcome"].isin(outcomes)].dropna(subset=["value", "years_since_dx"]).copy()
    subjects = np.array(sorted(long["PATNO"].unique()))
    sub_index = {p: i + 1 for i, p in enumerate(subjects)}
    out_index = {o: j + 1 for j, o in enumerate(outcomes)}
    present = [o for o in outcomes if (long["outcome"] == o).any()]
    if len(present) < len(outcomes):
        raise ValueError(f"no observations for outcomes: {sorted(set(outcomes) - set(present))}")

    pat = patients.loc[subjects]
    cov = pd.DataFrame({
        "intercept": 1.0,
        "age_dx": pat["age_dx"] / TIME_SCALE,
        "female": pat["female"].astype(float),
    }, index=subjects)
    if cov.isna().any().any():
        raise ValueError("age_dx or female is missing for some patients")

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
        "obs_time": (long["years_since_dx"] / TIME_SCALE).to_numpy(dtype=float),
        "outcome": long["outcome"].map(out_index).to_numpy(dtype=int),
        "subject": long["PATNO"].map(sub_index).to_numpy(dtype=int),
    }
    return StanInput(data, subjects, list(outcomes), cov.to_numpy(),
                     data_hash=_data_hash(data, list(outcomes), subjects))


@dataclass
class LTJMMResult:
    """Posterior means of what VaDER needs, per patient (rows) and outcome (columns), in normalised units."""
    subjects: np.ndarray
    outcomes: list
    slope: np.ndarray        # change per YEAR: (gamma + alpha1) / 10
    level_dx: np.ndarray     # predicted value at time since diagnosis = 0
    delta: np.ndarray        # time shift in YEARS on the common disease timescale (>0: further along
                             # the common timescale than time since diagnosis suggests)
    diagnostics: dict
    data_hash: str = ""      # sha1 of the LTJMM input, see build_stan_input

    def save(self, path):
        np.savez(path, subjects=self.subjects, outcomes=np.array(self.outcomes), slope=self.slope,
                 level_dx=self.level_dx, delta=self.delta, data_hash=np.array(self.data_hash),
                 diagnostics=np.array([self.diagnostics], dtype=object))

    @classmethod
    def load(cls, path):
        z = np.load(path, allow_pickle=True)
        h = str(z["data_hash"]) if "data_hash" in z.files else ""
        return cls(z["subjects"], list(z["outcomes"]), z["slope"], z["level_dx"], z["delta"],
                   z["diagnostics"][0], h)

    def matches(self, long, patients, outcomes=None):
        """True if this fit was made from exactly this input (same hash)."""
        if not self.data_hash:
            return False
        try:
            inp = build_stan_input(long, patients, list(outcomes or self.outcomes))
        except (ValueError, KeyError):
            return False
        return inp.data_hash == self.data_hash

    def predict(self, years_since_dx):
        """Predicted (normalised) outcomes at the given times: (N, T) -> (N, T, D)."""
        t = np.asarray(years_since_dx, dtype=float)[:, :, None]
        return self.level_dx[:, None, :] + self.slope[:, None, :] * t


def summarize_draws(beta, gamma, delta, alpha0, alpha1, X_sub, time_scale=TIME_SCALE):
    """Posterior means of slope (per year), level at diagnosis and delta (years) from Stan draws.

    beta (S, D, P), gamma (S, D), delta (S, N), alpha0/alpha1 (S, N, D), X_sub (N, P); Stan time t is in
    units of `time_scale` years. The model is X beta + gamma (t + delta) + alpha0 + alpha1 t, so at
    t = 0 the level is X beta + gamma delta + alpha0, and the slope per year is (gamma + alpha1) / time_scale.
    """
    xb = np.einsum("np,sdp->snd", X_sub, beta)
    slope = (gamma[:, None, :] + alpha1) / time_scale
    level = xb + gamma[:, None, :] * delta[:, :, None] + alpha0
    return slope.mean(0), level.mean(0), delta.mean(0) * time_scale


def fit(long, patients, outcomes=None, chains=4, iter_warmup=12500, iter_sampling=12500, thin=50, seed=1,
        build_dir=None, output_dir=None, show_progress=False, rhat_threshold=1.05):
    """Fit LTJMM and return an LTJMMResult. Pass only TRAINING patients when used inside cross-fitting."""
    try:
        import cmdstanpy
    except ImportError as e:
        raise ImportError("pip install cmdstanpy, then run scripts/setup_cmdstan.sh") from e

    t0 = time.time()
    inp = build_stan_input(long, patients, outcomes or OUTCOMES)
    default_build = REPO_ROOT / "build" / "stan"
    if output_dir is not None:          # per-patient draws: must not land in the repo
        output_dir = outside_repo(output_dir, "Stan output folder")
    if build_dir is not None and Path(build_dir).absolute() != default_build:
        outside_repo(build_dir, "Stan build folder")
    build_dir = Path(build_dir or default_build)                  # compiled model only, no data
    build_dir.mkdir(parents=True, exist_ok=True)
    stan_copy = build_dir / STAN_FILE.name
    if not stan_copy.exists() or stan_copy.read_text() != STAN_FILE.read_text():
        shutil.copy(STAN_FILE, stan_copy)
    model = cmdstanpy.CmdStanModel(stan_file=str(stan_copy))
    run = model.sample(data=inp.data, chains=chains, parallel_chains=chains, iter_warmup=iter_warmup,
                       iter_sampling=iter_sampling, thin=thin, seed=seed, output_dir=str(output_dir) if output_dir is not None else None,
                       show_progress=show_progress)

    summ = run.summary()
    key = summ.index.str.match(r"^(beta|gamma|sigma_y|sigma_delta|sigma_diag)(\[|$)")
    rhat_col = next(c for c in summ.columns if c.lower().replace("_", "") == "rhat")
    rhat_max = float(summ.loc[key, rhat_col].max())
    every = summ.index.str.match(r"^(beta|gamma|sigma_\w+|delta|alpha0|alpha1)(\[|$)")
    finite = summ.loc[every, rhat_col].replace([np.inf, -np.inf], np.nan).dropna()
    rhat_all = float(finite.max()) if len(finite) else float("nan")
    slope, level, delta = summarize_draws(
        run.stan_variable("beta"), run.stan_variable("gamma"), run.stan_variable("delta"),
        run.stan_variable("alpha0"), run.stan_variable("alpha1"), inp.X_sub, inp.time_scale)
    try:
        divergent = int(np.sum(run.divergences))
    except Exception:
        divergent = None
    diagnostics = {"rhat_max_population": rhat_max, "rhat_max_all": rhat_all,
                   "rhat_ok": bool(rhat_all < rhat_threshold),
                   "n_divergent": divergent, "chains": chains, "iter_warmup": iter_warmup,
                   "iter_sampling": iter_sampling, "thin": thin, "seed": seed,
                   "n_obs": inp.data["N_obs"], "n_patients": inp.data["N_sub"],
                   "elapsed_minutes": (time.time() - t0) / 60.0}
    if not diagnostics["rhat_ok"]:
        groups = []
        if not rhat_max < rhat_threshold:
            groups.append(f"population parameters (max {rhat_max:.3f})")
        if not rhat_all < rhat_threshold:
            groups.append(f"all parameters incl. per-patient delta/alpha0/alpha1 (max {rhat_all:.3f})")
        print(f"WARNING: LTJMM R-hat >= {rhat_threshold} for " + " and ".join(groups)
              + "; run longer before trusting it")
    return LTJMMResult(inp.subjects, inp.outcomes, slope, level, delta, diagnostics, inp.data_hash)


def latent_time_scores(result, latent_times=(-10.0, 0.0, 10.0), sd=None):
    """Hahnel's VaDER input ("outcome progression scores") from an LTJMM fit.

    latent_times: years on the common (latent) disease timescale. For patient i and latent time L the
    original time is t = L - delta_i, and the prediction is level_dx + slope * t. Each patient's value at
    the EARLIEST latent time is subtracted and the result divided, per outcome, by the SD across patients
    (ddof=1) of the prediction at that earliest time. This follows Hahnel's code (earliest time point as
    reference); the paper's text says "t = 0". sd: reuse training-patient SDs when scoring other patients;
    an SD of 0 is replaced by 1.
    Returns X (N, T, D), M (all ones, like X), sd (D,).
    """
    L = np.asarray(latent_times, dtype=float)
    if L.ndim != 1 or len(L) < 1 or np.any(np.diff(L) <= 0):
        raise ValueError("latent_times must be strictly increasing (the first one is the reference)")
    t = L[None, :] - np.asarray(result.delta, dtype=float)[:, None]
    pred = result.predict(t)
    ref = pred[:, 0, :]
    if sd is None:
        sd = ref.std(axis=0, ddof=1)
    sd = np.asarray(sd, dtype=float)
    sd = np.where(sd > 0, sd, 1.0)
    X = (pred - ref[:, None, :]) / sd[None, None, :]
    return X, np.ones_like(X), sd


def progression_scores(result, years_since_dx, visit_mask, sd=None):
    """Visit-time variant of the VaDER inputs (not Hahnel's; see `latent_time_scores` for that).

    years_since_dx: (N, T) time of each grid visit (NaN where the visit is missing), rows in
    result.subjects order. visit_mask: (N, T) 1 if the patient attended that grid visit.
    Score = prediction at the visit minus prediction at diagnosis (time since diagnosis = 0), divided by
    the SD across patients of the latter; pass the training-patient `sd` when scoring other patients.
    Returns X (N, T, D), M (N, T, D), sd (D,).
    """
    t = np.asarray(years_since_dx, dtype=float)
    pred = result.predict(np.nan_to_num(t))
    ref = result.level_dx
    if sd is None:
        sd = ref.std(axis=0, ddof=1)
    sd = np.where(np.asarray(sd) > 0, sd, 1.0)
    X = (pred - ref[:, None, :]) / sd[None, None, :]
    M = np.repeat((np.asarray(visit_mask) > 0)[:, :, None], X.shape[2], axis=2).astype(float)
    M[np.isnan(t)] = 0.0
    X[M == 0] = np.nan
    return X, M, sd

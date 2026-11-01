import numpy as np
import pandas as pd
import pytest

from src.ltjmm import ltjmm


def test_normalize_ranges_and_inversion():
    assert np.allclose(ltjmm.normalize([0, 66, 132], "updrs3"), [0, 0.5, 1])
    assert np.allclose(ltjmm.normalize([30, 0], "moca"), [0, 1])      # higher MoCA = better -> inverted


def make_long(n=6, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for p in range(n):
        for v in range(3):
            for o in ltjmm.OUTCOMES:
                lo, hi = ltjmm.THEORETICAL_RANGE[o]
                rows.append({"PATNO": 100 + p, "outcome": o, "years_since_dx": 0.5 + v,
                             "value": lo + (hi - lo) * rng.uniform(0.1, 0.5)})
    patients = pd.DataFrame({"age_dx": rng.uniform(50, 70, n), "female": [0, 1] * (n // 2)},
                            index=np.arange(100, 100 + n))
    return pd.DataFrame(rows), patients


def test_build_stan_input():
    long, patients = make_long()
    inp = ltjmm.build_stan_input(long, patients)
    d = inp.data
    assert d["N_obs"] == len(long) and d["N_sub"] == 6 and d["N_out"] == 7 and d["X"].shape == (len(long), 3)
    assert abs(d["obs_time"].mean()) < 1e-9
    row = long.iloc[10]
    assert np.isclose(d["y"][10], ltjmm.normalize([row["value"]], row["outcome"])[0])
    assert ltjmm.OUTCOMES[d["outcome"][10] - 1] == row["outcome"]
    assert inp.subjects[d["subject"][10] - 1] == row["PATNO"]
    assert inp.X_sub.shape == (6, 3)


def test_summarize_draws_matches_the_model_formula():
    rng = np.random.default_rng(1)
    S, N, D, P, c = 3, 2, 2, 3, 1.5
    beta, gamma = rng.normal(size=(S, D, P)), rng.uniform(0, 1, (S, D))
    delta, a0, a1 = rng.normal(size=(S, N)), rng.normal(size=(S, N, D)), rng.normal(size=(S, N, D))
    Xs = rng.normal(size=(N, P))
    slope, level, _ = ltjmm.summarize_draws(beta, gamma, delta, a0, a1, Xs, c)
    t = 2.0                                            # years since diagnosis
    u = t - c
    direct = np.mean([[[Xs[i] @ beta[s, j] + gamma[s, j] * (u + delta[s, i]) + a0[s, i, j] + a1[s, i, j] * u
                        for j in range(D)] for i in range(N)] for s in range(S)], axis=0)
    assert np.allclose(level + slope * t, direct)


def test_progression_scores_reference_diagnosis():
    res = ltjmm.LTJMMResult(np.array([1, 2]), ["a", "b"], slope=np.array([[1.0, 2.0], [3.0, 4.0]]),
                            level_dx=np.array([[0.0, 1.0], [2.0, 5.0]]), delta=np.zeros(2), diagnostics={})
    t = np.array([[1.0, 2.0], [0.5, np.nan]])
    X, M, sd = ltjmm.progression_scores(res, t, ~np.isnan(t))
    assert np.allclose(sd, np.std([[0, 1], [2, 5]], axis=0, ddof=1))
    assert np.isclose(X[0, 1, 0], 1.0 * 2.0 / sd[0])     # slope * time since diagnosis / sd
    assert M[1, 1].sum() == 0 and np.isnan(X[1, 1]).all()
    Xb, _, _ = ltjmm.progression_scores(res, t, ~np.isnan(t), reference="baseline")
    assert np.allclose(Xb[:, 0][M[:, 0] > 0], 0)


def test_result_save_load(tmp_path):
    res = ltjmm.LTJMMResult(np.array([7, 9]), ["a", "b"], np.ones((2, 2)), np.zeros((2, 2)), np.ones(2),
                            {"rhat_max_population": 1.01})
    res.save(tmp_path / "r.npz")
    back = ltjmm.LTJMMResult.load(tmp_path / "r.npz")
    assert back.outcomes == ["a", "b"] and back.diagnostics["rhat_max_population"] == 1.01


def _cmdstan_available():
    try:
        import cmdstanpy
        cmdstanpy.cmdstan_path()
        return True
    except Exception:
        return False


@pytest.mark.skipif(not _cmdstan_available(), reason="CmdStan not installed (scripts/setup_cmdstan.sh)")
def test_fit_recovers_slopes(tmp_path):
    """Integration test: simulate from the LTJMM itself and check that slopes are recovered."""
    rng = np.random.default_rng(0)
    n, outs = 60, ltjmm.OUTCOMES[:3]
    true_slope = {"updrs1": 0.02, "updrs2": 0.03, "updrs3": 0.04}
    rows = []
    for p in range(n):
        for v in range(4):
            for o in outs:
                lo, hi = ltjmm.THEORETICAL_RANGE[o]
                y = 0.1 + true_slope[o] * (v + 1) + rng.normal(0, 0.01)
                rows.append({"PATNO": p, "outcome": o, "years_since_dx": v + 1.0, "value": lo + (hi - lo) * y})
    patients = pd.DataFrame({"age_dx": rng.uniform(50, 70, n), "female": rng.integers(0, 2, n)})
    res = ltjmm.fit(pd.DataFrame(rows), patients, outcomes=outs, chains=2, iter_warmup=300,
                    iter_sampling=300, thin=1, build_dir=tmp_path)
    assert np.allclose(res.slope.mean(0), [true_slope[o] for o in outs], atol=0.01)

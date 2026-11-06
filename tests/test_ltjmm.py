import numpy as np
import pandas as pd
import pytest

from src.ltjmm import ltjmm


def test_normalize_ranges_and_inversion():
    assert np.allclose(ltjmm.normalize([0, 66, 132], "updrs3"), [0, 0.5, 1])
    assert np.allclose(ltjmm.normalize([30, 0], "moca"), [0, 1])      # higher MoCA = better -> inverted


def test_mcmc_settings():
    assert ltjmm.HAHNEL_MCMC["iter_warmup"] == 12500 and ltjmm.HAHNEL_MCMC["chains"] == 4
    assert ltjmm.LIGHT_MCMC["iter_sampling"] == 2500 and ltjmm.LIGHT_MCMC["thin"] == 10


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


def test_build_stan_input_hahnel_scaling():
    long, patients = make_long()
    inp = ltjmm.build_stan_input(long, patients)
    d = inp.data
    assert d["N_obs"] == len(long) and d["N_sub"] == 6 and d["N_out"] == 7 and d["X"].shape == (len(long), 3)
    assert inp.time_scale == 10.0
    assert np.allclose(d["obs_time"], long["years_since_dx"].to_numpy() / 10)   # decades, not centred
    assert np.allclose(inp.X_sub[:, 1], patients.loc[inp.subjects, "age_dx"].to_numpy() / 10)
    assert np.all(inp.X_sub[:, 0] == 1.0)
    row = long.iloc[10]
    assert np.isclose(d["y"][10], ltjmm.normalize([row["value"]], row["outcome"])[0])
    assert ltjmm.OUTCOMES[d["outcome"][10] - 1] == row["outcome"]
    assert inp.subjects[d["subject"][10] - 1] == row["PATNO"]
    assert inp.X_sub.shape == (6, 3)
    assert len(inp.data_hash) == 40


def test_summarize_draws_matches_the_model_formula():
    rng = np.random.default_rng(1)
    S, N, D, P = 3, 2, 2, 3
    beta, gamma = rng.normal(size=(S, D, P)), rng.uniform(0, 1, (S, D))
    delta, a0, a1 = rng.normal(size=(S, N)), rng.normal(size=(S, N, D)), rng.normal(size=(S, N, D))
    Xs = rng.normal(size=(N, P))
    slope, level, delta_years = ltjmm.summarize_draws(beta, gamma, delta, a0, a1, Xs, 10.0)
    assert np.allclose(delta_years, 10 * delta.mean(0))
    t_years = 2.0
    t = t_years / 10                                    # Stan time in decades
    direct = np.mean([[[Xs[i] @ beta[s, j] + gamma[s, j] * (t + delta[s, i]) + a0[s, i, j] + a1[s, i, j] * t
                        for j in range(D)] for i in range(N)] for s in range(S)], axis=0)
    assert np.allclose(level + slope * t_years, direct)


def _hand_result():
    return ltjmm.LTJMMResult(np.array([1, 2, 3]), ["a", "b"],
                             slope=np.array([[0.1, 0.2], [0.3, 0.1], [0.2, 0.5]]),
                             level_dx=np.array([[0.0, 1.0], [2.0, 5.0], [1.0, 3.0]]),
                             delta=np.array([0.0, 2.0, -3.0]), diagnostics={})


def test_progression_scores_reference_diagnosis():
    res = ltjmm.LTJMMResult(np.array([1, 2]), ["a", "b"], slope=np.array([[1.0, 2.0], [3.0, 4.0]]),
                            level_dx=np.array([[0.0, 1.0], [2.0, 5.0]]), delta=np.zeros(2), diagnostics={})
    t = np.array([[1.0, 2.0], [0.5, np.nan]])
    X, M, sd = ltjmm.progression_scores(res, t, ~np.isnan(t))
    assert np.allclose(sd, np.std([[0, 1], [2, 5]], axis=0, ddof=1))
    assert np.isclose(X[0, 1, 0], 1.0 * 2.0 / sd[0])     # slope * time since diagnosis / sd
    assert M[1, 1].sum() == 0 and np.isnan(X[1, 1]).all()
    with pytest.raises(TypeError):
        ltjmm.progression_scores(res, t, ~np.isnan(t), reference="baseline")


def test_latent_time_scores():
    res = _hand_result()
    X, M, sd = ltjmm.latent_time_scores(res)
    assert X.shape == (3, 3, 2) and M.shape == X.shape and np.all(M == 1) and sd.shape == (2,)
    assert np.allclose(X[:, 0, :], 0)
    # latent step of 10 years: prediction changes by 10 * slope, whatever delta is
    assert np.allclose(X[:, 1, :], 10 * res.slope / sd)
    assert np.allclose(X[:, 2, :], 20 * res.slope / sd)
    pred0 = res.level_dx + res.slope * (-10.0 - res.delta[:, None])
    assert np.allclose(sd, pred0.std(axis=0, ddof=1))
    # sd reuse: scoring a subset with the training sd
    sub = ltjmm.LTJMMResult(res.subjects[:2], res.outcomes, res.slope[:2], res.level_dx[:2], res.delta[:2], {})
    X2, _, sd2 = ltjmm.latent_time_scores(sub, sd=sd)
    assert np.allclose(sd2, sd) and np.allclose(X2, X[:2])
    # zero SD falls back to 1
    flat = ltjmm.LTJMMResult(res.subjects, res.outcomes, np.ones((3, 2)), np.zeros((3, 2)), np.zeros(3), {})
    Xf, _, sdf = ltjmm.latent_time_scores(flat)
    assert np.allclose(sdf, 1.0) and np.allclose(Xf[:, 1, :], 10.0)


def test_data_hash_and_matches():
    long, patients = make_long()
    inp = ltjmm.build_stan_input(long, patients)
    res = ltjmm.LTJMMResult(inp.subjects, inp.outcomes, np.zeros((6, 7)), np.zeros((6, 7)), np.zeros(6), {},
                            inp.data_hash)
    assert res.matches(long, patients)
    assert res.matches(long.sample(frac=1, random_state=0), patients)           # row order is irrelevant
    changed = long.copy()
    changed.loc[changed.index[3], "value"] += 1.0
    assert not res.matches(changed, patients)
    assert not res.matches(long.iloc[:-7], patients)                            # fewer observations
    p2 = patients.copy()
    p2.iloc[0, p2.columns.get_loc("age_dx")] += 1.0
    assert not res.matches(long, p2)
    assert not ltjmm.LTJMMResult(inp.subjects, inp.outcomes, res.slope, res.level_dx, res.delta, {}).matches(
        long, patients)                                                         # no hash stored


def test_result_save_load(tmp_path):
    res = ltjmm.LTJMMResult(np.array([7, 9]), ["a", "b"], np.ones((2, 2)), np.zeros((2, 2)), np.ones(2),
                            {"rhat_max_population": 1.01, "thin": 10}, "abc123")
    res.save(tmp_path / "r.npz")
    back = ltjmm.LTJMMResult.load(tmp_path / "r.npz")
    assert back.outcomes == ["a", "b"] and back.diagnostics["rhat_max_population"] == 1.01
    assert back.diagnostics["thin"] == 10 and back.data_hash == "abc123"
    assert np.allclose(back.delta, res.delta)


def _cmdstan_available():
    try:
        import cmdstanpy
        cmdstanpy.cmdstan_path()
        return True
    except Exception:
        return False


@pytest.mark.skipif(not _cmdstan_available(), reason="CmdStan not installed (scripts/setup_cmdstan.sh)")
def test_fit_recovers_slopes(tmp_path):
    """Integration test: simulate from the LTJMM itself and check that slopes per YEAR are recovered."""
    rng = np.random.default_rng(0)
    n, outs = 60, ["updrs1", "updrs2", "updrs3"]
    true_slope = {"updrs1": 0.02, "updrs2": 0.03, "updrs3": 0.04}
    rows = []
    for p in range(n):
        for v in range(4):
            for o in outs:
                lo, hi = ltjmm.THEORETICAL_RANGE[o]
                y = 0.1 + true_slope[o] * (v + 1) + rng.normal(0, 0.01)
                rows.append({"PATNO": p, "outcome": o, "years_since_dx": v + 1.0, "value": lo + (hi - lo) * y})
    patients = pd.DataFrame({"age_dx": rng.uniform(50, 70, n), "female": rng.integers(0, 2, n)})
    long = pd.DataFrame(rows)
    res = ltjmm.fit(long, patients, outcomes=outs, chains=2, iter_warmup=300,
                    iter_sampling=300, thin=1, build_dir=tmp_path)
    assert np.allclose(res.slope.mean(0), [true_slope[o] for o in outs], atol=0.01)
    assert res.matches(long, patients, outs)
    assert res.diagnostics["elapsed_minutes"] > 0 and "n_divergent" in res.diagnostics
    X, M, sd = ltjmm.latent_time_scores(res)
    assert X.shape == (n, 3, 3) and np.allclose(X[:, 0, :], 0)


def test_outcome_order_is_hahnels_alphabetical():
    assert ltjmm.OUTCOMES == sorted(ltjmm.OUTCOMES)
    assert ltjmm.OUTCOMES[-1] == "updrs4"


def test_hash_changes_with_range_inversion_and_row_order_does_not(monkeypatch):
    long, patients = make_long()
    base = ltjmm.build_stan_input(long, patients).data_hash
    shuffled = long.sample(frac=1, random_state=3)
    assert ltjmm.build_stan_input(shuffled, patients).data_hash == base
    monkeypatch.setitem(ltjmm.THEORETICAL_RANGE, "pigd", (0, 5))
    assert ltjmm.build_stan_input(long, patients).data_hash != base
    monkeypatch.setitem(ltjmm.THEORETICAL_RANGE, "pigd", (0, 4))
    assert ltjmm.build_stan_input(long, patients).data_hash == base
    monkeypatch.setattr(ltjmm, "INVERTED", {"moca", "scopa"})
    assert ltjmm.build_stan_input(long, patients).data_hash != base


def test_latent_times_must_increase():
    with pytest.raises(ValueError, match="strictly increasing"):
        ltjmm.latent_time_scores(_hand_result(), latent_times=(0.0, -10.0, 10.0))
    with pytest.raises(ValueError, match="strictly increasing"):
        ltjmm.latent_time_scores(_hand_result(), latent_times=(0.0, 0.0))


def test_fit_refuses_output_inside_repo():
    long, patients = make_long()
    pytest.importorskip("cmdstanpy")
    with pytest.raises(SystemExit, match="inside the repo"):
        ltjmm.fit(long, patients, output_dir=ltjmm.REPO_ROOT / "results" / "stan")
    with pytest.raises(SystemExit, match="inside the repo"):
        ltjmm.fit(long, patients, build_dir=ltjmm.REPO_ROOT / "somewhere")

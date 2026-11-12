"""Bootstrap stability: building blocks and the pipeline on a made-up RQ1 run (no real data)."""
import json

import numpy as np
import pandas as pd
from sklearn.mixture import GaussianMixture

from src.eval.labels import progression_rate
from src.eval.stability import bootstrap_label_runs, bootstrap_stability, stratified_resample
from src.pipelines import common
from src.pipelines import stability_bootstrap as sb


def _two_groups(n=80, seed=0):
    rng = np.random.default_rng(seed)
    fast = (np.arange(n) % 3 == 0).astype(int)
    X = np.where(fast, 2.0, 0.3)[:, None, None] * np.arange(3)[None, :, None] + rng.normal(0, 0.05, (n, 3, 2))
    return X, np.ones_like(X), fast


def _gmm_fit_predict(Xa, Ma, k, seed):
    g = GaussianMixture(k, random_state=seed).fit(Xa[:, -1, :])
    return lambda Xb, Mb: g.predict(Xb[:, -1, :])


def test_stratified_resample_keeps_group_sizes():
    strata = np.array([0] * 7 + [1] * 3)
    idx = stratified_resample(strata, np.random.default_rng(0))
    assert len(idx) == 10 and (strata[idx] == 1).sum() == 3


def test_bootstrap_runs_on_separable_data_are_stable_and_fast_is_last():
    X, M, fast = _two_groups()
    labels, in_bag, notes = bootstrap_label_runs(X, M, 2, _gmm_fit_predict, 6, progression_rate(X, M),
                                                 strata=fast * 0, seed=3)
    assert not notes and (labels >= 0).all()
    assert all(np.array_equal(lab, fast) for lab in labels)          # fast = label 1 in every run
    st = bootstrap_stability(fast, labels, in_bag)
    assert st["n_runs"] == 6 and np.allclose(st["all"], 1.0)
    assert 0.2 < (~in_bag).mean() < 0.5                              # about 37 % out of bag


def test_failed_and_collapsed_runs_are_skipped():
    X, M, fast = _two_groups(n=30)
    calls = {"n": 0}

    def flaky(Xa, Ma, k, seed):
        calls["n"] += 1
        if calls["n"] == 1:
            raise FloatingPointError("diverged")
        if calls["n"] == 2:
            return lambda Xb, Mb: np.zeros(len(Xb), dtype=int)       # collapsed to one cluster
        return _gmm_fit_predict(Xa, Ma, k, seed)

    labels, in_bag, notes = bootstrap_label_runs(X, M, 2, flaky, 4, progression_rate(X, M), seed=0)
    assert len(notes) == 2 and (labels[:2] == -1).all() and (labels[2:] >= 0).all()
    assert bootstrap_stability(fast, labels, in_bag)["n_runs"] == 2


def test_out_of_bag_stability_by_hand():
    ref = np.array([0, 1, 1])
    labels = np.array([[0, 1, 0], [0, 0, 1], [1, 1, 1]])
    in_bag = np.array([[True, False, True], [False, True, True], [True, True, False]])
    st = bootstrap_stability(ref, labels, in_bag)
    assert np.allclose(st["all"], [2 / 3, 2 / 3, 2 / 3])
    assert np.allclose(st["oob"], [1.0, 1.0, 1.0]) and list(st["n_oob"]) == [1, 1, 1]


def test_pipeline_quick_on_made_up_rq1_run(tmp_path):
    rq1_dir = tmp_path / "rq1"
    common.fake_rq1_run(rq1_dir, n=60, seed=2)
    out = tmp_path / "out"
    s = sb.main(["--rq1", str(rq1_dir), "--quick", "--out", str(out)])
    saved = json.loads((out / "summary.json").read_text())
    assert saved["n_patients"] == 60 and saved["n_boot"] == 5
    assert saved["settings"]["vader_params_source"].startswith("Hahnel")
    for key in ("stability_all_runs", "stability_out_of_bag"):
        assert saved[key]["gap_women_minus_men"]["verdict"] in {"equal", "different", "inconclusive"}
    assert len(pd.read_csv(out / "runs.csv")) == 5
    assert len(pd.read_csv(out / "patient_stability.csv")) == 60
    assert s["k"] == 2


def test_params_come_from_the_rq1_summary(tmp_path):
    rq1_dir = tmp_path / "rq1"
    common.fake_rq1_run(rq1_dir, n=20)
    (rq1_dir / "summary.json").write_text(json.dumps(
        {"vader_hyperparameters": {"2": {"hidden": 16, "latent_dim": 2, "lr": 0.01, "batch": 16}}}))
    params, source = sb.vader_params(rq1_dir, 2)
    assert params["lr"] == 0.01 and "summary" in source
    params, source = sb.vader_params(rq1_dir, 3)
    assert params["lr"] == 1e-4 and source.startswith("Hahnel")

"""Generative-quality metrics and pipeline, on made-up data only."""
import json

import numpy as np

from src.eval import generative as G
from src.pipelines import common
from src.pipelines import generative_quality as gq


def _traj(rng, n, shift=0.0, T=3, D=4):
    X = rng.normal(shift, 1.0, (n, T, D))
    X[:, 0, :] = 0.0                       # like Hahnel's input: the first time point is 0 by construction
    return X


def test_informative_columns_drop_the_constant_first_time_point():
    X = _traj(np.random.default_rng(0), 50)
    keep = G.informative_columns(X)
    assert keep.shape == (12,) and keep.sum() == 8 and not keep[:4].any()


def test_column_stats_and_correlation_difference():
    rng = np.random.default_rng(1)
    a, b = rng.normal(0, 1, (400, 5)), rng.normal(0, 1, (400, 5))
    smd, ks = G.column_stats(a, b)
    assert np.all(np.abs(smd) < 0.25) and np.all(ks < 0.15)
    smd, ks = G.column_stats(a, b + 1.0)
    assert np.all(smd > 0.7) and np.all(ks > 0.3)
    assert G.correlation_difference(a, a) == 0.0
    c = a.copy()
    c[:, 1] = c[:, 0] + rng.normal(0, 0.1, 400)            # strong correlation that `a` does not have
    assert G.correlation_difference(a, c) > G.correlation_difference(a, b)


def test_classifier_auc_and_real_vs_real_floor():
    rng = np.random.default_rng(2)
    a, b = rng.normal(0, 1, (200, 6)), rng.normal(0, 1, (300, 6))
    assert abs(G.classifier_auc(a, b) - 0.5) < 0.1
    assert G.classifier_auc(a, b + 1.5) > 0.9
    assert abs(G.real_vs_real_auc(a) - 0.5) < 0.15
    assert np.isnan(G.classifier_auc(a[:1], b))


def test_effective_rank_of_linear_trajectories():
    rng = np.random.default_rng(3)
    slope = rng.normal(0, 1, (100, 7))
    X = slope[:, None, :] * np.array([0.0, 1.0, 2.0])[None, :, None]     # linear in time: rank 7, not 21
    assert G.effective_rank(X) == 7
    assert G.effective_rank(X + rng.normal(0, 0.1, X.shape)) == 21


def test_compare_keys_and_column_mask():
    rng = np.random.default_rng(4)
    real, syn = _traj(rng, 60), _traj(rng, 200, shift=0.3)
    r = G.compare(real, syn, seed=0)
    assert r["n_columns_dropped"] == 4 and r["n_columns_used"] == 8
    for k in ("smd_abs_mean", "ks_mean", "corr_diff_mean", "auc_real_vs_synthetic", "auc_real_vs_real"):
        assert np.isfinite(r[k])


def test_allocate_and_cluster_map():
    n = gq.allocate({"a": 30, "b": 10, "c": 0}, 100)
    assert n == {"a": 75, "b": 25}
    sub = np.array([0, 0, 1, 1, 1])
    assert gq.cluster_map(sub, np.array([1, 1, 0, 0, 0]), 2) == {0: 1, 1: 0}
    assert gq.cluster_map(sub, np.zeros(5, int), 2) is None


def test_pipeline_writes_aggregate_summary_only(tmp_path):
    common.fake_rq1_run(tmp_path / "rq1", n=80, seed=1)
    out = tmp_path / "out"
    s = gq.main(["--rq1", str(tmp_path / "rq1"), "--out", str(out), "--quick", "--n-models", "2",
                 "--n-synthetic", "120"])
    assert sorted(p.name for p in out.iterdir()) == ["run.log", "summary.json"]   # nothing patient-level
    saved = json.loads((out / "summary.json").read_text())
    assert saved["k"] == 2 and saved["columns"]["dropped_constant"] == 7 and saved["columns"]["used"] == 14
    assert set(saved["results"]) == {"with_noise", "without_noise"}
    for noise in ("with_noise", "without_noise"):
        res = saved["results"][noise]
        assert set(res) == {"slow", "fast", "all_subtypes"}
        assert set(res["all_subtypes"]) == {"all", "women", "men", "men_matched"}
        auc = res["all_subtypes"]["all"]["auc_real_vs_synthetic"]
        assert auc["n_models"] >= 1 and 0.0 <= auc["mean"] <= 1.0
        assert res["all_subtypes"]["all"]["rank_real"]["mean"] == 7       # linear in latent time
        assert "auc_real_vs_synthetic_women_minus_men_matched" in saved["women_minus_men"][noise]["all_subtypes"]
    assert s["models"]["used"] + len(s["models"]["failures"]) == 2


def test_small_groups_are_hidden(tmp_path):
    common.fake_rq1_run(tmp_path / "rq1", n=40, seed=5, fast_share=0.1)
    d = common.load_rq1(tmp_path / "rq1")
    w_fast = int(((d["fast"] == 1) & (d["female"] == 1)).sum())
    out = tmp_path / "out"
    s = gq.main(["--rq1", str(tmp_path / "rq1"), "--out", str(out), "--quick", "--n-models", "1",
                 "--n-synthetic", "50", "--variant", "sexvader"])
    cell = s["results"]["with_noise"]["fast"]["women"]
    if w_fast < common.MIN_CELL:
        assert "hidden" in cell and "auc_real_vs_synthetic" not in cell
        assert cell["n_real"] == (common.small(w_fast))
    assert s["variant"] == "sexvader"

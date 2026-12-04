"""Slope baseline: 1-D scores and cuts on synthetic slopes, part A on a made-up RQ1 run, part B on a made-up RQ2 run
(fake LTJMM, no Stan). Synthetic data only."""
import json

import numpy as np
import pandas as pd

from src.ltjmm import ltjmm
from src.pipelines import common
from src.pipelines import rq2_prognosis as rq2
from src.pipelines import slope_baseline as sb
from tests.test_rq1_pipeline import _made_up_download
from tests.test_rq2_pipeline import _fake_fit_factory


def _ramp(slopes, sd=None):
    """VaDER input built the way latent_time_scores builds it from a linear LTJMM."""
    n, D = slopes.shape
    res = ltjmm.LTJMMResult(np.arange(n), list(ltjmm.OUTCOMES)[:D], slopes, np.random.default_rng(0).normal(0, 1, (n, D)),
                            np.random.default_rng(1).normal(0, 3, n), {}, "x")
    return ltjmm.latent_time_scores(res, common.LATENT_TIMES)[:2]


def test_linear_ltjmm_input_is_a_straight_line_whatever_the_shift_and_levels():
    rng = np.random.default_rng(0)
    X, _ = _ramp(rng.normal(0.02, 0.01, (50, len(ltjmm.OUTCOMES))))
    r = sb.ramp_check(X)
    assert r["max_abs_first_time"] < 1e-12 and r["max_abs_third_minus_twice_second"] < 1e-9 and r["scale"] > 0


def test_pc1_is_oriented_with_rate_and_the_cuts_find_the_fast_group():
    rng = np.random.default_rng(1)
    n, D = 400, len(ltjmm.OUTCOMES)
    fast = (np.arange(n) < 120).astype(int)
    X, M = _ramp(0.01 + 0.03 * fast[:, None] + rng.normal(0, 0.004, (n, D)))
    S, rate = sb.slopes_of(X), sb.progression_rate(X, M)
    for sign in (1, -1):                                   # orientation does not depend on PCA's arbitrary sign
        sc = sb.SlopeScores().fit(sign * S * 1.0, rate)
        pc1 = sc.transform(sign * S, rate)["pc1"]
        assert np.corrcoef(pc1, rate)[0, 1] > 0
    s = sb.SlopeScores().fit(S, rate).transform(S, rate)
    for name in sb.SCORES:
        assert np.array_equal(sb.cut(s[name], sb.matched_threshold(s[name], fast.mean())), fast)
        thr, info = sb.gmm_threshold(s[name])
        assert np.array_equal(sb.cut(s[name], thr), fast) and info["means"][0] < info["means"][1]


def test_bimodality_coefficient_separates_one_and_two_modes():
    rng = np.random.default_rng(2)
    one = rng.normal(0, 1, 2000)
    two = np.concatenate([rng.normal(-3, 0.5, 1000), rng.normal(3, 0.5, 1000)])
    assert sb.bimodality(one)["bimodality_coefficient"] < 5 / 9 < sb.bimodality(two)["bimodality_coefficient"]
    bic = sb.bic_1d(two, ks=(1, 2))
    assert bic[1]["bic"] < bic[0]["bic"]


def test_part_a_on_a_made_up_rq1_run(tmp_path):
    common.fake_rq1_run(tmp_path / "rq1", n=120, seed=4)
    out = tmp_path / "out"
    s = sb.main(["--quick", "--rq1", str(tmp_path / "rq1"), "--out", str(out)])
    a = s["part_a"]
    assert a["input_is_straight_line"]["max_abs_third_minus_twice_second"] < 1e-9
    for name in sb.SCORES:                                  # made-up fast patients have much steeper slopes
        assert a["scores"][name]["auc_for_vader_fast"] > 0.95
        assert a["scores"][name]["matched"]["ari_vs_vader"] > 0.8
    assert a["linear_separability"]["cv_auc"] > 0.95
    assert [r["k"] for r in a["continuum"]["bic_pc1"]] == [1, 2, 3, 4]
    assert 0 <= a["by_sex"]["pc1_variance_explained_by_sex"] < 1
    json.loads((out / "summary.json").read_text())          # valid JSON (no NaN)
    assert sorted(p.name for p in out.iterdir()) == ["run.log", "summary.json"]   # nothing patient level


def test_part_b_on_a_made_up_rq2_run(tmp_path, monkeypatch):
    data = tmp_path / "data"
    data.mkdir()
    _made_up_download(data, n=40)
    monkeypatch.setattr(rq2.ltjmm, "fit", _fake_fit_factory([], 40))
    rq2_out = tmp_path / "rq2"
    rq2.main(["--quick", "--folds", "2", "--data-dir", str(data), "--out", str(rq2_out)])
    out = tmp_path / "out"
    s = sb.main(["--quick", "--skip-rq1", "--rq2", str(rq2_out), "--data-dir", str(data), "--out", str(out)])
    b = s["part_b"]
    assert b["n_folds"] == 2 and len(b["folds"]) == 2
    oof = pd.read_csv(rq2_out / "oof_predictions.csv")
    assert b["n_scored"] == int(oof["rapid"].notna().sum())
    names = {sb.prob_name(sc, r, fs) for sc, r in sb.PROGNOSIS_RULES for fs in sb.FEATURE_SETS}
    assert names <= set(b["pooled"]) and set(rq2.PROBS) <= set(b["pooled"])
    assert len(b["paired"]) == 2 * len(names)
    json.loads((out / "summary.json").read_text())


def test_part_b_refuses_a_different_cohort(tmp_path, monkeypatch):
    data = tmp_path / "data"
    data.mkdir()
    _made_up_download(data, n=40)
    monkeypatch.setattr(rq2.ltjmm, "fit", _fake_fit_factory([], 40))
    rq2_out = tmp_path / "rq2"
    rq2.main(["--quick", "--folds", "2", "--data-dir", str(data), "--out", str(rq2_out)])
    oof = pd.read_csv(rq2_out / "oof_predictions.csv")
    oof.iloc[1:].to_csv(rq2_out / "oof_predictions.csv", index=False)    # one patient missing
    try:
        sb.main(["--quick", "--skip-rq1", "--rq2", str(rq2_out), "--data-dir", str(data), "--out", str(tmp_path / "o")])
    except SystemExit as e:
        assert "patient sets differ" in str(e)
    else:
        raise AssertionError("expected SystemExit")

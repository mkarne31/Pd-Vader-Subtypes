"""Paired AUC tests and calibration summaries (src/eval/compare.py) on synthetic scores."""
import numpy as np

from src.eval.compare import (calibration_summary, calibration_table, delong_paired, paired_auc_gap,
                              risk_by_class)
from src.eval.metrics import auc


def _scores(n=400, seed=0):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.3).astype(int)
    shared = rng.normal(size=n)
    p1 = 1.2 * y + shared + 0.5 * rng.normal(size=n)          # better score
    p2 = 0.4 * y + shared + 0.5 * rng.normal(size=n)          # worse, correlated with p1
    return y, p1, p2


def test_delong_matches_auc_and_bootstrap_spread():
    y, p1, p2 = _scores()
    d = delong_paired(y, p1, p2)
    assert np.isclose(d["auc_1"], auc(y, p1)) and np.isclose(d["auc_2"], auc(y, p2))
    assert d["difference"] > 0 and d["p"] < 0.01
    rng = np.random.default_rng(1)
    diffs = []
    for _ in range(600):
        i = rng.integers(0, len(y), len(y))
        diffs.append(auc(y[i], p1[i]) - auc(y[i], p2[i]))
    assert abs(d["se"] / np.std(diffs) - 1) < 0.2               # DeLong SE ~ bootstrap SD


def test_delong_identical_scores_and_degenerate_input():
    y, p1, _ = _scores(n=100)
    d = delong_paired(y, p1, p1)
    assert d["difference"] == 0 and d["p"] == 1.0
    assert np.isnan(delong_paired(np.zeros(10), np.arange(10.0), np.arange(10.0))["p"])
    d = delong_paired(np.r_[y, np.nan], np.r_[p1, 0.5], np.r_[p1, np.nan])   # NaN rows dropped
    assert d["n_pos"] + d["n_neg"] == len(y)


def test_paired_bootstrap_interval_contains_estimate():
    y, p1, p2 = _scores(n=300, seed=2)
    strata = np.arange(300) % 3 == 0
    g = paired_auc_gap(y, p1, p2, strata=strata, n_boot=300, seed=0)
    assert g["lower"] < g["estimate"] < g["upper"] and g["lower"] > 0 and g["share_of_resamples_above_0"] > 0.95


def test_calibration_of_a_calibrated_score():
    rng = np.random.default_rng(3)
    p = rng.uniform(0.05, 0.95, 4000)
    y = (rng.random(4000) < p).astype(int)
    c = calibration_summary(y, p)
    assert abs(c["slope"] - 1) < 0.15 and abs(c["intercept"]) < 0.15
    assert abs(c["mean_predicted"] - c["observed_rate"]) < 0.03
    bins = calibration_table(y, p, n_bins=5)
    assert len(bins) == 5 and sum(b["n"] for b in bins) == 4000
    assert all(abs(b["mean_predicted"] - b["observed_rate"]) < 0.06 for b in bins)


def test_risk_by_class():
    y = np.array([1, 1, 0, 0, 1, 0, 0, 0])
    p = np.array([0.9, 0.8, 0.7, 0.6, 0.4, 0.3, 0.2, 0.1])
    r = risk_by_class(y, p)
    assert r["n_high"] == 4 and np.isclose(r["rate_high"], 0.5) and np.isclose(r["rate_low"], 0.25)
    assert np.isclose(r["risk_ratio"], 2.0)

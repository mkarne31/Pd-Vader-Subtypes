"""Smoke test of the RQ1 steps after LTJMM (VaDER tuning, K selection, consensus, summary)."""
import json

import numpy as np

from src.pipelines import rq1_reproduce as rq1


def test_run_subtyping_and_summary():
    rng = np.random.default_rng(0)
    n, T, D = 60, 5, 7
    fast = rng.random(n) < 0.3
    t = np.arange(T)
    X = (np.where(fast, 1.0, 0.2)[:, None, None] * t[None, :, None]) + rng.normal(0, 0.1, (n, T, D))
    M = (rng.random((n, T, D)) > 0.1).astype(float)
    X[M == 0] = np.nan
    cfg = {**rq1.QUICK, "ks": (2,), "n_trials": 1, "ps_splits": 1, "n_runs": 2, "epochs": 3, "pretrain_epochs": 2}

    sub = rq1.run_subtyping(X, M, cfg, seed=0, log=lambda *_: None)
    assert sub["k"] == 2 and sub["labels"].shape == (n,) and sub["stability"].shape == (n,)
    is_fast = (sub["labels"] == 1).astype(int)
    assert np.nanmean(sub["rate"][is_fast == 1]) > np.nanmean(sub["rate"][is_fast == 0])

    female = rng.integers(0, 2, n)
    base_cv = {"auc_mean": 0.7, "auc_sd": 0.05, "n_folds": 5, "oof_prob": rng.random(n)}
    summary = rq1.summarize(sub, female, base_cv, is_fast, [("x", n)], {"rhat_max_population": 1.0})
    json.dumps(rq1._jsonable(summary))
    assert summary["fast_count"]["women"] + summary["fast_count"]["men"] == is_fast.sum()
    assert summary["baseline_prediction"]["gap_women_minus_men"]["verdict"] in {"equal", "different", "inconclusive"}

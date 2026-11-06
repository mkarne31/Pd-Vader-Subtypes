"""Tests of the RQ1 pipeline: the steps after LTJMM on made-up scores, and the whole CLI on a made-up PPMI download."""
import json

import numpy as np
import pandas as pd

from src.pipelines import rq1_reproduce as rq1
from tests.test_ppmi import EVENTS, write_ppmi


def test_run_subtyping_and_summary():
    rng = np.random.default_rng(0)
    n, T, D = 60, 3, 7
    fast = rng.random(n) < 0.3
    t = np.arange(T)
    X = (np.where(fast, 1.0, 0.2)[:, None, None] * t[None, :, None]) + rng.normal(0, 0.1, (n, T, D))
    M = np.ones_like(X)
    cfg = {**rq1.QUICK, "ks": (2,), "ps_repeats": 1, "ps_null": 10, "n_runs": 2,
           "vader": dict(epochs=3, pretrain_epochs=2, early_stopping=(0.03, 8))}

    sub = rq1.run_subtyping(X, M, cfg, seed=1, log=lambda *_: None)
    assert sub["k"] == 2 and sub["labels"].shape == (n,) and sub["stability"].shape == (n,)
    is_fast = (sub["labels"] == 1).astype(int)
    assert np.nanmean(sub["rate"][is_fast == 1]) > np.nanmean(sub["rate"][is_fast == 0])

    female = rng.integers(0, 2, n)
    cv = lambda: {"auc_mean": 0.7, "auc_sd": 0.05, "n_folds": 5, "auc_women": 0.7, "auc_men": 0.7,  # noqa: E731
                  "gap_women_minus_men": {}, "params": [1.0], "n_complete": n, "oof_prob": rng.random(n)}
    prediction = {"baseline": {"logistic": cv()}, "followup": {"logistic": cv()}}
    summary = rq1.summarize(sub, female, is_fast, prediction, cohort_steps=[("x", n)])
    json.dumps(rq1._jsonable(summary), allow_nan=False)
    assert summary["fast_count"]["women"] + summary["fast_count"]["men"] == is_fast.sum()
    assert len(summary["comparison"]) == 9
    assert "oof_prob" not in summary["prediction"]["baseline"]["logistic"]
    assert summary["seed_stability"]["gap_women_minus_men"]["verdict"] in {"equal", "different", "inconclusive"}


def _made_up_download(folder, n=30):
    """Both sexes; patients with PATNO > n/2 progress much faster on every outcome."""
    patients = {p: {"sex": p % 2, "birth": str(1940 + p % 15)} for p in range(1, n + 1)}
    rng = np.random.default_rng(3)

    def patch(rows):
        for key, cols in {"p1": ["NP1RTOT"], "p1pq": ["NP1PTOT"], "p2": ["NP2PTOT"], "p3": ["NP3TOT"],
                          "p4": ["NP4TOT"], "moca": ["MCATOT"]}.items():
            for r in rows[key]:
                if key == "p3" and r.get("PDSTATE") == "ON":
                    continue
                i = EVENTS.index(r["EVENT_ID"])
                fast = r["PATNO"] > n // 2
                sign = -1 if key == "moca" else 1
                for c in cols:
                    r[c] = max(0, r[c] + sign * ((4 if fast else 0) * i) + int(rng.integers(-1, 2)))
        for r in rows["p2"] + rows["p3"]:
            fast = r["PATNO"] > n // 2
            for c in ("NP2WALK", "NP2FREZ", "NP3GAIT", "NP3FRZGT"):
                if c in r:
                    r[c] = int(min(4, max(0, (1 if fast else 0) + EVENTS.index(r["EVENT_ID"]) // 2 * fast
                                          + rng.integers(0, 2))))
    write_ppmi(folder, patients, patch=patch)


def test_end_to_end_quick_and_ltjmm_cache(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    _made_up_download(data)
    out = tmp_path / "out"
    argv = ["--quick", "--data-dir", str(data), "--out", str(out)]

    s = rq1.main(argv)
    summary = json.loads((out / "summary.json").read_text())
    assert summary["k"] in (2, 3)
    n = summary["n_patients"]
    assert n > 0 and sum(summary["subtype_counts"].values()) == n
    assert isinstance(summary["prediction"]["baseline"]["logistic"]["auc_mean"], float)
    assert isinstance(summary["prediction"]["followup"]["logistic"]["auc_mean"], float)
    assert len(summary["comparison"]) == 9
    assert summary["ltjmm"]["cache_status"].startswith("refit")
    assert len(pd.read_csv(out / "subtypes.csv")) == n
    for f in ("trajectories.png", "prediction_strength.csv", "ltjmm.npz", "cohort_audit.csv", "run.log"):
        assert (out / f).exists(), f

    s2 = rq1.main(argv)
    assert json.loads((out / "summary.json").read_text())["ltjmm"]["cache_status"] == "loaded"
    assert s2["ltjmm"]["cache_status"] == "loaded"
    assert "loaded" in (out / "run.log").read_text()

    # cache rules, without another Stan fit
    from src.data import ppmi
    d = ppmi.load(data)
    mcmc = dict(rq1.QUICK["ltjmm"])
    assert rq1.load_cached_ltjmm(out / "ltjmm.npz", False, d["long"], d["patients"], mcmc)[1] == "loaded"
    assert rq1.load_cached_ltjmm(out / "ltjmm.npz", True, d["long"], d["patients"], mcmc)[1] == "refit: --refit-ltjmm"
    other = rq1.load_cached_ltjmm(out / "ltjmm.npz", False, d["long"], d["patients"], {**mcmc, "thin": 5})
    assert other[0] is None and "thin" in other[1]

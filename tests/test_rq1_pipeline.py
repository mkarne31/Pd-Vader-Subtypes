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
    assert len(summary["comparison"]) == 10
    assert summary["comparison"][-1]["metric"] == "n_outcomes_fast_faster"
    traj = summary["subtype_trajectories"]
    assert traj["n_outcomes"] == len(traj["per_outcome"]) and 0 <= traj["n_outcomes_fast_faster"] <= traj["n_outcomes"]
    assert (out / "subtype_trajectories.csv").exists()
    assert "auc_pooled" in summary["prediction"]["baseline"]["logistic"]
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
    other = rq1.load_cached_ltjmm(out / "ltjmm.npz", False, d["long"], d["patients"], mcmc, seed=99)
    assert other[0] is None and "seed differs" in other[1]

    # forced K reuses the data and the cached LTJMM fit (no new Stan run)
    s3 = rq1.main(argv + ["--k", "2"])
    assert s3["k"] == 2 and s3["prediction_strength"] is None
    assert s3["ltjmm"]["cache_status"] == "loaded"
    assert s3["subtype_trajectories"]["n_outcomes"] == 7


def test_k_below_two_is_rejected():
    import pytest
    with pytest.raises(SystemExit):
        rq1.build_parser().parse_args(["--k", "1"])


def test_one_failed_vader_fit_counts_as_failed_splits(monkeypatch):
    """Review fix: a fit that raises must count as failed splits (2), not shrink the cluster count."""
    rng = np.random.default_rng(0)
    n, T, D = 60, 3, 4
    fast = rng.random(n) < 0.4
    X = np.where(fast, 3.0, 0.0)[:, None, None] * np.arange(T)[None, :, None] + rng.normal(0, 0.1, (n, T, D))
    M = np.ones_like(X)
    cfg = {**rq1.QUICK, "ks": (2,), "ps_repeats": 3, "ps_null": 20, "n_runs": 2,
           "vader": dict(epochs=2, pretrain_epochs=1, early_stopping=(0.03, 8))}
    calls = {"n": 0}

    def fake_fit(Xa, Ma, n_clusters, seed, **kw):
        calls["n"] += 1
        if calls["n"] == 2:
            raise RuntimeError("boom")
        return (Xa[:, -1, 0].mean(), n_clusters)

    def fake_predict(model, Xb, Mb):
        return ((Xb[:, -1, 0] > 1.5).astype(int),)

    monkeypatch.setattr(rq1.vader, "fit", fake_fit)
    monkeypatch.setattr(rq1.vader, "predict", fake_predict)
    sub = rq1.run_subtyping(X, M, cfg, seed=1, log=lambda *_: None)
    row = sub["prediction_strength"]["table"][0]
    assert row["n_failed_splits"] == 2 and row["n_splits_total"] == 6
    assert sub["prediction_strength"]["best_k"] == 2 and not sub["fallback_to_k2"]


def test_keep_on_part3_switches_the_rule_and_restores_it(tmp_path, monkeypatch):
    """--keep-on-part3: ON-only visits keep their Part III score while the run lasts; the module flag is restored."""
    from src.data import ppmi
    from src.data import ppmi_config as C

    exam = pd.DataFrame({"PATNO": [1, 1, 2], "EVENT_ID": ["BL", "V04", "V04"], "INFODT": ["01/2012"] * 3,
                         "NP3TOT": [10, 30, 25], "PDSTATE": ["", "ON", "OFF"], "PDTRTMNT": [0, 1, 1]})
    assert C.DROP_ON_ONLY_PART3 is True
    assert ppmi.select_part3_exam(exam).set_index(["PATNO", "EVENT_ID"]).loc[(1, "V04"), "NP3TOT"] != 30

    seen = {}

    def fake_main(args):
        seen["flag"] = C.DROP_ON_ONLY_PART3
        seen["v04"] = ppmi.select_part3_exam(exam).set_index(["PATNO", "EVENT_ID"]).loc[(1, "V04"), "NP3TOT"]
        raise RuntimeError("stop after the check")

    monkeypatch.setattr(rq1, "_main", fake_main)
    import pytest
    with pytest.raises(RuntimeError):
        rq1.main(["--keep-on-part3", "--out", str(tmp_path / "x")])
    assert seen == {"flag": False, "v04": 30} and C.DROP_ON_ONLY_PART3 is True

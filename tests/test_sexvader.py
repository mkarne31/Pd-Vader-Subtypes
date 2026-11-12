"""SexVaDER comparison pipeline, on made-up data only."""
import json

import numpy as np
import pandas as pd

from src.data import ppmi
from src.data import ppmi_config as C
from src.eval.consensus import consensus_labels
from src.eval.labels import order_by_progression, progression_rate
from src.ltjmm import ltjmm
from src.model import tuning
from src.pipelines import common
from src.pipelines import rq1_reproduce as rq1
from src.pipelines import sexvader as sv
from tests.test_rq1_pipeline import _made_up_download


def test_plain_variant_repeats_rq1_final_runs(tmp_path):
    """`plain` uses RQ1's seeds and settings, so its consensus equals rq1.run_subtyping with K fixed."""
    common.fake_rq1_run(tmp_path / "rq1", n=60, seed=3)
    d = common.load_rq1(tmp_path / "rq1")
    X, M = d["X"], d["M"]
    cfg = {**rq1.QUICK, "n_runs": 3}
    ref = rq1.run_subtyping(X, M, cfg, k=2, seed=1, log=lambda *_: None)
    runs, _ = sv.fit_runs(X, M, d["female"], 2, "plain", 3, 1, dict(tuning.HAHNEL_PPMI_PARAMS), dict(cfg["vader"]))
    labels = order_by_progression(consensus_labels(runs, 2, method="complete"), progression_rate(X, M))
    assert np.array_equal(labels, ref["labels"])


def test_cli_without_data_dir(tmp_path):
    common.fake_rq1_run(tmp_path / "rq1", n=70, seed=4)
    out = tmp_path / "out"
    s = sv.main(["--rq1", str(tmp_path / "rq1"), "--out", str(out), "--quick"])
    assert sorted(p.name for p in out.iterdir()) == ["run.log", "summary.json"]
    saved = json.loads((out / "summary.json").read_text())
    assert set(saved["variants"]) == set(sv.VARIANTS)
    for name, r in saved["variants"].items():
        if "skipped" in r:
            continue
        assert r["settings"] == sv.VARIANTS[name]
        assert r["seed_stability"]["gap_women_minus_men"]["verdict"] in {"equal", "different", "inconclusive"}
        assert -1 <= r["vs_rq1"]["ari"] <= 1 and "prediction" not in r
        assert {"estimate", "lower", "upper"} <= set(r["fast_share_women_minus_men"])
    assert len(s["comparison"]) == sum("skipped" not in r for r in saved["variants"].values())


def test_cli_rejects_unknown_variant(tmp_path):
    import pytest
    common.fake_rq1_run(tmp_path / "rq1", n=30)
    with pytest.raises(SystemExit):
        sv.main(["--rq1", str(tmp_path / "rq1"), "--out", str(tmp_path / "o"), "--variants", "plain,nope"])


def _rq1_run_for_cohort(folder, patients, seed=0):
    """A made-up RQ1 run folder whose patients are the cohort of a made-up download."""
    rng = np.random.default_rng(seed)
    subjects = np.array(sorted(patients.index))
    fast = (subjects > subjects[len(subjects) // 2]).astype(int)
    D = len(ltjmm.OUTCOMES)
    slope = (0.01 + 0.03 * fast)[:, None] + rng.normal(0, 0.006, (len(subjects), D))
    folder.mkdir(parents=True)
    ltjmm.LTJMMResult(subjects, list(ltjmm.OUTCOMES), slope, rng.normal(0.2, 0.05, slope.shape),
                      rng.normal(0, 2, len(subjects)), {"rhat_max_all": 1.0}, "fake").save(folder / "ltjmm.npz")
    female = patients.loc[subjects, "female"].to_numpy(dtype=int)
    pd.DataFrame({C.ID: subjects, "subtype": fast, "fast": fast, "female": female}).to_csv(
        folder / "subtypes.csv", index=False)


def test_cli_with_data_dir_predicts_by_sex(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    _made_up_download(data, n=40)
    _rq1_run_for_cohort(tmp_path / "rq1", ppmi.load(data)["patients"])
    out = tmp_path / "out"
    s = sv.main(["--rq1", str(tmp_path / "rq1"), "--out", str(out), "--data-dir", str(data), "--quick",
                 "--variants", "plain,sexvader"])
    for name in ("plain", "sexvader"):
        r = s["variants"][name]
        if "skipped" in r or "prediction" not in r:
            continue                                   # a quick run can put everyone in one subtype
        lg = r["prediction"]["baseline"]["logistic"]
        assert {"auc_mean", "auc_women", "auc_men", "gap_women_minus_men"} <= set(lg) and "oof_prob" not in lg
    json.loads((out / "summary.json").read_text())


def test_cli_rejects_mismatched_data(tmp_path):
    import pytest
    data = tmp_path / "data"
    data.mkdir()
    _made_up_download(data, n=30)
    common.fake_rq1_run(tmp_path / "rq1", n=30)            # PATNO 1001... not in the download
    with pytest.raises(SystemExit):
        sv.main(["--rq1", str(tmp_path / "rq1"), "--out", str(tmp_path / "o"), "--data-dir", str(data), "--quick"])

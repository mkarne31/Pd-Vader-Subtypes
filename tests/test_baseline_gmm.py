"""GMM baseline (proposal baseline a): the severity-ordered GMM and the pipeline on made-up PPMI files."""
import json

import numpy as np
import pandas as pd

from src.data import ppmi
from src.pipelines import baseline_gmm as bg
from src.pipelines import common
from tests.test_rq1_pipeline import _made_up_download


def test_severity_gmm_puts_the_worse_cluster_last():
    rng = np.random.default_rng(0)
    n = 200
    severe = np.arange(n) < 60
    F = rng.normal(0, 0.3, (n, len(bg.FEATURES))) + np.where(severe, 2.0, 0.0)[:, None] * bg.SIGN[None, :]
    F[3, 1] = np.nan                                               # missing values are imputed
    m = bg.SeverityGMM(2, seed=1, signs=bg.SIGN).fit(F)
    lab = m.predict(F)
    assert np.array_equal(lab == 1, severe)
    p = m.predict_proba(F)
    assert np.array_equal(p.argmax(axis=1), lab) and np.allclose(p.sum(axis=1), 1)
    flipped = bg.SeverityGMM(2, seed=1, signs=-bg.SIGN).fit(F)     # opposite severity: order flips
    assert np.array_equal(flipped.predict(F) == 0, severe)


def test_pipeline_quick_with_rq1_and_rq2_files(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    _made_up_download(data, n=60)
    pts = ppmi.load(data)["patients"]
    rq1_dir = tmp_path / "rq1"
    common.fake_rq1_run(rq1_dir, subjects=pts.index.to_numpy(), female=pts["female"].to_numpy(), seed=3)
    rng = np.random.default_rng(0)
    rq2_oof = tmp_path / "oof_predictions.csv"
    pd.DataFrame({"PATNO": pts.index, "p_fast_baseline": rng.random(len(pts)),
                  "p_fast_followup": rng.random(len(pts))}).to_csv(rq2_oof, index=False)
    out = tmp_path / "out"
    s = bg.main(["--quick", "--folds", "2", "--ks", "2", "3", "--data-dir", str(data), "--rq1", str(rq1_dir),
                 "--rq2-oof", str(rq2_oof), "--out", str(out)])
    saved = json.loads((out / "summary.json").read_text())
    assert saved["n_patients"] == len(pts) and [r["k"] for r in saved["bic"]] == [2, 3]
    assert saved["bootstrap_stability"]["n_runs_ok"] >= 1
    assert saved["vs_vader"]["n_both"] == len(pts) and -1 <= saved["vs_vader"]["ari"] <= 1
    assert 0 <= saved["gmm_on_ltjmm_scores"]["fast_fraction"]["all"] <= 1
    assert set(saved["prognosis"]["pooled"]) == {"p_severe_gmm_baseline", "p_severe_gmm_followup",
                                                 "p_rapid_direct_baseline", "p_rapid_direct_followup"}
    assert "gmm_minus_vader_subtype" in saved["prognosis"]["paired"]["baseline"]
    oof = pd.read_csv(out / "oof_gmm.csv")
    assert (oof["fold"] >= 0).all() and oof["p_severe_gmm_baseline"].notna().all()
    assert s["sex"]["n_women"] == int(pts["female"].sum())


def test_folds_are_the_rq2_folds():
    """Same StratifiedKFold call as rq2_prognosis, so held-out sets match for the same patients and seed."""
    from sklearn.model_selection import StratifiedKFold
    ids = np.arange(100)
    female = (ids % 3 == 0).astype(int)
    a = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=1).split(ids, female))
    seen = []
    import src.pipelines.baseline_gmm as mod
    orig = mod.SeverityGMM

    class Spy(orig):
        def fit(self, F):
            seen.append(len(F))
            return super().fit(F)
    mod.SeverityGMM = Spy
    try:
        F = np.random.default_rng(0).normal(size=(100, len(bg.FEATURES)))
        change = np.random.default_rng(1).normal(size=100)
        _, fold_of = bg.crossfit({"baseline": F}, ids, female, change, 2, 5, 1, inner_repeats=2, log=lambda *x: None)
    finally:
        mod.SeverityGMM = orig
    for f, (_, te) in enumerate(a):
        assert (fold_of[te] == f).all()


def test_empty_feature_column_does_not_break_the_signs():
    """Review fix: a predictor with no values at all (e.g. never recorded at V04) must not crash the severity score."""
    rng = np.random.default_rng(0)
    F = rng.normal(size=(60, 2 * len(bg.FEATURES)))
    F[:, 3] = np.nan
    m = bg.SeverityGMM(2, seed=0, signs=bg.fs_signs("followup")).fit(F)
    assert m.predict_proba(F).shape == (60, 2) and np.isfinite(m.severity(F)).all()


def test_direct_model_training_labels_use_training_cutoff_only(monkeypatch):
    """Review fix: the rapid cut-off for the direct model's training labels comes from the training patients."""
    seen = []
    real = bg.rapid_progression

    def spy(change, train_mask=None, quantile=0.75):
        seen.append(train_mask)
        return real(change, train_mask=train_mask, quantile=quantile)

    monkeypatch.setattr(bg, "rapid_progression", spy)
    ids = np.arange(60)
    female = (ids % 3 == 0).astype(int)
    F = np.random.default_rng(0).normal(size=(60, len(bg.FEATURES)))
    change = np.random.default_rng(1).normal(size=60)
    bg.crossfit({"baseline": F}, ids, female, change, 2, 3, 1, inner_repeats=2, log=lambda *x: None)
    assert len(seen) == 3 and all(m is not None and m.sum() == 40 for m in seen)

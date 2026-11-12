"""Tests of the RQ2 pipeline: fold logic with a fake LTJMM fit (no Stan), and the whole CLI with the quick Stan fit."""
import json

import numpy as np
import pandas as pd

from src.eval.crossfit import rapid_progression
from src.ltjmm import ltjmm
from src.pipelines import rq2_prognosis as rq2
from tests.test_rq1_pipeline import _made_up_download

PROB_COLS = list(rq2.PROBS)


def test_rapid_labelling_top_quartile_and_nan():
    change = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, np.nan])
    r = rapid_progression(change)
    assert np.nansum(r) == 2 and r[6] == 1 and r[7] == 1 and r[5] == 0 and np.isnan(r[8])


def test_enrichment():
    rapid = np.array([1, 1, 0, 0, 0, 0, 0, 0, 0, 0])
    p = np.linspace(1, 0, 10)
    e = rq2.enrichment(rapid, p)
    assert e["n_top"] == 3 and np.isclose(e["rapid_share_in_top"], 2 / 3) and np.isclose(e["base_rate"], 0.2)


def _fake_fit_factory(calls, n):
    def fake_fit(long, patients, outcomes=None, seed=1, output_dir=None, **mcmc):
        subjects = np.array(sorted(patients.index))
        calls.append(set(long["PATNO"]) | set(subjects))
        rng = np.random.default_rng(len(calls))
        D = len(ltjmm.OUTCOMES)
        fast = (subjects > n // 2).astype(float)
        slope = (0.3 + 1.5 * fast)[:, None] + rng.normal(0, 0.05, (len(subjects), D))
        diag = {**mcmc, "seed": seed, "rhat_max_all": 1.01, "rhat_max_population": 1.01, "rhat_ok": True,
                "n_divergent": 0, "elapsed_minutes": 0.0}
        return ltjmm.LTJMMResult(subjects, list(ltjmm.OUTCOMES), slope, np.zeros_like(slope),
                                 rng.normal(0, 0.3, len(subjects)), diag,
                                 ltjmm.build_stan_input(long, patients).data_hash)
    return fake_fit


def test_fold_logic_with_fake_ltjmm(tmp_path, monkeypatch):
    data = tmp_path / "data"
    data.mkdir()
    _made_up_download(data, n=40)
    calls = []
    monkeypatch.setattr(rq2.ltjmm, "fit", _fake_fit_factory(calls, 40))
    out = tmp_path / "out"
    rq1_csv = tmp_path / "rq1.csv"
    pd.DataFrame({"PATNO": range(1, 41), "subtype": [int(p > 20) for p in range(1, 41)]}).to_csv(rq1_csv, index=False)
    summary = rq2.main(["--quick", "--folds", "2", "--data-dir", str(data), "--out", str(out),
                        "--rq1-subtypes", str(rq1_csv)])

    oof = pd.read_csv(out / "oof_predictions.csv")
    assert len(calls) == 2
    for f in (0, 1):
        held_out = set(oof.loc[oof["fold"] == f, "PATNO"])
        assert held_out and not (calls[f] & held_out), "a held-out patient reached ltjmm.fit"
    scored = oof[oof["rapid"].notna()]
    assert len(scored) > 0 and scored[PROB_COLS].notna().all().all()
    assert (oof["fold"] >= 0).all()

    for key in ("settings", "cohort_steps", "outcome", "folds", "pooled", "comparison"):
        assert key in summary
    assert len(summary["folds"]) == 2 and all("ari_vs_rq1" in r for r in summary["folds"])
    assert all(np.isfinite(r["train_rapid_cutoff_per_year"]) for r in summary["folds"])
    assert all(r["ari_vs_rq1"]["n_common"] > 0 for r in summary["folds"])
    assert set(summary["pooled"]) == set(PROB_COLS)
    assert {"auc_overall", "auc_women", "auc_men", "gap_women_minus_men", "enrichment"} <= set(
        summary["pooled"]["p_fast_baseline"])
    assert len(summary["comparison"]) == 2 and {"metric", "subtype_mediated", "direct"} <= set(summary["comparison"][0])
    assert summary["outcome"]["n_outcome"] == len(scored)
    assert set(summary["paired_tests"]) == {f"{a}_minus_{b}" for a, b in rq2.PAIRS}
    assert set(summary["calibration"]) == {"p_rapid_direct_baseline", "p_rapid_direct_followup"}
    assert set(summary["risk_by_predicted_subtype"]["p_fast_baseline"]) == {"all", "women", "men"}
    json.loads((out / "summary.json").read_text())      # valid JSON (no NaN)
    assert (out / "fold0" / "ltjmm.npz").exists() and (out / "run.log").exists()

    # rerun: caches are reused, so the fake fit is not called again
    s2 = rq2.main(["--quick", "--folds", "2", "--data-dir", str(data), "--out", str(out)])
    assert len(calls) == 2 and [r["ltjmm"]["cache_status"] for r in s2["folds"]] == ["loaded", "loaded"]


def test_end_to_end_quick_real_stan(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    _made_up_download(data, n=40)
    out = tmp_path / "out"
    argv = ["--quick", "--folds", "2", "--data-dir", str(data), "--out", str(out)]
    s = rq2.main(argv)
    assert (out / "summary.json").exists() and (out / "oof_predictions.csv").exists()
    for f in (0, 1):
        assert (out / f"fold{f}" / "ltjmm.npz").exists()
    assert all(r["ltjmm"]["cache_status"].startswith("refit") for r in s["folds"])
    json.loads((out / "summary.json").read_text())
    s2 = rq2.main(argv)
    assert [r["ltjmm"]["cache_status"] for r in s2["folds"]] == ["loaded", "loaded"]


def test_ltjmm_choices():
    assert rq2.build_parser().parse_args([]).ltjmm == "light"
    assert rq2.build_parser().parse_args(["--ltjmm", "fast"]).ltjmm == "fast"
    assert rq2.FAST_MCMC == dict(chains=4, iter_warmup=1000, iter_sampling=1000, thin=4)


def test_rescore_adds_paired_tests_to_an_existing_run(tmp_path):
    """--rescore reads oof_predictions.csv and summary.json only (no data folder, no LTJMM)."""
    rng = np.random.default_rng(0)
    n = 200
    rapid = (rng.random(n) < 0.25).astype(float)
    rapid[:10] = np.nan                                  # patients without an outcome are skipped
    female = (rng.random(n) < 0.35).astype(int)
    base = np.nan_to_num(rapid)
    oof = {"PATNO": np.arange(n), "fold": np.arange(n) % 5, "female": female, "change_per_year": rng.normal(size=n),
           "rapid": rapid}
    for i, name in enumerate(PROB_COLS):
        oof[name] = 1 / (1 + np.exp(-(0.5 * (i + 1) * base + rng.normal(size=n))))
    out = tmp_path / "rq2"
    out.mkdir()
    pd.DataFrame(oof).to_csv(out / "oof_predictions.csv", index=False)
    (out / "summary.json").write_text(json.dumps({"pooled": {"kept": True}}))
    s = rq2.main(["--rescore", "--out", str(out)])
    saved = json.loads((out / "summary.json").read_text())
    assert saved["pooled"] == {"kept": True} and "rescored" in saved
    pair = saved["paired_tests"]["p_fast_baseline_minus_p_rapid_direct_baseline"]
    assert pair["delong"]["n_pos"] + pair["delong"]["n_neg"] == n - 10
    assert pair["delong"]["difference"] < 0                # the direct scores carry more signal here
    assert s["calibration"]["p_rapid_direct_followup"]["women"]["n"] == int((female[10:] == 1).sum())

"""RQ4 tests: the Fereshtehnejad rule, the RBDSQ score, and the pipeline on made-up PPMI-format
files (no real data)."""
import json

import numpy as np
import pandas as pd

from src.data import ppmi_config as C
from src.eval import rule_based as R
from src.pipelines import rq4_rule_based as rq4
from tests.test_ppmi import write_ppmi

CUTS = {"motor": 30.0, "moca": 25.0, "rbd": 5.0, "scopa": 10.0}


def classify_one(motor, moca, rbd, scopa):
    labels, _ = R.classify(np.array([motor], float), np.array([moca], float),
                           np.array([rbd], float), np.array([scopa], float), cuts=CUTS)
    return labels[0]


def test_rule_cases():
    assert classify_one(20, 28, 2, 5) == R.MILD                 # everything below the cut-offs
    assert classify_one(40, 20, 2, 5) == R.DIFFUSE              # severe motor + poor cognition
    assert classify_one(20, 20, 8, 15) == R.DIFFUSE             # all three non-motor severe
    assert classify_one(40, 28, 2, 5) == R.INTERMEDIATE         # severe motor only
    assert classify_one(20, 28, 8, 5) == R.INTERMEDIATE         # one non-motor severe only
    assert classify_one(30, 28, 2, 5) == R.INTERMEDIATE         # motor exactly at the cut-off


def test_rule_with_missing_scores():
    assert classify_one(40, np.nan, 8, np.nan) == R.DIFFUSE      # already decided
    assert classify_one(20, np.nan, 2, 5) == R.UNCLASSIFIED      # could be mild or intermediate
    assert classify_one(np.nan, 28, 8, 5) == R.UNCLASSIFIED      # could be diffuse or intermediate
    assert classify_one(30, np.nan, 5, 10) == R.INTERMEDIATE     # all known at cut-off: neither mild nor diffuse


def test_cutoffs_use_low_moca():
    c = R.cutoffs(np.arange(100.0), np.arange(100.0), np.arange(100.0), np.arange(100.0))
    assert c["motor"] > 70 and c["moca"] < 30


def test_rbdsq_total():
    row = {c: 0 for c in C.RBD_CORE_ITEMS}
    df = pd.DataFrame([
        {**row, "DRMVIVID": 1, "DRMFIGHT": 1},                     # 2 core points
        {**row, "DRMVIVID": 1, "PARKISM": 1, "RLS": 1},            # 1 core + 1 for any disease = 2
        {**row, "DRMVIVID": np.nan},                               # core item missing -> NaN
        {c: 1 for c in C.RBD_CORE_ITEMS + C.RBD_NEURO_ITEMS},      # maximum
    ])
    total = R.rbdsq_total(df, C.RBD_CORE_ITEMS, C.RBD_NEURO_ITEMS).tolist()
    assert total[:2] == [2.0, 2.0] and np.isnan(total[2]) and total[3] == C.RBD_MAX


def _download(folder, n=40, seed=0):
    rng = np.random.default_rng(seed)
    patients = {p: {"sex": int(rng.random() > 0.35)} for p in range(1, n + 1)}

    def vary(rows):                       # make baseline scores differ between patients
        for key, col, lo, hi in [("p2", "NP2PTOT", 0, 20), ("p3", "NP3TOT", 5, 40), ("moca", "MCATOT", 20, 30)]:
            for r in rows[key]:
                r[col] = int(rng.integers(lo, hi))
        for r in rows["scopa"]:
            r["SCAU1"] = int(rng.integers(0, 4))

    write_ppmi(folder, patients, patch=vary)
    rbd = []
    for p in patients:
        items = {c: int(rng.random() < 0.3) for c in C.RBD_CORE_ITEMS}
        rbd.append({"PATNO": p, "EVENT_ID": "BL", "INFODT": "06/2011", **items,
                    **{c: 0 for c in C.RBD_NEURO_ITEMS}})
    pd.DataFrame(rbd).to_csv(folder / "REM_Sleep_Behavior_Disorder_Screening_Questionnaire_29Oct2026.csv", index=False)
    return patients


def test_pipeline_end_to_end(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    patients = _download(data)
    rng = np.random.default_rng(1)
    vader = tmp_path / "subtypes.csv"
    pd.DataFrame({C.ID: list(patients), "fast": rng.integers(0, 2, len(patients))}).to_csv(vader, index=False)

    summary, rows = rq4.run(data, vader, n_boot=50, log=lambda *a: None)
    json.dumps(rq4._jsonable(summary), allow_nan=False)                 # valid JSON
    assert summary["n_patients"] == len(patients) == len(rows)
    assert summary["n_classified"] > 0
    assert set(rows["rule_subtype"]) <= set(R.ORDER + [R.UNCLASSIFIED])
    cmp_ = summary["comparison"]
    assert cmp_["n_both"] == summary["n_classified"]
    d = cmp_["rule_minus_vader_sex_gap"]
    assert d["lower"] <= d["estimate"] <= d["upper"]
    t = summary["tie_sensitivity"]
    assert t["other_rule"] == "mild" and "rule_subtype_ties_mild" in rows.columns
    assert t["fereshtehnejad_2017_ppmi"]["n"] == 421
    assert t["n_patients_changing_subtype"] == int((rows["rule_subtype"] != rows["rule_subtype_ties_mild"]).sum())
    s2, rows2 = rq4.run(data, vader, n_boot=20, ties="mild", log=lambda *a: None)
    assert (rows2["rule_subtype"] == rows["rule_subtype_ties_mild"]).all()


def test_pipeline_without_vader(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    _download(data, seed=2)
    summary, _ = rq4.run(data, tmp_path / "missing.csv", n_boot=20, log=lambda *a: None)
    assert "comparison" not in summary


def test_small_cells_hidden():
    assert rq4.small(3) == "<5" and rq4.small(0) == 0 and rq4.small(12) == 12


def test_tie_rule_moves_patients_between_mild_and_intermediate_only():
    cuts = CUTS
    one = lambda ties, *x: R.classify(*(np.array([v], float) for v in x), cuts=cuts, ties=ties)[0][0]  # noqa: E731
    assert one("intermediate", 30, 28, 2, 5) == R.INTERMEDIATE          # motor exactly at the cut-off
    assert one("mild", 30, 28, 2, 5) == R.MILD
    assert one("mild", 20, 25, 5, 10) == R.MILD                          # every score at its cut-off
    assert one("mild", 40, 28, 2, 5) == R.INTERMEDIATE                   # severe motor stays intermediate
    assert one("mild", 40, 20, 2, 5) == R.DIFFUSE
    assert one("mild", 30, np.nan, 2, 5) == R.UNCLASSIFIED               # mild or intermediate (MoCA decides)
    assert one("mild", 20, np.nan, 2, 5) == R.UNCLASSIFIED               # mild or intermediate: undecided
    rng = np.random.default_rng(0)
    x = [rng.integers(0, 10, 300).astype(float) for _ in range(4)]
    a, c = R.classify(*x, ties="intermediate")
    b, _ = R.classify(*x, ties="mild")
    assert np.array_equal(a == R.DIFFUSE, b == R.DIFFUSE)
    assert (b == R.MILD).sum() > (a == R.MILD).sum()
    assert sum(R.at_cutoff(*x, c).values()) > 0
    import pytest
    with pytest.raises(ValueError):
        R.classify(*x, ties="other")

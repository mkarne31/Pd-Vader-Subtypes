"""describe_subtypes tests: Kaplan-Meier and log-rank against hand-computed values and scipy, small-cell hiding,
LEDD at fixed times, and the pipeline on made-up PPMI-format files (no real data)."""
import json

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from src.data import ppmi_config as C
from src.pipelines import describe_subtypes as D
from tests.test_ppmi import EVENTS, write_ppmi


def test_kaplan_meier_and_logrank_by_hand():
    # group A: events at 1 and 3; group B: events at 2 and 4
    t = np.array([1.0, 3.0, 2.0, 4.0])
    e = np.ones(4)
    g = np.array(["A", "A", "B", "B"], dtype=object)
    km = D.kaplan_meier(t[:2], e[:2])
    assert km["survival"].tolist() == [0.5, 0.0] and km["at_risk"].tolist() == [2, 1]
    r = D.logrank(t, e, g)
    # O_A - E_A = 2 - (1/2 + 1/3 + 1/2) = 2/3; V = 1/4 + 2/9 + 1/4 = 13/18; chi2 = (4/9) / (13/18) = 8/13
    assert np.isclose(r["chi2"], 8 / 13) and r["df"] == 1
    assert np.isclose(r["p"], stats.chi2.sf(8 / 13, 1))


def test_km_and_logrank_match_scipy_with_censoring():
    rng = np.random.default_rng(0)
    t = np.round(rng.exponential(2.0, 80), 1) + 0.1
    e = (rng.random(80) < 0.7).astype(float)
    g = np.where(np.arange(80) < 40, "x", "y").astype(object)
    ours = D.logrank(t, e, g)
    xs = stats.CensoredData(uncensored=t[(g == "x") & (e == 1)], right=t[(g == "x") & (e == 0)])
    ys = stats.CensoredData(uncensored=t[(g == "y") & (e == 1)], right=t[(g == "y") & (e == 0)])
    assert np.isclose(ours["p"], stats.logrank(xs, ys).pvalue, rtol=1e-6)
    km = D.kaplan_meier(t[g == "x"], e[g == "x"])
    sf = stats.ecdf(xs).sf
    for u in (0.5, 1.0, 2.0, 3.5):
        assert np.isclose(D.km_survival_at(km, u), sf.evaluate(u))


def test_logrank_three_groups_runs():
    rng = np.random.default_rng(1)
    t = rng.exponential(1.0, 90)
    e = np.ones(90)
    g = np.repeat(np.array(["a", "b", "c"], dtype=object), 30)
    r = D.logrank(t, e, g)
    assert r["df"] == 2 and 0 <= r["p"] <= 1


def test_small_cells_hidden():
    assert D.describe_continuous([1.0, 2.0, 3.0])["summary"] == "n<5"
    assert D.describe_continuous([])["summary"] == "-"
    b = D.describe_binary([1, 1, 0, 0, 0, 0, 0, 0])               # 2 of 8: count hidden
    assert b["count"] == "<5" and "pct" not in b
    assert D.describe_binary([1] * 6 + [0] * 6)["summary"] == "6 (50.0%)"
    c = D.describe_binary([1] * 6 + [0] * 4)                       # 4 of 10 would follow by subtraction
    assert c["hidden"] and c["summary"] == ">5 of 10" and "pct" not in c
    assert D.smd([1.0] * 4, [2.0] * 10, False) is None            # fewer than 5 women
    s = D.km_summary(np.array([1.0, 2.0, 3.0]), np.ones(3))
    assert s["n"] == "<5" and "median_years" not in s
    # 6 patients, all treated at 1 year: nobody left at risk at 2 years -> hidden
    s = D.km_summary(np.ones(6), np.ones(6))
    assert s["median_years"] == 1.0 and s["pct_treated_1y"] == 100.0 and s["pct_treated_2y"] is None
    # 20 patients, 3 treated by year 1: the % would reveal the 3, so it is hidden
    t = np.r_[[0.5, 0.8, 0.9], np.full(17, 4.0)]
    s = D.km_summary(t, np.r_[np.ones(3), np.zeros(17)])
    assert s["pct_treated_1y"] is None and s["n_treated"] == "<5" and s["at_risk_1y"] == 17


def test_table1_hides_small_group_and_smd():
    rng = np.random.default_rng(2)
    n = 40
    labels = np.array(["a"] * 37 + ["b"] * 3, dtype=object)
    female = (np.arange(n) % 2).astype(int)
    df = pd.DataFrame({"x": rng.normal(size=n) + 2 * female})
    wide, struct = D.table1(df, labels, female, ["a", "b"], [("x", "continuous", "x")])
    assert wide.loc["n patients", "b | all"].startswith("hidden")       # b has 3 patients
    assert wide.loc["n patients", "a | all"].startswith("hidden")       # 37 = 40 - 3: hidden too
    assert wide.loc["x", "b | all"] == "n<5"
    assert "n" not in struct["x"]["cells"]["a | all"]                   # n dropped, median kept
    df["y"] = (np.arange(n) < 20).astype(float)                         # binary row with a small cell
    _, st = D.table1(df, labels, female, ["a", "b"], [("y", "binary", "y")])
    assert all(c["hidden"] for c in st["y"]["cells"].values())
    assert struct["x"]["smd_women_minus_men"]["a"] > 1.0            # planted: women higher
    assert struct["x"]["smd_women_minus_men"]["b"] is None


def test_ledd_at_with_comt_and_followup():
    led = pd.DataFrame({C.ID: [1, 1, 2],
                        D.LEDD_DRUG_COL: ["Carbidopa/Levodopa", "Entacapone", "Pramipexole"],
                        D.LEDD_VALUE_COL: ["300", "LD x 0.33", "100"],
                        D.LEDD_START_COL: ["06/2011", "01/2013", "01/2014"],
                        D.LEDD_STOP_COL: [None, "12/2013", None]})
    clean = D.prepare_ledd(led)
    assert clean.attrs["n_comt_rows"] == 1
    bl = pd.Series(pd.to_datetime(["2011-06-01", "2011-06-01", "2011-06-01"]), index=[1, 2, 3])
    v = D.ledd_at(clean, bl)
    assert np.allclose(v[0], [300, 300 + 0.33 * 300, 300])
    assert np.allclose(v[1], [0, 0, 100]) and np.allclose(v[2], 0)
    table = D.ledd_analysis(np.vstack([v] * 4), np.array([3.0] * 6 + [1.0] * 6), np.array(["a"] * 12, dtype=object),
                            np.array([1, 0] * 6), ["a"])
    y3 = table[(table["year"] == 3) & (table["group"] == "all | all")].iloc[0]
    assert y3["n_followed"] == 6                                      # patients followed >= 2.75 years only


def _download_with_treatment(folder, n=60, seed=0):
    """Fast patients (PATNO % 3 == 0) start treatment at V04 (1 year), the others at V08 (3 years) or never."""
    rng = np.random.default_rng(seed)
    patients = {p: {"sex": int(rng.random() > 0.35)} for p in range(1, n + 1)}
    start = {p: (2 if p % 3 == 0 else (4 if p % 2 == 0 else None)) for p in patients}   # index into EVENTS

    def patch(rows):
        keep = []
        for r in rows["p3"]:
            i = EVENTS.index(r["EVENT_ID"])
            treated = start[r["PATNO"]] is not None and i >= start[r["PATNO"]]
            if r["PDSTATE"] == "ON" and not treated:
                continue
            r["PDTRTMNT"] = int(treated)
            r["NP3TOT"] = int(rng.integers(10, 40))
            keep.append(r)
        rows["p3"][:] = keep

    write_ppmi(folder, patients, patch=patch)
    pd.DataFrame([{"PATNO": p, "EVENT_ID": "SC", "EDUCYRS": int(rng.integers(8, 20))} for p in patients]).to_csv(
        folder / "Socio-Economics_29Oct2026.csv", index=False)
    led = []
    for p, s in start.items():
        if s is not None:
            led.append({"PATNO": p, "EVENT_ID": "LOG", "LEDTRT": "Sinemet", "LEDD": 300,
                        "STARTDT": "06/2012" if s == 2 else "06/2014", "STOPDT": ""})
    pd.DataFrame(led).to_csv(folder / "LEDD_Concomitant_Medication_Log_29Oct2026.csv", index=False)
    labels = pd.DataFrame({C.ID: list(patients), "fast": [int(p % 3 == 0) for p in patients]})
    return patients, labels


def test_pipeline_end_to_end(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    patients, labels = _download_with_treatment(data)
    lab = tmp_path / "subtypes.csv"
    labels.to_csv(lab, index=False)
    out = tmp_path / "out"
    summary = D.main(["--data-dir", str(data), "--labels", str(lab), "--out", str(out)])

    for f in ("summary.json", "table1.csv", "treatment.csv", "ledd.csv", "run.log"):
        assert (out / f).exists(), f
    json.loads((out / "summary.json").read_text())
    assert summary["labels"]["groups"] == ["slow", "fast"]
    assert summary["labels"]["n_labelled"] == len(patients)
    assert "education_years" in summary["table1"]
    g = summary["treatment"]["groups"]
    assert g["fast | all"]["median_years"] == pytest.approx(1.0)
    assert g["slow | all"]["median_years"] == pytest.approx(3.0)
    assert g["fast | all"]["pct_treated_1y"] == 100.0
    lr = {t["comparison"]: t for t in summary["treatment"]["logrank"]}
    assert lr["subtypes, all patients"]["p"] < 0.001
    assert summary["ledd"]["found"] and summary["ledd"]["n_rows_used"] > 0
    led = pd.read_csv(out / "ledd.csv")
    y2 = led[(led["year"] == 2) & (led["group"] == "fast | all")].iloc[0]
    assert y2["ledd_all"].startswith("300.0")                         # every fast patient on 300 at 2 years
    table = pd.read_csv(out / "table1.csv", index_col=0)
    assert "fast | women" in table.columns and "SMD W-M | fast" in table.columns
    assert "PATNO" not in table.columns and len(pd.read_csv(out / "treatment.csv")) == 9


def test_rule_labels_and_unclassified(tmp_path):
    f = tmp_path / "rule.csv"
    pd.DataFrame({C.ID: [1, 2, 3, 4], "rule_subtype": ["intermediate", "diffuse_malignant", "unclassified",
                                                        "mild_motor_predominant"]}).to_csv(f, index=False)
    lab, order = D.read_labels(f, "rule_subtype")
    assert order == ["mild_motor_predominant", "intermediate", "diffuse_malignant"]
    assert pd.isna(lab.loc[3]) and lab.loc[2] == "diffuse_malignant"


def test_list_columns_prints_names_only(tmp_path, capsys):
    data = tmp_path / "data"
    data.mkdir()
    _download_with_treatment(data, n=12)
    D.main(["--data-dir", str(data), "--list-columns"])
    text = capsys.readouterr().out
    assert "LEDTRT" in text and "EDUCYRS" in text
    assert "Sinemet" not in text and "06/2012" not in text


def test_smd_ignores_float_noise():
    a = np.full(10, 60.91666666666667) + np.r_[1e-14, np.zeros(9)]
    assert D.smd(a, np.full(10, 60.91666666666667), False) == 0.0


def test_inestimable_logrank_is_logged_not_crashed(tmp_path, monkeypatch):
    """Review fix: a log-rank test without any treatment start (chi2 None) must not crash the log line."""
    data = tmp_path / "data"
    data.mkdir()
    _, labels = _download_with_treatment(data)
    lab = tmp_path / "subtypes.csv"
    labels.to_csv(lab, index=False)
    real = D.treatment_analysis

    def no_events(time, event, *a, **k):
        groups, tests = real(time, event, *a, **k)
        return groups, tests + [{"comparison": "forced", "chi2": None, "df": 1, "p": None}]

    monkeypatch.setattr(D, "treatment_analysis", no_events)
    lines = []
    D.run(data, lab, log=lines.append)
    assert any("forced: not estimable" in line for line in lines)

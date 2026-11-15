"""RQ3 tests: value parsing, regression helpers, and the pipeline on made-up PPMI-format files."""
import json

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from src.data import ppmi_config as C
from src.eval import regression as reg
from src.pipelines import rq3_biomarkers as rq3
from tests.test_rq4 import _download


def test_parse_value():
    assert rq3.parse_value("12.5") == (12.5, False)
    assert rq3.parse_value("<200") == (200.0, True)
    assert rq3.parse_value(">1700") == (1700.0, True)
    assert np.isnan(rq3.parse_value("below detection")[0])


def test_ols_matches_lstsq():
    rng = np.random.default_rng(0)
    X = np.column_stack([np.ones(200), rng.normal(size=(200, 2))])
    y = X @ [1.0, 2.0, -0.5] + rng.normal(size=200)
    fit = reg.ols(y, X)
    assert np.allclose(fit["coef"], np.linalg.lstsq(X, y, rcond=None)[0])
    c = reg.contrast(fit, [0, 1, 0])
    assert c["lower"] < 2.0 < c["upper"]


def test_logit_matches_sklearn():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(500, 2))
    y = (rng.random(500) < 1 / (1 + np.exp(-(0.3 + x @ [1.0, -0.7])))).astype(float)
    fit = reg.logit(y, np.column_stack([np.ones(500), x]))
    sk = LogisticRegression(C=np.inf).fit(x, y)
    assert fit["converged"]
    assert np.allclose(fit["coef"], [sk.intercept_[0], *sk.coef_[0]], atol=1e-3)


def test_bh_fdr():
    q = reg.bh_fdr([0.01, 0.04, 0.03, np.nan])
    assert np.allclose(q[:3], [0.03, 0.04, 0.04]) and np.isnan(q[3])


def _bio_files(folder, patients, labels, seed=0):
    """Long-format biospecimen file: p-tau higher in severe WOMEN only; Abeta42 no effect.
    SAA mostly positive. Also a rule_subtypes-style labels file."""
    rng = np.random.default_rng(seed)
    rows, saa = [], []
    for p, s in patients.items():
        female = s["sex"] == 0
        sev = labels[p]
        ptau = np.exp(2.5 + (0.6 if (sev and female) else 0) + rng.normal(0, 0.3))
        rows += [{"PATNO": p, "CLINICAL_EVENT": "BL", "TYPE": "Cerebrospinal Fluid", "TESTNAME": "pTau",
                  "TESTVALUE": f"{ptau:.2f}"},
                 {"PATNO": p, "CLINICAL_EVENT": "BL", "TYPE": "Cerebrospinal Fluid", "TESTNAME": "ABeta 1-42",
                  "TESTVALUE": f"{800 + rng.normal(0, 150):.1f}"},
                 {"PATNO": p, "CLINICAL_EVENT": "BL", "TYPE": "Serum", "TESTNAME": "NfL",
                  "TESTVALUE": "<5" if rng.random() < 0.05 else f"{np.exp(2.3 + rng.normal(0, .4)):.2f}"}]
        saa.append({"PATNO": p, "CLINICAL_EVENT": "BL", "SAA_Status": "Positive" if rng.random() < 0.8 else "Negative"})
    pd.DataFrame(rows).to_csv(folder / "Current_Biospecimen_Analysis_Results_29Oct2026.csv", index=False)
    pd.DataFrame(saa).to_csv(folder / "SAA_Biospecimen_Analysis_Results_29Oct2026.csv", index=False)


def test_pipeline_finds_planted_interaction(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    patients = _download(data, n=300, seed=4)
    rng = np.random.default_rng(5)
    labels = {p: int(rng.random() < 0.4) for p in patients}
    _bio_files(data, patients, labels)
    lab_file = tmp_path / "subtypes.csv"
    pd.DataFrame({C.ID: list(labels), "fast": list(labels.values())}).to_csv(lab_file, index=False)

    summary, rows = rq3.run(data, "vader", lab_file, log=lambda *a: None)
    json.dumps(rq3._jsonable(summary), allow_nan=False)
    b = summary["biomarkers"]
    assert b["csf_ptau"]["interaction"]["p"] < 0.01            # planted: women only
    assert b["csf_ptau"]["in_women"]["exp_estimate"] > 1.4
    assert b["csf_ptau"]["in_men"]["lower"] < 0 < b["csf_ptau"]["in_men"]["upper"]
    assert b["csf_abeta42"]["interaction"]["p"] > 0.01          # no effect planted
    assert b["serum_nfl"]["source"]["n_censored_rows"] > 0
    assert "overall" in b["saa_positive"] or "skipped" in b["saa_positive"]
    assert all("p_fdr" in b[n]["interaction"] for n in b if "interaction" in b[n])
    assert len(rows) == summary["n_patients"]
    table = rq3.results_table(summary)
    assert set(table["biomarker"]) == set(b)


def test_rule_labels_drop_unclassified(tmp_path):
    f = tmp_path / "rule_subtypes.csv"
    pd.DataFrame({C.ID: [1, 2, 3], "rule_subtype": ["diffuse_malignant", "intermediate", "unclassified"]}).to_csv(f, index=False)
    lab, _ = rq3.load_labels("rule", f)
    assert lab.loc[1] == 1 and lab.loc[2] == 0 and np.isnan(lab.loc[3])


def test_constant_covariates_are_dropped():
    rng = np.random.default_rng(2)
    n = 400
    s, f = rng.integers(0, 2, n).astype(float), rng.integers(0, 2, n).astype(float)
    y = (rng.random(n) < 0.8).astype(float)
    age = np.full(n, 60.9166666) + 1e-14 * rng.normal(size=n)     # float noise only
    res = rq3.analyse(y, s, f, age, np.full(n, 0.4), binary=True, log_scale=False)
    assert "skipped" not in res and res["covariates_used"] == 0


def test_list_tests_shows_cohort_assays_by_project(tmp_path):
    """--list-tests: cohort baseline counts only, candidate assays with project / units / censored counts,
    small cells hidden, lipids and SNPs left out, no measured values printed, SAA by sample type."""
    from src.data import ppmi
    data = tmp_path / "data"
    data.mkdir()
    _download(data, n=40, seed=6)
    cohort = list(ppmi.load(data)["patients"].index)
    rows = []
    for i, p in enumerate(cohort):
        base = {"PATNO": p, "CLINICAL_EVENT": "BL"}
        rows += [{**base, "TYPE": "Cerebrospinal Fluid", "TESTNAME": "ABeta42", "TESTVALUE": "812.3",
                  "UNITS": "pg/mL", "PROJECTID": 177},
                 {**base, "TYPE": "Cerebrospinal Fluid", "TESTNAME": "ABeta40", "TESTVALUE": "9123.4",
                  "UNITS": "pg/mL", "PROJECTID": 177},
                 {**base, "TYPE": "Plasma", "TESTNAME": "NFL", "TESTVALUE": "<5" if i < 6 else "11.5",
                  "UNITS": "pg/mL", "PROJECTID": 200},
                 {**base, "TYPE": "Serum", "TESTNAME": "PlsEtn 18:0/22:6", "TESTVALUE": "1.0",
                  "UNITS": "uM", "PROJECTID": 300},
                 {**base, "TYPE": "DNA", "TESTNAME": "rs823118", "TESTVALUE": "1", "UNITS": "", "PROJECTID": 400},
                 {**base, "TYPE": "Cerebrospinal Fluid", "TESTNAME": "LAB_QC_FLAG", "TESTVALUE": "PASS",
                  "UNITS": "", "PROJECTID": 177},
                 # a protein ID containing "QC" with a measured value: must never be printed (15 Nov leak)
                 {**base, "TYPE": "Plasma", "TESTNAME": "AKAP4 (UniProt:Q5JQC9)", "TESTVALUE": f"6.08{i}7426",
                  "UNITS": "Relative Autoantigen Quantity", "PROJECTID": 256},
                 # a numeric value in a QC-flag row: must not be printed either
                 {**base, "TYPE": "Cerebrospinal Fluid", "TESTNAME": "LAB_QC_FLAG", "TESTVALUE": f"7.3{i}1",
                  "UNITS": "", "PROJECTID": 178}]
        if i < 3:                                       # only 3 patients: must be hidden
            rows.append({**base, "TYPE": "Cerebrospinal Fluid", "TESTNAME": "pTau", "TESTVALUE": "20.1",
                         "UNITS": "pg/mL", "PROJECTID": 125})
    rows.append({"PATNO": 99999, "CLINICAL_EVENT": "BL", "TYPE": "Cerebrospinal Fluid",   # not in the cohort
                 "TESTNAME": "tTau", "TESTVALUE": "200", "UNITS": "pg/mL", "PROJECTID": 125})
    pd.DataFrame(rows).to_csv(data / "Current_Biospecimen_Analysis_Results_11Nov2026.csv", index=False)
    pd.DataFrame([{"PATNO": p, "CLINICAL_EVENT": "BL", "TYPE": "Cerebrospinal Fluid", "SAAMethod": "RT-QuIC",
                   "SAA_Type": "Type 1", "PROJECTID": 500, "SAA_Status": "Positive"} for p in cohort]).to_csv(
        data / "SAA_Biospecimen_Analysis_Results_11Nov2026.csv", index=False)

    lines = []
    rq3.list_tests(data, log=lines.append)
    text = "\n".join(lines)
    n = len(cohort)
    line = next(l for l in lines if "| ABeta40 |" in l)
    assert line.strip().startswith("Cerebrospinal Fluid | ABeta40 | 177 | pg/mL") and f"| {n} | 0 |" in line
    assert line.endswith(rq3._matched_by("Cerebrospinal Fluid", "ABeta40"))
    assert any("| NFL |" in l and f"| {n} | 6 |" in l for l in lines)       # 6 censored values counted
    assert any("| pTau |" in l and "| <5 |" in l for l in lines)            # small cell hidden
    assert "tTau" not in text                                              # only cohort patients
    assert "PlsEtn" not in text and "rs823118" not in text                 # not candidate assays
    assert f"QC flag LAB_QC_FLAG | 177 | PASS: {n} patients" in text
    assert "UniProt" not in text and "6.08" not in text                     # no protein IDs, no their values
    assert "7.3" not in text                                               # numeric QC values never printed
    assert f"Cerebrospinal Fluid | RT-QuIC | Type 1 | 500 | Positive | {n}" in text
    assert "812.3" not in text and "9123.4" not in text                    # no measured values


def _multi_panel_file(folder, cohort):
    """Two CSF p-tau panels (the bigger one should win), ABeta40 next to ABeta42, plasma and serum NfL, a QC
    flag, and SAA in CSF plus skin (skin must be ignored)."""
    rows, saa = [], []
    for i, p in enumerate(cohort):
        base = {"PATNO": p, "CLINICAL_EVENT": "BL"}
        csf = {**base, "TYPE": "Cerebrospinal Fluid"}
        rows += [{**csf, "TESTNAME": "ABeta42", "TESTVALUE": "800", "PROJECTID": 177, "UNITS": "pg/mL"},
                 {**csf, "TESTNAME": "ABeta40", "TESTVALUE": "9000", "PROJECTID": 177, "UNITS": "pg/mL"},
                 {**csf, "TESTNAME": "pTau181", "TESTVALUE": "20", "PROJECTID": 177, "UNITS": "pg/mL"},
                 {**base, "TYPE": "Plasma", "TESTNAME": "NFL", "TESTVALUE": "11", "PROJECTID": 200, "UNITS": "pg/mL"},
                 {**csf, "TESTNAME": "LAB_QC_FLAG", "TESTVALUE": "FAIL" if i < 4 else "PASS", "PROJECTID": 177,
                  "UNITS": ""}]
        if i % 2 == 0:                                          # smaller panel and serum NfL: half the cohort
            rows += [{**csf, "TESTNAME": "pTau", "TESTVALUE": "1000", "PROJECTID": 125, "UNITS": "pg/mL"},
                     {**base, "TYPE": "Serum", "TESTNAME": "NfL", "TESTVALUE": "99", "PROJECTID": 300,
                      "UNITS": "pg/mL"}]
        saa += [{**base, "TYPE": "Cerebrospinal Fluid", "SAAMethod": "RT-QuIC", "PROJECTID": 500,
                 "SAA_Status": "Positive"},
                {**base, "TYPE": "Skin", "SAAMethod": "RT-QuIC", "PROJECTID": 600, "SAA_Status": "Negative"}]
    pd.DataFrame(rows).to_csv(folder / "Current_Biospecimen_Analysis_Results_11Nov2026.csv", index=False)
    pd.DataFrame(saa).to_csv(folder / "SAA_Biospecimen_Analysis_Results_11Nov2026.csv", index=False)


def test_one_assay_per_marker_and_saa_csf_only(tmp_path, monkeypatch):
    from src.data import ppmi
    data = tmp_path / "data"
    data.mkdir()
    _download(data, n=40, seed=7)
    cohort = list(ppmi.load(data)["patients"].index)
    _multi_panel_file(data, cohort)
    # this test checks the automatic choice, so switch off the pins set for the real download
    unpinned = {k: {kk: vv for kk, vv in v.items() if kk not in ("project", "testname", "units")}
                for k, v in C.BIOMARKERS.items()}
    monkeypatch.setattr(C, "BIOMARKERS", unpinned)
    bio = pd.read_csv(data / "Current_Biospecimen_Analysis_Results_11Nov2026.csv")
    vals, info = rq3.baseline_biomarkers(bio, cohort)
    assert (vals["csf_abeta42"] == 800).all()                               # ABeta40 not averaged in
    assert (vals["csf_ptau"] == 20).all()                                   # bigger p-tau panel chosen
    assert info["csf_ptau"]["assay"]["PROJECTID"] == "177"
    assert info["csf_ptau"]["other_matching_assays"][0]["TESTNAME"] == "pTau"
    assert (vals["plasma_nfl"] == 11).all() and vals["serum_nfl"].notna().sum() == (len(cohort) + 1) // 2
    assert (vals["serum_nfl"].dropna() == 99).all()                         # serum and plasma kept apart
    assert info["plasma_gfap"]["family"] == "exploratory" and vals["plasma_gfap"].isna().all()

    monkeypatch.setattr(C, "BIOMARKERS", {**C.BIOMARKERS, "csf_ptau": {**C.BIOMARKERS["csf_ptau"], "project": 125}})
    vals, info = rq3.baseline_biomarkers(bio, cohort)
    assert (vals["csf_ptau"].dropna() == 1000).all()                        # pinned to the other panel

    monkeypatch.setattr(C, "BIO_QC_EXCLUDE", ["fail"])
    vals, info = rq3.baseline_biomarkers(bio, cohort)
    assert vals["csf_abeta42"].isna().sum() == 4 and info["csf_abeta42"]["n_patients_dropped_by_qc"] == 4
    assert vals["plasma_nfl"].notna().all()                                 # QC flag is per sample type

    saa = pd.read_csv(data / "SAA_Biospecimen_Analysis_Results_11Nov2026.csv")
    pos, sinfo = rq3.baseline_saa(saa, cohort)
    assert (pos == 1).all() and sinfo["assay"]["PROJECTID"] == "500"


def test_matched_by_uses_full_names():
    assert rq3._matched_by("Cerebrospinal Fluid", "ABeta40") == "-"
    assert rq3._matched_by("Cerebrospinal Fluid", "ABeta 1-42") == "csf_abeta42"
    assert rq3._matched_by("Plasma", "NFL") == "plasma_nfl" and rq3._matched_by("Serum", "NfL") == "serum_nfl"
    assert rq3._matched_by("Plasma", "Ptau217p") == "plasma_ptau217"
    assert rq3._matched_by("Cerebrospinal Fluid", "eMTBR-TAU243") == "-"


def test_project_pin_with_blank_project_ids(monkeypatch):
    """Review fix: pinning a project must not crash when some PROJECTID cells are empty."""
    bio = pd.DataFrame({"PATNO": [1, 2, 3, 4, 5, 6], "CLINICAL_EVENT": ["BL"] * 6,
                        "TYPE": ["Cerebrospinal Fluid"] * 6, "TESTNAME": ["pTau"] * 6,
                        "TESTVALUE": ["10", "11", "12", "13", "14", "15"],
                        "PROJECTID": [177, None, 177, None, 177, 125]})
    monkeypatch.setattr(C, "BIOMARKERS", {"csf_ptau": {**C.BIOMARKERS["csf_ptau"], "project": 177}})
    vals, info = rq3.baseline_biomarkers(bio, [1, 2, 3, 4, 5, 6])
    assert vals["csf_ptau"].notna().tolist() == [True, False, True, False, True, False]
    assert info["csf_ptau"]["assay"]["PROJECTID"] == "177"


def test_units_pin_keeps_the_average_not_the_stdev():
    """Plasma NfL / GFAP (project 283) come as 'Average (pg/ml)' and 'Stdev' rows per sample: pin the average."""
    b = pd.DataFrame({C.ID: [1, 1, 2, 2], C.BIO_EVENT_COL: "BL", C.BIO_TYPE_COL: "Plasma", C.BIO_TEST_COL: "NFL",
                      C.BIO_VALUE_COL: ["10", "1", "12", "2"], "PROJECTID": 283,
                      "UNITS": ["Average (pg/ml)", "Stdev", "Average (pg/ml)", "Stdev"]})
    spec = dict(C.BIOMARKERS["plasma_nfl"])
    assert spec.get("units") == "Average (pg/ml)"
    sel = rq3.marker_rows(b, spec)
    assert list(b.loc[sel, C.BIO_VALUE_COL]) == ["10", "12"]

"""Loader tests on a handful of tiny made-up CSVs written in PPMI's file format (no real data)."""
import numpy as np
import pandas as pd
import pytest

from src.data import ppmi
from src.data import ppmi_config as C

EVENTS = ["SC", "BL", "V04", "V06", "V08", "V10"]
DATES = {"SC": "05/2011", "BL": "06/2011", "V04": "06/2012", "V06": "06/2013", "V08": "06/2014", "V10": "06/2015"}


def write_ppmi(folder, patients):
    """patients: dict PATNO -> settings. Writes one CSV per PPMI table with a date suffix."""
    sfx = "_29Oct2026.csv"
    pd.DataFrame([{"PATNO": p, "COHORT_DEFINITION": s.get("cohort", "Parkinson's Disease")}
                  for p, s in patients.items()]).to_csv(folder / f"Participant_Status{sfx}", index=False)
    pd.DataFrame([{"PATNO": p, "SEX": s["sex"], "BIRTHDT": s.get("birth", "1950")}
                  for p, s in patients.items()]).to_csv(folder / f"Demographics{sfx}", index=False)
    pd.DataFrame([{"PATNO": p, "PDDXDT": s.get("dx", "01/2011")}
                  for p, s in patients.items()]).to_csv(folder / f"PD_Diagnosis_History{sfx}", index=False)
    rows = {k: [] for k in ["p1", "p1pq", "p2", "p3", "p4", "moca", "scopa"]}
    for p, s in patients.items():
        for i, ev in enumerate(EVENTS[: s.get("n_events", 6)]):
            base = {"PATNO": p, "EVENT_ID": ev, "INFODT": DATES[ev]}
            if ev in ("SC", "V04", "V06", "V08", "V10"):
                rows["moca"].append({**base, "MCATOT": 28 - i})
            if ev == "SC":
                continue
            rows["p1"].append({**base, "NP1RTOT": 2 + i})
            rows["p1pq"].append({**base, "NP1PTOT": 3 + i})
            rows["p2"].append({**base, "NP2PTOT": 5 + i, "NP2WALK": 1, "NP2FREZ": 0})
            hy = s.get("hy", 2) if ev == "BL" else 2
            rows["p3"].append({**base, "NP3TOT": 20 + i, "NHY": hy, "PDSTATE": "OFF" if i > 1 else "",
                               "PDTRTMNT": 0 if i <= 1 else 1, "NP3GAIT": 1, "NP3FRZGT": 0, "NP3PSTBL": 3})
            if i > 1:   # treated visits also have an ON exam, which must be ignored
                rows["p3"].append({**base, "NP3TOT": 5, "NHY": 1, "PDSTATE": "ON", "PDTRTMNT": 1,
                                   "NP3GAIT": 0, "NP3FRZGT": 0, "NP3PSTBL": 0})
            rows["p4"].append({**base, "NP4TOT": 0})
            items = {f"SCAU{j}": 1 for j in range(1, 22)}
            items.update({"SCAU22": 9, "SCAU23": 2} if s["sex"] == 1 else {"SCAU24": 1})
            rows["scopa"].append({**base, **items})
    names = {"p1": "MDS-UPDRS_Part_I", "p1pq": "MDS-UPDRS_Part_I_Patient_Questionnaire",
             "p2": "MDS_UPDRS_Part_II__Patient_Questionnaire", "p3": "MDS-UPDRS_Part_III",
             "p4": "MDS-UPDRS_Part_IV__Motor_Complications", "moca": "Montreal_Cognitive_Assessment__MoCA_",
             "scopa": "SCOPA-AUT"}
    for k, name in names.items():
        pd.DataFrame(rows[k]).to_csv(folder / f"{name}{sfx}", index=False)


@pytest.fixture
def data_dir(tmp_path):
    write_ppmi(tmp_path, {
        1: {"sex": 0},                                  # woman, included
        2: {"sex": 1},                                  # man, included
        3: {"sex": 1, "cohort": "Healthy Control"},     # not PD
        4: {"sex": 0, "dx": "01/2008"},                 # diagnosed > 2 years before baseline
        5: {"sex": 1, "hy": 3},                         # H&Y 3 at baseline
        6: {"sex": 0, "n_events": 2},                   # baseline only, no follow-up
        7: {"sex": 1, "birth": "1990"},                 # 21 at baseline
    })
    return tmp_path


def test_file_patterns_do_not_mix_up_updrs_parts(data_dir):
    found = ppmi.find_tables(data_dir)
    assert found["updrs1_rater"].name.startswith("MDS-UPDRS_Part_I_29")
    assert found["updrs1_pq"].name.startswith("MDS-UPDRS_Part_I_Patient")
    assert found["updrs3"].name.startswith("MDS-UPDRS_Part_III_29")
    assert all(p is not None for p in found.values())


def test_cohort_rules(data_dir):
    data = ppmi.load(data_dir)
    assert sorted(data["patients"].index) == [1, 2]
    assert dict(data["steps"])["PD cohort"] == 6
    assert data["patients"].loc[1, "female"] == 1 and data["patients"].loc[2, "female"] == 0
    assert np.isclose(data["patients"].loc[1, "age_dx"], (pd.Timestamp("2011-01-01") - pd.Timestamp("1950-07-01")).days / 365.25)


def test_outcomes_off_exam_screening_fallback_and_scores(data_dir):
    v = ppmi.load(data_dir)["visits"].set_index(["PATNO", "EVENT_ID"])
    assert v.loc[(1, "BL"), "moca"] == 28                     # MoCA only at screening -> used for BL
    assert v.loc[(1, "V06"), "updrs3"] == 23                  # OFF exam kept, ON exam (5) ignored
    assert v.loc[(1, "BL"), "updrs1"] == 3 + 4                # rater + patient questionnaire
    assert np.isclose(v.loc[(1, "BL"), "pigd"], (1 + 0 + 1 + 0 + 3) / 5)
    assert v.loc[(2, "BL"), "scopa"] == 21 + 2                # code 9 treated as missing
    assert v.loc[(1, "BL"), "scopa"] == 21 + 1
    assert list(v.loc[1, "grid"]) == [0, 1, 2, 3, 4]


def test_long_table_and_arrays(data_dir):
    data = ppmi.load(data_dir)
    long = data["long"]
    assert set(long["outcome"]) == set(C.OUTCOME_NAMES)
    t, mask = ppmi.grid_arrays(data["visits"], np.array([1, 2]))
    assert t.shape == (2, 5) and mask.sum() == 10
    assert np.isclose(t[0, 0], (pd.Timestamp("2011-06-01") - pd.Timestamp("2011-01-01")).days / 365.25)
    base = ppmi.baseline_features(data["visits"], np.array([1, 2]))
    assert base.shape == (2, len(C.BASELINE_PREDICTORS)) and not np.isnan(base).any()


def test_audit_is_counts_only(data_dir):
    audit = ppmi.load(data_dir)["audit"]
    assert {"visit", "sex", "patients"} <= set(audit.columns)
    assert "PATNO" not in audit.columns

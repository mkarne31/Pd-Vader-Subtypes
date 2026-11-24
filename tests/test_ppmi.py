"""Loader tests on a handful of tiny made-up CSVs written in PPMI's file format (no real data)."""
import numpy as np
import pandas as pd
import pytest

from src.data import ppmi
from src.data import ppmi_config as C

EVENTS = ["SC", "BL", "V04", "V06", "V08", "V10"]
DATES = {"SC": "05/2011", "BL": "06/2011", "V04": "06/2012", "V06": "06/2013", "V08": "06/2014", "V10": "06/2015"}


def write_ppmi(folder, patients, patch=None):
    """patients: dict PATNO -> settings. Writes one CSV per PPMI table with a date suffix.

    patch: optional callable(rows) that edits the row dicts (keys p1, p1pq, p2, p3, p4, moca, scopa)
    before they are written."""
    sfx = "_29Oct2026.csv"
    pd.DataFrame([{"PATNO": p, "COHORT_DEFINITION": s.get("cohort", "Parkinson's Disease"), **s.get("status", {})}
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
    if patch is not None:
        patch(rows)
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
    assert np.isclose(data["patients"].loc[1, "age_dx"], 60.5)   # 01/2011 - bare year 1950 (1 July)


def test_outcomes_off_exam_screening_fallback_and_scores(data_dir):
    v = ppmi.load(data_dir)["visits"].set_index(["PATNO", "EVENT_ID"])
    assert v.loc[(1, "BL"), "moca"] == 28                     # MoCA only at screening -> used for BL
    assert v.loc[(1, "V06"), "updrs3"] == 23                  # OFF exam kept, ON exam (5) ignored
    assert v.loc[(1, "BL"), "updrs1"] == 3 + 4                # rater + patient questionnaire
    assert np.isclose(v.loc[(1, "BL"), "pigd"], (1 + 0 + 1 + 0 + 3) / 5)
    assert v.loc[(2, "BL"), "scopa"] == 21 + 2                # code 9 treated as missing
    assert v.loc[(1, "BL"), "scopa"] == 21 + 1
    assert list(v.loc[1, "grid"]) == [0, 12, 24, 36, 48]      # months since baseline


def test_long_table_and_arrays(data_dir):
    data = ppmi.load(data_dir)
    long = data["long"]
    assert set(long["outcome"]) == set(C.OUTCOME_NAMES)
    t, mask = ppmi.grid_arrays(data["visits"], np.array([1, 2]))
    assert t.shape == (2, len(C.VISIT_GRID)) and mask.sum() == 10
    assert np.isclose(t[0, 0], 5 / 12)                       # dx 01/2011, BL 06/2011
    assert not np.isnan(t[0, list(C.VISIT_GRID).index("V04")])
    base = ppmi.baseline_features(data["visits"], np.array([1, 2]))
    assert base.shape == (2, len(C.BASELINE_PREDICTORS)) and not np.isnan(base).any()


def test_audit_is_counts_only(data_dir):
    audit = ppmi.load(data_dir)["audit"]
    assert {"visit", "sex", "patients"} <= set(audit.columns)
    assert "PATNO" not in audit.columns


def _edit(rows, key, patno, event, **changes):
    for r in rows[key]:
        if r["PATNO"] == patno and r["EVENT_ID"] == event:
            r.update(changes)
            return r
    raise KeyError((key, patno, event))


def test_on_exam_treatment_flag_is_not_lost(tmp_path):
    def patch(rows):
        r = _edit(rows, "p3", 8, "BL", PDSTATE="OFF", PDTRTMNT=None)     # OFF exam, flag blank
        rows["p3"].append({**r, "NP3TOT": 5, "PDSTATE": "ON", "PDTRTMNT": 1})   # ON exam: treated
    write_ppmi(tmp_path, {1: {"sex": 0}, 8: {"sex": 0}}, patch=patch)
    data = ppmi.load(tmp_path)
    assert sorted(data["patients"].index) == [1]
    v = ppmi.build_visits(ppmi.load_tables(tmp_path)).set_index(["PATNO", "EVENT_ID"])
    assert v.loc[(8, "BL"), "pd_treatment"] == 1 and v.loc[(8, "BL"), "updrs3"] == 21   # OFF scores kept


def test_select_part3_exam_flag_and_on_only_visit():
    df = pd.DataFrame({"PATNO": [1, 1, 2, 3], "EVENT_ID": ["BL"] * 4, "INFODT": ["06/2011"] * 4,
                       "NP3TOT": [10, 5, 7, 8], "PDSTATE": ["OFF", "ON", "ON", "OFF"],
                       "PDTRTMNT": [np.nan, 1, 1, np.nan]})
    out = ppmi.select_part3_exam(df).set_index("PATNO")
    assert out.loc[1, "NP3TOT"] == 10 and out.loc[1, "PDTRTMNT"] == 1
    assert np.isnan(out.loc[2, "NP3TOT"]) and out.loc[2, "PDTRTMNT"] == 1   # ON only: scores gone, flag kept
    assert out.loc[3, "NP3TOT"] == 8 and np.isnan(out.loc[3, "PDTRTMNT"])  # NaN only if all are missing


def test_select_part3_exam_tie_break():
    base = {"PATNO": 1, "EVENT_ID": "BL", "PDSTATE": "OFF", "PDTRTMNT": 0}
    df = pd.DataFrame([{**base, "INFODT": "06/2011", "NP3TOT": np.nan, "mark": "a"},
                       {**base, "INFODT": "07/2011", "NP3TOT": 10, "mark": "b"},      # total present wins
                       {**base, "INFODT": "08/2011", "NP3TOT": 11, "mark": "c"}])
    assert ppmi.select_part3_exam(df)["mark"].tolist() == ["b"]
    df = pd.DataFrame([{**base, "INFODT": "08/2011", "NP3TOT": 10, "mark": "a"},
                       {**base, "INFODT": "06/2011", "NP3TOT": 11, "mark": "b"},      # earlier date wins
                       {**base, "INFODT": "06/2011", "NP3TOT": 12, "mark": "c"}])
    assert ppmi.select_part3_exam(df)["mark"].tolist() == ["b"]
    df = pd.DataFrame([{**base, "INFODT": "06/2011", "NP3TOT": 10, "mark": "a"},
                       {**base, "INFODT": "06/2011", "NP3TOT": 11, "mark": "b"}])     # then row order
    assert ppmi.select_part3_exam(df)["mark"].tolist() == ["a"]
    assert ppmi.select_part3_exam(df.iloc[::-1])["mark"].tolist() == ["b"]


def test_unable_to_rate_item_makes_pigd_missing(tmp_path):
    write_ppmi(tmp_path, {1: {"sex": 0}},
               patch=lambda rows: _edit(rows, "p3", 1, "BL", NP3GAIT=101))
    data = ppmi.load(tmp_path)
    v = data["visits"].set_index("EVENT_ID")
    assert np.isnan(v.loc["BL", "pigd"]) and not np.isnan(v.loc["V04", "pigd"])
    assert data["n_item_nan"]["pigd"] == 1 and data["n_item_nan"]["updrs3"] == 0


def test_valid_range_per_item():
    assert C.OUTCOMES["updrs1"]["valid_range"]["NP1RTOT"] == (0, 24)
    assert C.OUTCOMES["moca"]["valid_range"] == (0, 30)


def test_scopa_code_9_recoding(tmp_path):
    def patch(rows):
        _edit(rows, "scopa", 1, "BL", SCAU9=9)       # catheter -> 3 (worst)
        _edit(rows, "scopa", 1, "V04", SCAU5=9)      # any other item: missing -> whole score missing
    write_ppmi(tmp_path, {1: {"sex": 0}}, patch=patch)
    v = ppmi.load(tmp_path)["visits"].set_index("EVENT_ID")
    assert v.loc["BL", "scopa"] == 21 - 1 + 3 + 1       # 21 items of 1, SCAU9 = 3, plus SCAU24 = 1
    assert np.isnan(v.loc["V04", "scopa"])


def test_years_between_uses_months():
    later = pd.Series(pd.to_datetime(["2011-06-01", None, "2011-06-30"]))
    earlier = pd.Series(pd.to_datetime(["2009-06-30", "2009-01-01", "2009-06-01"]))
    out = ppmi.years_between(later, earlier)
    assert out[0] == 2.0 and np.isnan(out[1]) and out[2] == 2.0


def test_two_year_edge_of_diagnosis_rule(tmp_path):
    write_ppmi(tmp_path, {1: {"sex": 0}, 9: {"sex": 0, "dx": "06/2009"}, 10: {"sex": 0, "dx": "05/2009"}})
    data = ppmi.load(tmp_path)
    assert sorted(data["patients"].index) == [1, 9]
    assert data["patients"].loc[9, "years_dx_to_bl"] == 2.0


def test_years_between_is_month_arithmetic():
    # 24 months spanning a leap day: days/365.25 would give 2.0014
    assert ppmi.years_between(pd.Series([pd.Timestamp("2010-01-01")]),
                              pd.Series([pd.Timestamp("2008-01-01")])).iloc[0] == 2.0
    assert len(ppmi.years_between(pd.Series([], dtype="datetime64[ns]"), pd.Series([], dtype="datetime64[ns]"))) == 0


def test_diagnosis_one_month_after_baseline_is_kept_two_are_not(tmp_path):
    # baseline 06/2011: lower bound is -1/12 year
    write_ppmi(tmp_path, {1: {"sex": 0}, 11: {"sex": 0, "dx": "07/2011"}, 12: {"sex": 0, "dx": "08/2011"}})
    assert sorted(ppmi.load(tmp_path)["patients"].index) == [1, 11]


def test_empty_cohort_raises_with_steps(tmp_path, monkeypatch):
    write_ppmi(tmp_path, {1: {"sex": 0}, 2: {"sex": 1}})
    monkeypatch.setattr(C, "COHORT_VALUE", "PD")
    with pytest.raises(ValueError, match="no patients left") as e:
        ppmi.load(tmp_path)
    assert e.value.steps[0] == ("participants in the download", 2) and e.value.steps[-1][1] == 0
    assert "PD cohort" in str(e.value)


def test_check_data_prints_steps_for_empty_cohort(tmp_path, capsys, monkeypatch):
    from src.data import check_data
    write_ppmi(tmp_path, {1: {"sex": 0}, 2: {"sex": 1}})
    monkeypatch.setattr(C, "COHORT_VALUE", "PD")
    monkeypatch.setattr(check_data, "configured_columns", lambda: {})   # made-up files lack some SCAU columns
    monkeypatch.setattr("sys.argv", ["check_data", "--data-dir", str(tmp_path)])
    with pytest.raises(SystemExit) as e:
        check_data.main()
    assert e.value.code == 1
    out = capsys.readouterr().out
    assert "PD cohort" in out and "COHORT_VALUE" in out


def test_blank_pdstate_uses_page_name_and_counts_ties():
    def row(patno, tot, page):
        return {"PATNO": patno, "EVENT_ID": "BL", "INFODT": "06/2011", "NP3TOT": tot, "PDSTATE": None,
                "PDTRTMNT": None, "PAG_NAME": page}
    rows = pd.DataFrame([row(1, 10, "NUPDRS3A"), row(1, 30, "NUPDRS3"),   # ON exam (lower total) listed first
                         row(2, 5, "NUPDRS3"), row(2, 6, "NUPDRS3")])      # genuine tie
    for df in (rows, rows.iloc[[1, 0, 2, 3]]):
        out = ppmi.select_part3_exam(df)
        assert out.set_index("PATNO").loc[1, "NP3TOT"] == 30
        assert out.attrs["n_part3_ties"] == 1
    assert len(ppmi.select_part3_exam(rows.drop(columns="PAG_NAME"))) == 2     # column is optional


def test_duplicate_row_with_missing_item_does_not_win(tmp_path):
    def patch(rows):
        rows["p2"].extend(dict(r, NP2PTOT=None) for r in list(rows["p2"])
                          if r["PATNO"] == 1 and r["EVENT_ID"] == "BL")
    write_ppmi(tmp_path, {1: {"sex": 0}, 2: {"sex": 1}}, patch=patch)
    data = ppmi.load(tmp_path)
    assert data["n_duplicate_rows"] == 1 and "n_part3_ties" in data
    v = data["visits"]
    assert v.loc[(v["PATNO"] == 1) & (v["EVENT_ID"] == "BL"), "updrs2"].iloc[0] == 6


def test_undated_visits_are_dropped_and_counted(tmp_path):
    def patch(rows):
        for key in rows:
            for r in rows[key]:
                if r["PATNO"] == 1 and r["EVENT_ID"] == "V06":
                    r["INFODT"] = None
    write_ppmi(tmp_path, {1: {"sex": 0}, 2: {"sex": 1}}, patch=patch)
    data = ppmi.load(tmp_path)
    assert data["n_undated_visits"] == 1
    assert "V06" not in set(data["visits"].loc[data["visits"]["PATNO"] == 1, "EVENT_ID"])
    assert data["patients"].loc[1, "n_visits"] == 4


def test_followup_features(data_dir):
    data = ppmi.load(data_dir)
    subjects = np.array([1, 2, 999])
    f = ppmi.followup_features(data["visits"], subjects, columns=["updrs1", "moca"])
    assert f.shape == (3, 4)
    assert np.allclose(f[0], [7, 2, 28, -2])           # updrs1 BL 3+4, V04 4+5; moca from screening
    assert np.isnan(f[2]).all()
    full = ppmi.followup_features(data["visits"], np.array([1, 2]))
    assert full.shape == (2, 2 * len(C.BASELINE_PREDICTORS))
    base = ppmi.baseline_features(data["visits"], np.array([1, 2]))
    assert np.allclose(full[:, 0::2], base)


def test_later_decline_picks_latest_visit_and_annualises(data_dir):
    v = ppmi.load(data_dir)["visits"]
    subj = np.array([1, 2])
    change, month = ppmi.later_decline(v, subj)
    assert list(month) == [48, 48]
    # patient 1: updrs2 + updrs3 = (5+i) + (20+i); BL i=1 -> 27, V10 i=5 -> 35; 4 years
    assert np.allclose(change, [2.0, 2.0])
    change, month = ppmi.later_decline(v, subj, window=(24, 36))
    assert list(month) == [36, 36] and np.allclose(change, 2.0)       # (31 - 27) / 2 years
    change, month = ppmi.later_decline(v, subj, window=(60, 72))
    assert np.isnan(change).all() and np.isnan(month).all()


def test_later_decline_nan_cases(data_dir):
    v = ppmi.load(data_dir)["visits"]
    v.loc[(v["PATNO"] == 1) & (v["grid"] == 48), "updrs3"] = np.nan   # latest visit incomplete -> use 36
    v.loc[(v["PATNO"] == 2) & (v["grid"] == 0), "updrs2"] = np.nan    # baseline missing -> NaN
    change, month = ppmi.later_decline(v, np.array([1, 2, 99]))
    assert month[0] == 36 and np.isclose(change[0], 2.0)
    assert np.isnan(change[1]) and np.isnan(change[2]) and np.isnan(month[2])


def test_expanded_cohort_excludes_genetic_enrollees(tmp_path, monkeypatch):
    write_ppmi(tmp_path, {
        1: {"sex": 0, "status": {"ENRLLRRK2": 0, "ENRLGBA": 0}},
        2: {"sex": 1, "status": {"ENRLLRRK2": 1, "ENRLGBA": 0}},   # LRRK2 cohort
        3: {"sex": 1, "status": {"ENRLLRRK2": "", "ENRLGBA": 1}},  # GBA cohort, other flag blank
    })
    monkeypatch.delenv("PPMI_COHORT", raising=False)
    default = ppmi.load(tmp_path)
    assert default["cohort"] == "hahnel" and sorted(default["patients"].index) == [1, 2, 3]
    monkeypatch.setenv("PPMI_COHORT", "expanded")
    data = ppmi.load(tmp_path)
    assert data["cohort"] == "expanded"
    assert sorted(data["patients"].index) == [1]
    assert dict(data["steps"])["not enrolled in a genetic cohort"] == 1
    assert ppmi.load(tmp_path, {})["cohort"] == "custom"            # explicit criteria override the env


def test_active_cohort_rejects_unknown_name(monkeypatch):
    monkeypatch.setenv("PPMI_COHORT", "nope")
    with pytest.raises(ValueError):
        ppmi.active_cohort()

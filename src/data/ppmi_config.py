"""Where each variable lives in the PPMI download, and the Hahnel et al. 2024 cohort rules.

VERIFY THESE NAMES AGAINST YOUR OWN DOWNLOAD. PPMI renames files and sometimes columns between
data cuts. Put the CSVs in your PPMI data folder OUTSIDE the repo (see src/paths.py) and run
    python -m src.data.check_data
which lists every file and column it could not find. Then edit this file only.
"""

# ---- Files --------------------------------------------------------------------------------------
# Regular expressions matched against the normalised file name (lower case, every run of
# non-alphanumeric characters replaced by "_"), e.g. "MDS-UPDRS_Part_III_29Oct2026.csv" becomes
# "mds_updrs_part_iii_29oct2026_csv". The "_\d" after a name stops Part I matching Part II etc.
TABLES = {
    "status": r"^participant_status",
    "demographics": r"^demographics",
    "diagnosis": r"^pd_diagnosis_history",
    "updrs1_rater": r"^mds_updrs_part_i_\d",
    "updrs1_pq": r"^mds_updrs_part_i_patient_questionnaire",
    "updrs2": r"^mds_updrs_part_ii_patient_questionnaire",
    "updrs3": r"^mds_updrs_part_iii_\d",
    "updrs4": r"^mds_updrs_part_iv",
    "moca": r"^montreal_cognitive_assessment",
    "scopa": r"^scopa_aut",
}

# ---- Columns shared by all visit tables ------------------------------------------------------------
ID = "PATNO"
EVENT = "EVENT_ID"
DATE = "INFODT"                      # "MM/YYYY" in PPMI

# ---- Participant-level columns ---------------------------------------------------------------------
COHORT_COL = "COHORT_DEFINITION"     # Participant_Status
COHORT_VALUE = "Parkinson's Disease"
SEX_COL = "SEX"                      # Demographics
FEMALE_CODES = [0]                   # PPMI SEX: 0 = female, 1 = male.
                                     # Older downloads use GENDER (0/1 = female, 2 = male):
                                     # then set SEX_COL = "GENDER" and FEMALE_CODES = [0, 1].
BIRTH_COL = "BIRTHDT"                # Demographics
DX_DATE_COL = "PDDXDT"               # PD_Diagnosis_History

# ---- Part III exam selection and medication ----------------------------------------------------------
HY_COL = "NHY"                       # Hoehn & Yahr, in the Part III table
PD_STATE_COL = "PDSTATE"             # "OFF" / "ON" / blank
PD_TREATMENT_COL = "PDTRTMNT"        # 1 = on PD medication at this exam
# Our medication rule: prefer the OFF (or untreated) Part III exam at each visit. If a visit only
# has an ON exam, Part III and PIGD are treated as missing for that visit.
DROP_ON_ONLY_PART3 = True

# ---- Outcomes (the 7 LTJMM / VaDER inputs of Hahnel et al.) -------------------------------------------
# Each outcome combines (table, column) items by "sum" or "mean". Every item must be present for
# the outcome to count, except items listed in "optional". "missing_codes" are treated as missing.
SCOPA_ITEMS = [f"SCAU{i}" for i in range(1, 22)]
SCOPA_SEXUAL_ITEMS = ["SCAU22", "SCAU23", "SCAU24", "SCAU25"]   # 22-23 men only, 24-25 women only
OUTCOMES = {
    "updrs1": {"items": [("updrs1_rater", "NP1RTOT"), ("updrs1_pq", "NP1PTOT")], "combine": "sum"},
    "updrs2": {"items": [("updrs2", "NP2PTOT")], "combine": "sum"},
    "updrs3": {"items": [("updrs3", "NP3TOT")], "combine": "sum"},
    "updrs4": {"items": [("updrs4", "NP4TOT")], "combine": "sum"},
    # PIGD (Stebbins et al. 2013): mean of items 2.12, 2.13, 3.10, 3.11, 3.12
    "pigd": {"items": [("updrs2", "NP2WALK"), ("updrs2", "NP2FREZ"), ("updrs3", "NP3GAIT"),
                       ("updrs3", "NP3FRZGT"), ("updrs3", "NP3PSTBL")], "combine": "mean"},
    "moca": {"items": [("moca", "MCATOT")], "combine": "sum"},
    # Check the SCOPA-AUT codebook: 9 marks "not applicable" on some items (treated as missing here).
    "scopa": {"items": [("scopa", c) for c in SCOPA_ITEMS + SCOPA_SEXUAL_ITEMS], "combine": "sum",
              "optional": SCOPA_SEXUAL_ITEMS, "missing_codes": [9]},
}
OUTCOME_NAMES = list(OUTCOMES)
BASELINE_PREDICTORS = ["updrs1", "updrs2", "updrs3", "pigd", "moca", "scopa"]   # Hahnel et al.

# ---- Visits ------------------------------------------------------------------------------------------
SCREENING_EVENT = "SC"     # used for baseline values not measured at BL (e.g. MoCA), as in Hahnel et al.
VISIT_GRID = {"BL": 0, "V04": 1, "V06": 2, "V08": 3, "V10": 4}   # 5 annual visits; add "V12": 5 for 6

# ---- Cohort rules (Hahnel et al. 2024, Methods, "PPMI cohort") -------------------------------------------
CRITERIA = {
    "max_years_dx_to_baseline": 2.0,   # diagnosis at most 2 years before baseline
    "max_hy_baseline": 2,              # Hoehn & Yahr 0-2
    "require_untreated_baseline": True,
    "min_age": 30,
    "min_visits": 2,                   # baseline + at least one follow-up with any outcome
    # Legacy de novo cohort and the paper's visit window (visits 2011-2020). Check the audit counts:
    # before the other rules you should see about 423 PD patients; Hahnel et al. kept 409.
    "baseline_date_range": ("2010-01-01", "2013-12-31"),
    "max_visit_date": "2020-12-31",
}

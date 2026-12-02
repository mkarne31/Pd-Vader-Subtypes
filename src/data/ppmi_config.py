"""Where each variable lives in the PPMI download, and the Hahnel et al. 2024 cohort rules.

AUDITED 2 Dec 2026 against the PPMI Data Dictionary and Code List of the 08 Nov 2026 download (SEX coding, Part III
pages and ON/OFF state, valid ranges and the 101 code, SCOPA-AUT code 9, visit months, RBDSQ items, SAA status values):
all matched, except that the ON page NUPDR3ON was added below. Re-check if you use a different download: PPMI renames
files and sometimes columns between data cuts. Put the CSVs in your PPMI data folder OUTSIDE the repo (see src/paths.py) and run
    python -m src.data.check_data
which lists every file and column it could not find. Then edit this file only.

The few remaining "VERIFY" marks are the biomarker column names (RQ3), which were checked with
`python -m src.pipelines.rq3_biomarkers --list-tests` instead of the data dictionary.

What the loader does with this file:
  * per-item recoding (SCOPA_RECODE) and valid ranges ("valid_range") turn impossible values such
    as 101 ("unable to rate") into missing before items are summed or averaged;
  * the visit grid is every scheduled PPMI visit BL..V17, labelled in months since baseline;
  * the Part III exam choice and the "untreated at baseline" rule use the treatment flag of ALL
    exams of a visit, including the ON exam that is not used for the scores.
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
FEMALE_CODES = [0]                   # PPMI SEX: 0 = female, 1 = male (Code List, checked 2 Dec 2026).
                                     # Older downloads use GENDER (0/1 = female, 2 = male):
                                     # then set SEX_COL = "GENDER" and FEMALE_CODES = [0, 1].
BIRTH_COL = "BIRTHDT"                # Demographics
DX_DATE_COL = "PDDXDT"               # PD_Diagnosis_History

# ---- Part III exam selection and medication ----------------------------------------------------------
HY_COL = "NHY"                       # Hoehn & Yahr, in the Part III table
PD_STATE_COL = "PDSTATE"             # "OFF" / "ON" / blank
PD_TREATMENT_COL = "PDTRTMNT"        # 1 = on PD medication at this exam
# Part III pages in the 08 Nov 2026 download: NUPDRDOSE3, NUPDRS3, NUPDRS3A (ON), NUPDR3OF (OFF), NUPDR3ON (ON).
# PDSTATE (OFF / ON) is used when filled; the page name only when PDSTATE is blank (checked 2 Dec 2026: at most
# a few dozen exams in the whole download have a blank PDSTATE on an ON page).
PART3_PAGE_COL = "PAG_NAME"
PART3_ON_PAGES = ["NUPDRS3A", "NUPDR3ON"]
# Our medication rule: prefer the OFF (or untreated) Part III exam at each visit. If a visit only
# has an ON exam, Part III and PIGD are treated as missing for that visit.
DROP_ON_ONLY_PART3 = True

# ---- Outcomes (the 7 LTJMM / VaDER inputs of Hahnel et al.) -------------------------------------------
# Each outcome combines (table, column) items by "sum" or "mean". Every item must be present for
# the outcome to count, except items listed in "optional". Cleaning, in this order, per item:
#   "missing_codes"  values treated as missing (generic mechanism, unused at the moment)
#   "recode"         {column: {code: new value or None (= missing)}}
#   "valid_range"    (lo, hi) for all items, or {column: (lo, hi)}; values outside become missing
#                    (ranges checked 2 Dec 2026: no total falls outside its range; 101 = "unable to rate"
#                    occurs only on NP3GAIT, NP3FRZGT and NP3PSTBL and becomes missing)
SCOPA_ITEMS = [f"SCAU{i}" for i in range(1, 22)]
SCOPA_SEXUAL_ITEMS = ["SCAU22", "SCAU23", "SCAU24", "SCAU25"]   # 22-23 men only, 24-25 women only

# SCOPA-AUT code 9, checked against the Code List 2 Dec 2026 (9 = "use catheter" on the urinary items,
# "not applicable" on 22-25, absent elsewhere):
#   SCAU8-SCAU13 (urinary): 9 = "uses a catheter" -> counted as 3 (worst)
#   SCAU22-SCAU25 (sex-specific): 9 = not applicable -> missing
#   every other item: 9 -> missing
SCOPA_CATHETER_ITEMS = [f"SCAU{i}" for i in range(8, 14)]
SCOPA_RECODE = {c: {9: (3 if c in SCOPA_CATHETER_ITEMS else None)}
                for c in SCOPA_ITEMS + SCOPA_SEXUAL_ITEMS}

OUTCOMES = {
    "updrs1": {"items": [("updrs1_rater", "NP1RTOT"), ("updrs1_pq", "NP1PTOT")], "combine": "sum",
               "valid_range": {"NP1RTOT": (0, 24), "NP1PTOT": (0, 28)}},
    "updrs2": {"items": [("updrs2", "NP2PTOT")], "combine": "sum", "valid_range": (0, 52)},
    "updrs3": {"items": [("updrs3", "NP3TOT")], "combine": "sum", "valid_range": (0, 132)},
    "updrs4": {"items": [("updrs4", "NP4TOT")], "combine": "sum", "valid_range": (0, 24)},
    # PIGD (Stebbins et al. 2013): mean of items 2.12, 2.13, 3.10, 3.11, 3.12
    "pigd": {"items": [("updrs2", "NP2WALK"), ("updrs2", "NP2FREZ"), ("updrs3", "NP3GAIT"),
                       ("updrs3", "NP3FRZGT"), ("updrs3", "NP3PSTBL")], "combine": "mean",
             "valid_range": (0, 4)},          # 101 = "unable to rate" -> missing
    "moca": {"items": [("moca", "MCATOT")], "combine": "sum", "valid_range": (0, 30)},    
    "scopa": {"items": [("scopa", c) for c in SCOPA_ITEMS + SCOPA_SEXUAL_ITEMS], "combine": "sum",
              "optional": SCOPA_SEXUAL_ITEMS, "recode": SCOPA_RECODE, "valid_range": (0, 3)},
}
OUTCOME_NAMES = list(OUTCOMES)
BASELINE_PREDICTORS = ["updrs1", "updrs2", "updrs3", "pigd", "moca", "scopa"]   # Hahnel et al.

# ---- Visits ------------------------------------------------------------------------------------------
SCREENING_EVENT = "SC"     # used for baseline values not measured at BL (e.g. MoCA), as in Hahnel et al.
# Hahnel et al. used all PPMI visits 2011-2020, not only annual ones. VISIT_GRID maps every scheduled
# visit BL..V17 to MONTHS since baseline; the "grid" column of the visit tables holds these months.
# Event IDs and months checked against the Code List 2 Dec 2026 (V01 = month 3 ... V17 = month 120). Months are
# used only to order visits: the LTJMM uses each visit's actual date. Left out on purpose: unscheduled and special
# visits (U01..., ST, PW, RS1, ...), PPMI 2.0's remote visits (R01, R04, ...) and visits after year 10 (V18+). The dict order defines the column order of
# ppmi.grid_arrays (T = len(VISIT_GRID)).
VISIT_GRID = {"BL": 0, "V01": 3, "V02": 6, "V03": 9, "V04": 12, "V05": 18, "V06": 24, "V07": 30,
              "V08": 36, "V09": 42, "V10": 48, "V11": 54, "V12": 60, "V13": 72, "V14": 84,
              "V15": 96, "V16": 108, "V17": 120}
FOLLOWUP_EVENT = "V04"     # the single follow-up visit (12 months) of the "baseline + one visit" predictors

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
    "exclude_genetic": False,          # the legacy de novo cohort has no genetic-cohort enrollees
}

# Named cohorts. The active one comes from the PPMI_COHORT environment variable (default "hahnel"), so
# every pipeline (RQ1-RQ4, SexVaDER, ...) uses the same cohort when it is set once in the shell.
#   hahnel    the Hahnel et al. 2024 cohort above (legacy de novo, visits to 2020): the main analysis
#   expanded  every de novo PD patient enrolled 2010-2026 (adds PPMI 2.0), visits to 2026, patients
#             enrolled in a genetic cohort (flags below) excluded; same other rules
COHORTS = {
    "hahnel": {},
    "expanded": {
        "baseline_date_range": ("2010-01-01", "2026-12-31"),
        "max_visit_date": "2026-12-31",
        "exclude_genetic": True,
    },
}
# Participant_Status enrollment flags (1 = enrolled through that genetic cohort). Missing columns are skipped.
GENETIC_ENROLL_COLS = ["ENRLLRRK2", "ENRLGBA", "ENRLSNCA", "ENRLPRKN", "ENRLPINK1"]


# ---------------------------------------------------------------------------------------------
# RQ4: rule-based subtypes (Fereshtehnejad et al. 2017). Optional table, only used by
# src/pipelines/rq4_rule_based.py, so check_data and RQ1-RQ2 do not need it.
# Item names checked against the Data Dictionary 2 Dec 2026 (all 21 present, coded 0/1).
# ---------------------------------------------------------------------------------------------
RBD_TABLE = {"rbd": r"^rem_sleep_behavior_disorder_(screening_)?questionnaire"}   # PPMI: REM_Sleep_Behavior_Disorder_Screening_Questionnaire
# RBDSQ items 1-6.4 and 7-9, each 0 = no, 1 = yes (one point each).
RBD_CORE_ITEMS = ["DRMVIVID", "DRMAGRAC", "DRMNOCTB", "SLPLMBMV", "SLPINJUR", "DRMVERBL",
                  "DRMFIGHT", "DRMUMV", "DRMOBJFL", "MVAWAKEN", "DRMREMEM", "SLPDSTRB"]
# RBDSQ item 10: "I have / had a disease of the nervous system" - one point if any is yes.
RBD_NEURO_ITEMS = ["STROKE", "HETRA", "PARKISM", "RLS", "NARCLPSY", "DEPRS", "EPILEPSY",
                   "BRNINFM", "CNSOTH"]
RBD_MAX = 13


# ---------------------------------------------------------------------------------------------
# RQ3: biomarkers. Optional tables, only used by src/pipelines/rq3_biomarkers.py.
# VERIFY all names below: run `python -m src.pipelines.rq3_biomarkers --list-tests` on the download
# (it prints column names and assay names with patient counts only) and adjust.
# ---------------------------------------------------------------------------------------------
BIO_TABLES = {"biospecimen": r"^current_biospecimen_analysis_results",
              "saa": r"^saa_biospecimen_analysis_results"}
BIO_EVENT_COL = "CLINICAL_EVENT"      # BL, SC, V04, ... (biospecimen tables use this, not EVENT_ID)   VERIFY
BIO_TYPE_COL = "TYPE"                 # e.g. "Cerebrospinal Fluid", "Serum", "Plasma"                 VERIFY
BIO_TEST_COL = "TESTNAME"             # assay name                                                    VERIFY
BIO_VALUE_COL = "TESTVALUE"           # number, sometimes "<x" or ">x" (below / above the assay range) VERIFY
# Each continuous biomarker: regular expressions (case-insensitive, matched against the WHOLE cell after
# stripping spaces at the ends) for the sample type and the assay name, the log scale for skewed markers, and
# the FDR family ("primary" = the proposal's markers; "exploratory" = extra markers, corrected separately).
# ONE ASSAY PER MARKER: rows matching a marker are grouped by sample type, assay name, PROJECTID and UNITS
# (when the file has them). If more than one group matches, the run uses the group with the most cohort
# patients at baseline and reports the others; set "project" (a PROJECTID) and/or "testname" (the exact
# TESTNAME) to pin one yourself after `--list-tests`. The 11 Nov assay check found, e.g., CSF ABeta42 /
# pTau181 in a 1,914-participant panel and CSF pTau / tTau in a 1,302-participant one; plasma and serum NfL
# are separate assays and are kept apart here.                                                       VERIFY
BIOMARKERS = {
    "csf_abeta42":    {"type": r"cerebrospinal fluid|csf", "test": r"a\s*-?beta\s*-?(1\s*-\s*)?42",
                       "log": False, "family": "primary", "project": 125},
    "csf_ptau":       {"type": r"cerebrospinal fluid|csf", "test": r"p\s*-?tau(\s*-?181p?)?",
                       "log": True, "family": "primary", "project": 125},
    "csf_ttau":       {"type": r"cerebrospinal fluid|csf", "test": r"t\s*-?tau|total\s*tau",
                       "log": True, "family": "primary", "project": 125},
    "csf_nfl":        {"type": r"cerebrospinal fluid|csf", "test": r"nfl|neurofilament( light)?",
                       "log": True, "family": "primary"},
    "serum_nfl":      {"type": r"serum", "test": r"nfl|neurofilament( light)?", "log": True, "family": "primary"},
    "plasma_nfl":     {"type": r"plasma", "test": r"nfl|neurofilament( light)?", "log": True, "family": "primary",
                       "units": "Average (pg/ml)"},
    "plasma_gfap":    {"type": r"plasma", "test": r"gfap", "log": True, "family": "exploratory",
                       "units": "Average (pg/ml)"},
    "plasma_ptau217": {"type": r"plasma", "test": r"p\s*-?tau\s*-?217p?", "log": True, "family": "exploratory"},
}
BIO_GROUP_COLS = ("PROJECTID", "UNITS")   # extra columns that define "one assay", used when present
# Lab QC: rows whose TESTNAME matches BIO_QC_TEST carry a flag for the sample (same patient, event, sample
# type and project). Samples whose flag value (lower case) is in BIO_QC_EXCLUDE are dropped. Empty = not
# applied: `--list-tests` prints the flag values found; fill this in once you know which mean "failed". VERIFY
BIO_QC_TEST = r"lab_?qc_?flag|qc_?flag"
BIO_QC_EXCLUDE = []
# 15 Nov assay check (08 Nov download): the only LAB_QC_FLAG rows in the cohort belong to the eMTBR-TAU243 and
# DDC-activity assays (projects 281, 307, 317), none of which RQ3 uses, so no QC exclusion applies.
# Pins from the same check: CSF Abeta42, p-tau and t-tau from one panel, PROJECTID 125 (the largest: 390 of
# 402 patients; the alternative is project 283, 365 patients, ABeta42 / pTau181). Plasma NfL and GFAP from
# project 283 come as two rows per sample, "Average (pg/ml)" and "Stdev" of the replicates: pin the average.
# CSF NfL (project 152, about half the cohort), serum NfL (project 144) and plasma p-tau217 (project 276) have
# one assay each in the cohort. SAA: the largest group is Amprion-Alpha-synuclein-SAA, project 155.
SAA_EVENT_COL = "CLINICAL_EVENT"   
SAA_STATUS_COL = "SAA_Status"      
SAA_POSITIVE = ["positive"]           # lower-case values counted as positive (file: Positive / Negative / Inconclusive)
SAA_NEGATIVE = ["negative"]           # anything else (e.g. inconclusive) is treated as missing
SAA_TYPE_COL = "TYPE"                 # sample type column of the SAA file (used when present)
SAA_TYPE = r"cerebrospinal fluid|csf" # RQ3 uses CSF SAA only (Siderowf et al. 2023)
SAA_GROUP_COLS = ("SAAMethod", "PROJECTID")   # one SAA assay: the largest group, as for BIOMARKERS

# Data
- `ppmi_config.py`: every PPMI file pattern, column name, outcome recode and cohort rule in one place. Edit this when a
  download differs. Still to verify against the PPMI data dictionary: file/column names, SCOPA-AUT code 9 recoding,
  code 101 on the PIGD items, item valid ranges, event IDs V01-V17 and their months.
- `check_data.py`: `python -m src.data.check_data` lists missing files/columns and the cohort counts.
- `ppmi.py`: loads the tables, keeps one Part III exam per visit (the visit's treatment flag uses all its exams), applies
  the Hahnel et al. 2024 inclusion rules, and returns patient, visit and long (LTJMM) tables. Uses every scheduled visit
  BL-V17 (our choice); the grid is months since baseline. Dates have month precision. `followup_features()` gives the
  baseline + follow-up features for the AUC step.

Raw PPMI files live OUTSIDE the repo, in `$PPMI_DATA_DIR` (default `~/PPMI/data`) on your own computer only
(see `src/paths.py`). Never commit them, and never let an AI tool read them (PPMI Data Use Agreement).

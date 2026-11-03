# Data (Data lead)
- `ppmi_config.py`: every PPMI file pattern, column name and cohort rule in one place. Edit this when a download differs.
- `check_data.py`: `python -m src.data.check_data` lists missing files/columns and the cohort counts.
- `ppmi.py`: loads the tables, keeps the OFF/untreated Part III exam per visit, uses screening values for baseline when
  needed (e.g. MoCA), applies the Hahnel et al. 2024 inclusion rules, and returns patient, visit and long (LTJMM) tables.

Raw PPMI files live OUTSIDE the repo, in `$PPMI_DATA_DIR` (default `~/PPMI/data`) on your own computer only
(see `src/paths.py`). Never commit them, and never let an AI tool read them (PPMI Data Use Agreement).

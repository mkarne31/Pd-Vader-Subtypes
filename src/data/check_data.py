"""Check a PPMI download against ppmi_config.py before running anything.

    python -m src.data.check_data                      # reads $PPMI_DATA_DIR (default ~/PPMI/data)
    python -m src.data.check_data --data-dir ~/PPMI/data

Run this in your own terminal, not through an AI tool: it reads individual-level PPMI data.

Prints which files were found, which configured columns are missing, and (if everything needed is
there) how many patients survive each inclusion rule, how many undated visits were dropped, how many
included patients have the follow-up visit, and how many items were blanked by recodes/valid ranges.
Prints counts only, never patient rows.
"""
import argparse

from src.paths import data_dir

from . import ppmi
from . import ppmi_config as C


def configured_columns():
    cols = {"status": {C.ID, C.COHORT_COL}, "demographics": {C.ID, C.SEX_COL, C.BIRTH_COL},
            "diagnosis": {C.ID, C.DX_DATE_COL}}
    for spec in C.OUTCOMES.values():
        for table, col in spec["items"]:
            cols.setdefault(table, {C.ID, C.EVENT, C.DATE}).add(col)
    cols["updrs3"] |= {C.HY_COL, C.PD_STATE_COL, C.PD_TREATMENT_COL}   # PART3_PAGE_COL is optional
    return cols


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default=None, help="default: $PPMI_DATA_DIR, else ~/PPMI/data")
    args = ap.parse_args()
    folder = data_dir(args.data_dir)

    found = ppmi.find_tables(folder)
    ok = True
    print(f"Files under {folder}:")
    for key, path in found.items():
        print(f"  {key:14s} {path.name if path else 'NOT FOUND  (pattern ' + C.TABLES[key] + ')'}")
        ok &= path is not None
    print("\nColumns:")
    for key, cols in configured_columns().items():
        if found.get(key) is None:
            continue
        header = set(ppmi.read_table(found[key]).columns)
        missing = sorted(cols - header)
        print(f"  {key:14s} {'all found' if not missing else 'MISSING ' + ', '.join(missing)}")
        ok &= not missing
    if not ok:
        print("\nFix ppmi_config.py (file patterns or column names) and run this again.")
        return
    try:
        data = ppmi.load(folder)
    except ValueError as e:
        steps = getattr(e, "steps", None)
        if steps is None:
            raise
        print("\nPatients left after each rule:")
        for label, n in steps:
            print(f"  {n:6d}  {label}")
        print("\nNo patients are left. Check COHORT_VALUE, baseline_date_range and the NHY column "
              "in ppmi_config.py.")
        raise SystemExit(1)
    print("\nPatients left after each rule:")
    for label, n in data["steps"]:
        print(f"  {n:6d}  {label}")
    p = data["patients"]
    print(f"\nIncluded: {len(p)} patients ({int(p['female'].sum())} women). Hahnel et al. 2024 had 409.")
    print(f"\nScheduled visits dropped for lacking a visit date: {data['n_undated_visits']}")
    n_v04 = int(data["visits"].loc[data["visits"][C.EVENT] == C.FOLLOWUP_EVENT, C.ID].nunique())
    print(f"Included patients with a {C.FOLLOWUP_EVENT} visit: {n_v04} of {len(p)}")
    print(f"Visits whose Part III exams still tie after all tie-breaks (row order decided): {data['n_part3_ties']}")
    print(f"Duplicate visit rows removed outside Part III: {data['n_duplicate_rows']}")
    print("Visit rows (all patients) where an item was set to missing by a recode or valid range:")
    for name, n in data["n_item_nan"].items():
        print(f"  {name:8s} {n}")
    print("\nAudit by visit (months since baseline) and sex:")
    print(data["audit"].to_string(index=False))


if __name__ == "__main__":
    main()

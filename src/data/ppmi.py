"""Load PPMI study-data files into the tables the Hahnel et al. 2024 reproduction needs.

    data = load(src.paths.data_dir())   # PPMI CSVs, kept OUTSIDE the repo (see src/paths.py)
    data["patients"]   one row per included patient, indexed by PATNO:
                       female (1 = woman), age_dx, dx_date, bl_date, years_dx_to_bl, hy_bl, n_visits
    data["visits"]     one row per patient x annual visit: EVENT_ID, grid (0..T-1), visit_date,
                       years_since_dx, years_since_bl, the 7 outcomes in raw units, hy, pd_state
    data["long"]       (PATNO, grid, years_since_dx, outcome, value): the LTJMM input
    data["steps"]      patients left after each inclusion rule (counts only)

File and column names live in ppmi_config.py. Check them with `python -m src.data.check_data`.
"""
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from . import ppmi_config as C


def normalize_name(name):
    return re.sub(r"_+", "_", re.sub(r"[^a-z0-9]+", "_", name.lower()))


def find_tables(data_dir, patterns=None):
    """Map each table key to the newest matching file under data_dir (or None)."""
    patterns = patterns or C.TABLES
    files = [p for p in Path(data_dir).rglob("*") if p.suffix.lower() in (".csv", ".xlsx")]
    found = {}
    for key, pat in patterns.items():
        hits = sorted((p for p in files if re.match(pat, normalize_name(p.name))),
                      key=lambda p: p.stat().st_mtime)
        found[key] = hits[-1] if hits else None
    return found


def read_table(path):
    path = Path(path)
    if path.suffix.lower() == ".xlsx":
        return pd.read_excel(path)
    return pd.read_csv(path, low_memory=False)


def load_tables(data_dir):
    return {k: (read_table(p) if p is not None else None) for k, p in find_tables(data_dir).items()}


def parse_date(values):
    """PPMI dates are "MM/YYYY"; birth dates are sometimes a bare year (read as 1 July)."""
    s = pd.Series(values).astype("string").str.strip()
    out = pd.to_datetime(s, format="%m/%Y", errors="coerce")
    year_only = s.str.fullmatch(r"\d{4}(\.0)?").fillna(False).astype(bool)
    if year_only.any():
        out[year_only] = pd.to_datetime(s[year_only].str[:4] + "-07-01")
    rest = out.isna() & s.notna()
    if rest.any():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            out[rest] = pd.to_datetime(s[rest], errors="coerce")
    return out


def years_between(later, earlier):
    return (pd.to_datetime(later) - pd.to_datetime(earlier)).dt.days / 365.25


def select_part3_exam(df):
    """Keep one Part III exam per visit: OFF or untreated first, then unknown state, then ON."""
    state = df[C.PD_STATE_COL].astype("string").str.strip().str.upper() if C.PD_STATE_COL in df else None
    treat = pd.to_numeric(df[C.PD_TREATMENT_COL], errors="coerce") if C.PD_TREATMENT_COL in df else None
    off = pd.Series(False, index=df.index)
    on = pd.Series(False, index=df.index)
    if state is not None:
        off |= (state == "OFF").fillna(False)
        on |= (state == "ON").fillna(False)
    if treat is not None:
        off |= (treat == 0).fillna(False)
    rank = np.where(off, 0, np.where(on, 2, 1))
    out = df.assign(_rank=rank).sort_values([C.ID, C.EVENT, "_rank"], kind="stable")
    out = out.drop_duplicates([C.ID, C.EVENT], keep="first")
    if C.DROP_ON_ONLY_PART3:
        out = out[out["_rank"] < 2]
    return out.drop(columns="_rank")


def build_visits(tables):
    """One row per (PATNO, EVENT_ID) with the 7 outcomes in raw units, H&Y and medication state."""
    needed = {}
    for spec in C.OUTCOMES.values():
        for table, col in spec["items"]:
            needed.setdefault(table, set()).add(col)
    needed.setdefault("updrs3", set()).update({C.HY_COL, C.PD_STATE_COL, C.PD_TREATMENT_COL})

    frames = []
    for key, cols in needed.items():
        df = tables.get(key)
        if df is None:
            warnings.warn(f"table '{key}' not found; outcomes that need it will be missing")
            continue
        keep = [c for c in sorted(cols) if c in df.columns]
        df = df[[C.ID, C.EVENT] + ([C.DATE] if C.DATE in df.columns else []) + keep].copy()
        df = select_part3_exam(df) if key == "updrs3" else df.drop_duplicates([C.ID, C.EVENT], keep="last")
        frames.append(df.set_index([C.ID, C.EVENT]).add_prefix(f"{key}:"))
    if not frames:
        raise ValueError("none of the visit tables were found")
    v = pd.concat(frames, axis=1, join="outer")

    out = pd.DataFrame(index=v.index)
    for name, spec in C.OUTCOMES.items():
        cols = [f"{t}:{c}" for t, c in spec["items"]]
        required = [f"{t}:{c}" for t, c in spec["items"] if c not in spec.get("optional", [])]
        if any(c not in v.columns for c in required):
            out[name] = np.nan
            continue
        vals = v[[c for c in cols if c in v.columns]].apply(pd.to_numeric, errors="coerce")
        vals = vals.mask(vals.isin(spec.get("missing_codes", [])))
        complete = vals[required].notna().all(axis=1)
        agg = vals.sum(axis=1, min_count=1) if spec["combine"] == "sum" else vals.mean(axis=1)
        out[name] = agg.where(complete)

    date_cols = sorted([c for c in v.columns if c.endswith(f":{C.DATE}")],
                       key=lambda c: not c.startswith("updrs3:"))      # prefer the Part III date
    dates = pd.concat([parse_date(v[c]).rename(c) for c in date_cols], axis=1) if date_cols else None
    out["visit_date"] = dates.bfill(axis=1).iloc[:, 0].to_numpy() if dates is not None else pd.NaT
    out["hy"] = pd.to_numeric(v.get(f"updrs3:{C.HY_COL}"), errors="coerce")
    out["pd_state"] = v.get(f"updrs3:{C.PD_STATE_COL}")
    out["pd_treatment"] = pd.to_numeric(v.get(f"updrs3:{C.PD_TREATMENT_COL}"), errors="coerce")
    out["hy"] = out["hy"].mask(out["hy"] > 5)        # 101 etc. = unable to rate
    return out.reset_index()


def screening_fallback(visits, columns):
    """Fill baseline values that were only measured at screening (e.g. MoCA), as Hahnel et al. did."""
    v = visits.copy()
    sc = v[v[C.EVENT] == C.SCREENING_EVENT].set_index(C.ID)
    is_bl = v[C.EVENT] == "BL"
    for col in columns:
        fill = v.loc[is_bl, C.ID].map(sc[col]) if col in sc else None
        if fill is not None:
            v.loc[is_bl, col] = v.loc[is_bl, col].fillna(fill)
    return v


def build_patients(tables):
    status, demo, dx = tables.get("status"), tables.get("demographics"), tables.get("diagnosis")
    if status is None or demo is None or dx is None:
        raise ValueError("Participant_Status, Demographics and PD_Diagnosis_History are all required")
    p = status[[C.ID, C.COHORT_COL]].drop_duplicates(C.ID, keep="last")
    p = p.merge(demo[[C.ID, C.SEX_COL, C.BIRTH_COL]].drop_duplicates(C.ID, keep="last"), on=C.ID, how="left")
    p = p.merge(dx[[C.ID, C.DX_DATE_COL]].drop_duplicates(C.ID, keep="last"), on=C.ID, how="left")
    sex = pd.to_numeric(p[C.SEX_COL], errors="coerce")
    p["female"] = np.where(sex.isna(), np.nan, sex.isin(C.FEMALE_CODES).astype(float))
    p["birth_date"] = parse_date(p[C.BIRTH_COL])
    p["dx_date"] = parse_date(p[C.DX_DATE_COL])
    p["is_pd"] = p[C.COHORT_COL].astype("string").str.strip().str.lower() == C.COHORT_VALUE.lower()
    return p[[C.ID, "is_pd", "female", "birth_date", "dx_date"]]


def select_cohort(patients, visits, criteria=None):
    """Apply the Hahnel et al. inclusion rules. Returns (patients indexed by PATNO, steps)."""
    cr = {**C.CRITERIA, **(criteria or {})}
    steps = []
    p = patients.copy()

    def step(label, keep):
        nonlocal p
        p = p[keep.fillna(False).astype(bool) if isinstance(keep, pd.Series) else keep]
        steps.append((label, int(len(p))))

    steps.append(("participants in the download", int(len(p))))
    step("PD cohort", p["is_pd"])
    bl = visits[visits[C.EVENT] == "BL"].drop_duplicates(C.ID).set_index(C.ID)
    p = p[p[C.ID].isin(bl.index)].copy()
    steps.append(("has a baseline visit", int(len(p))))
    p["bl_date"] = p[C.ID].map(bl["visit_date"])
    p["hy_bl"] = p[C.ID].map(bl["hy"])
    p["pd_treatment_bl"] = p[C.ID].map(bl["pd_treatment"])
    lo, hi = (pd.Timestamp(d) for d in cr["baseline_date_range"])
    step(f"baseline between {lo.date()} and {hi.date()}", p["bl_date"].between(lo, hi))
    p["years_dx_to_bl"] = years_between(p["bl_date"], p["dx_date"])
    # dates have month precision, so allow a diagnosis up to a month "after" baseline
    step(f"diagnosis <= {cr['max_years_dx_to_baseline']} years before baseline",
         p["years_dx_to_bl"].between(-1 / 12, cr["max_years_dx_to_baseline"]))
    step(f"Hoehn & Yahr <= {cr['max_hy_baseline']} at baseline", p["hy_bl"] <= cr["max_hy_baseline"])
    if cr["require_untreated_baseline"]:
        step("untreated at baseline (or unknown)", p["pd_treatment_bl"].fillna(0) == 0)
    step(f"age > {cr['min_age']} at baseline", years_between(p["bl_date"], p["birth_date"]) > cr["min_age"])
    step("sex recorded", p["female"].notna())

    grid = grid_visits(visits, p.set_index(C.ID), cr)
    n_visits = grid.groupby(C.ID).size()
    p["n_visits"] = p[C.ID].map(n_visits).fillna(0).astype(int)
    step(f">= {cr['min_visits']} annual visits with data", p["n_visits"] >= cr["min_visits"])
    p["age_dx"] = years_between(p["dx_date"], p["birth_date"])
    return p.set_index(C.ID), steps


def grid_visits(visits, patients, criteria=None):
    """Annual visits (VISIT_GRID) of the given patients with time variables; drops empty visits."""
    cr = {**C.CRITERIA, **(criteria or {})}
    v = visits[visits[C.EVENT].isin(C.VISIT_GRID) & visits[C.ID].isin(patients.index)].copy()
    v = v[v["visit_date"].isna() | (v["visit_date"] <= pd.Timestamp(cr["max_visit_date"]))]
    v = v[v[C.OUTCOME_NAMES].notna().any(axis=1)]
    v["grid"] = v[C.EVENT].map(C.VISIT_GRID).astype(int)
    v["years_since_dx"] = years_between(v["visit_date"], v[C.ID].map(patients["dx_date"]))
    v["years_since_bl"] = years_between(v["visit_date"], v[C.ID].map(patients["bl_date"]))
    return v.sort_values([C.ID, "grid"]).reset_index(drop=True)


def to_long(visits):
    """LTJMM input: one row per (patient, visit, outcome) with an observed value and a visit date."""
    long = visits.melt(id_vars=[C.ID, "grid", "years_since_dx"], value_vars=C.OUTCOME_NAMES,
                       var_name="outcome", value_name="value")
    return long.dropna(subset=["value", "years_since_dx"]).reset_index(drop=True)


def grid_arrays(visits, subjects, n_steps=None):
    """(N, T) years since diagnosis per grid visit (NaN if missing) and the 0/1 visit mask."""
    T = n_steps or len(C.VISIT_GRID)
    pos = {p: i for i, p in enumerate(subjects)}
    t = np.full((len(subjects), T), np.nan)
    v = visits[visits[C.ID].isin(pos)]
    t[v[C.ID].map(pos).to_numpy(), v["grid"].to_numpy()] = v["years_since_dx"].to_numpy()
    return t, (~np.isnan(t)).astype(float)


def baseline_features(visits, subjects, columns=None):
    """Raw baseline (BL, with screening fallback) values used to predict the subtype: (N, F)."""
    columns = columns or C.BASELINE_PREDICTORS
    bl = visits[visits["grid"] == 0].drop_duplicates(C.ID).set_index(C.ID)
    return bl.reindex(subjects)[columns].to_numpy(dtype=float)


def audit(patients, visits):
    """Counts and missingness by sex and visit (aggregate numbers only)."""
    v = visits.merge(patients[["female"]], left_on=C.ID, right_index=True)
    rows = []
    for (g, female), d in v.groupby(["grid", "female"]):
        row = {"visit": int(g), "sex": "women" if female == 1 else "men", "patients": int(d[C.ID].nunique())}
        for o in C.OUTCOME_NAMES:
            row[f"missing_{o}_%"] = round(100 * d[o].isna().mean(), 1)
        rows.append(row)
    return pd.DataFrame(rows)


def load(data_dir, criteria=None):
    tables = load_tables(data_dir)
    visits_all = screening_fallback(build_visits(tables), C.OUTCOME_NAMES + ["hy"])
    patients, steps = select_cohort(build_patients(tables), visits_all, criteria)
    visits = grid_visits(visits_all, patients, criteria)
    return {"patients": patients, "visits": visits, "long": to_long(visits), "steps": steps,
            "audit": audit(patients, visits)}

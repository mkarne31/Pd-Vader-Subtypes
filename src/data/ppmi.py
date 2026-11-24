"""Load PPMI study-data files into the tables the Hahnel et al. 2024 reproduction needs.

    data = load(src.paths.data_dir())   # PPMI CSVs, kept OUTSIDE the repo (see src/paths.py)
    data["patients"]   one row per included patient, indexed by PATNO:
                       female (1 = woman), age_dx, dx_date, bl_date, years_dx_to_bl, hy_bl, n_visits
    data["visits"]     one row per patient x scheduled visit (BL..V17): EVENT_ID, grid (= months since
                       baseline, see ppmi_config.VISIT_GRID), visit_date, years_since_dx,
                       years_since_bl, the 7 outcomes in raw units, hy, pd_state
    data["long"]       (PATNO, grid, years_since_dx, outcome, value): the LTJMM input
    data["steps"]      patients left after each inclusion rule (counts only)
    data["audit"]      counts and missingness by month and sex (counts only)
    data["n_undated_visits"]  scheduled visits of included patients dropped for lacking a visit date
    data["n_part3_ties"]      visits whose Part III exams still tie after every tie-break (row order decided)
    data["n_duplicate_rows"]  duplicate (PATNO, EVENT_ID) rows removed outside Part III
    data["n_item_nan"]        per outcome: visit rows where an item was set to missing by a recode
                              or valid range (all patients in the download; counts only)

Cleaning: items go through the recode map and valid range of ppmi_config.OUTCOMES (e.g. 101 =
"unable to rate" becomes missing, SCOPA-AUT code 9 is recoded per item). The Part III exam of a
visit is chosen by select_part3_exam; the visit's treatment flag is the maximum over ALL its
exams, including the ON exam that is not used for scores. Dates have month precision, so
years_between does month arithmetic.

File and column names live in ppmi_config.py. Check them with `python -m src.data.check_data`.
"""
import os
import re
import sys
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
    """Years from `earlier` to `later` by month arithmetic (days are ignored: PPMI dates are MM/YYYY)."""
    later, earlier = pd.to_datetime(later), pd.to_datetime(earlier)
    if len(later) == 0:
        return pd.Series([], index=later.index, dtype=float)
    months = (later.dt.year - earlier.dt.year) * 12 + (later.dt.month - earlier.dt.month)
    return months / 12


def select_part3_exam(df):
    """Keep one Part III exam per visit (PATNO, EVENT_ID).

    Preference: OFF or untreated first, then unknown state, then ON. Ties within the same rank are
    broken deterministically: the row with NP3TOT present, then the earlier INFODT, then the
    original row order (stable sort). A visit that only has ON exams is kept as a row (so its date
    and treatment flag survive) but with every Part III measurement set to missing when
    DROP_ON_ONLY_PART3 is on. The kept row's PDTRTMNT is the max over ALL exams of the visit
    (1 if any exam says treated, NaN only if every exam is missing it), so dropping the ON exam
    cannot hide that the patient was treated.
    """
    state = df[C.PD_STATE_COL].astype("string").str.strip().str.upper() if C.PD_STATE_COL in df else None
    treat = pd.to_numeric(df[C.PD_TREATMENT_COL], errors="coerce") if C.PD_TREATMENT_COL in df else None
    off = pd.Series(False, index=df.index)
    on = pd.Series(False, index=df.index)
    if state is not None:
        off |= (state == "OFF").fillna(False)
        on |= (state == "ON").fillna(False)
    if treat is not None:
        off |= (treat == 0).fillna(False)
    if C.PART3_PAGE_COL in df:      # blank (or absent) PDSTATE: the page name says ON/OFF
        blank = pd.Series(True, index=df.index) if state is None else (state.isna() | (state == ""))
        page = df[C.PART3_PAGE_COL].astype("string").str.strip().str.upper()
        on |= (blank & page.isin([x.upper() for x in C.PART3_ON_PAGES])).fillna(False)
    rank = np.where(off, 0, np.where(on, 2, 1))
    no_total = df["NP3TOT"].isna() if "NP3TOT" in df else pd.Series(False, index=df.index)
    date = parse_date(df[C.DATE]).to_numpy() if C.DATE in df else np.full(len(df), np.datetime64("NaT"))
    work = df.assign(_rank=rank, _no_total=no_total.to_numpy(), _date=date)
    if treat is not None:
        work["_visit_treat"] = treat.groupby([df[C.ID], df[C.EVENT]]).transform("max")
    keys = [C.ID, C.EVENT, "_rank", "_no_total", "_date"]
    out = work.sort_values(keys, kind="stable")
    same = out[keys].eq(out[keys].shift()) | (out[keys].isna() & out[keys].shift().isna())
    n_ties = int(same.all(axis=1).groupby([out[C.ID], out[C.EVENT]]).any().sum())
    out = out.drop_duplicates([C.ID, C.EVENT], keep="first").copy()
    if treat is not None:
        out[C.PD_TREATMENT_COL] = out["_visit_treat"]
    if C.DROP_ON_ONLY_PART3:
        keep_cols = [c for c in (C.ID, C.EVENT, C.DATE, C.PD_STATE_COL, C.PD_TREATMENT_COL) if c in out]
        measure = [c for c in out.columns if c not in keep_cols and not c.startswith("_")]
        out.loc[out["_rank"] == 2, measure] = np.nan
    out = out.drop(columns=[c for c in out.columns if c.startswith("_")])
    out.attrs["n_part3_ties"] = n_ties
    return out


def keep_most_complete(df, item_cols):
    """One row per (PATNO, EVENT_ID): the row with most non-missing items, then the earlier INFODT, then
    the original order (stable)."""
    n_items = df[item_cols].notna().sum(axis=1) if item_cols else pd.Series(0, index=df.index)
    date = parse_date(df[C.DATE]).to_numpy() if C.DATE in df else np.full(len(df), np.datetime64("NaT"))
    work = df.assign(_n=-n_items.to_numpy(), _date=date)
    work = work.sort_values([C.ID, C.EVENT, "_n", "_date"], kind="stable")
    return work.drop_duplicates([C.ID, C.EVENT], keep="first").drop(columns=["_n", "_date"])


def build_visits(tables):
    """One row per (PATNO, EVENT_ID) with the 7 outcomes in raw units, H&Y and medication state."""
    needed = {}
    for spec in C.OUTCOMES.values():
        for table, col in spec["items"]:
            needed.setdefault(table, set()).add(col)
    needed.setdefault("updrs3", set()).update({C.HY_COL, C.PD_STATE_COL, C.PD_TREATMENT_COL})

    frames = []
    n_ties = n_dups = 0
    for key, cols in needed.items():
        df = tables.get(key)
        if df is None:
            warnings.warn(f"table '{key}' not found; outcomes that need it will be missing")
            continue
        keep = [c for c in sorted(cols) if c in df.columns]
        extra = [c for c in (C.PART3_PAGE_COL,) if key == "updrs3" and c in df.columns]
        df = df[[C.ID, C.EVENT] + ([C.DATE] if C.DATE in df.columns else []) + keep + extra].copy()
        if key == "updrs3":
            df = select_part3_exam(df)
            n_ties += df.attrs.get("n_part3_ties", 0)
            df = df.drop(columns=extra)
        else:
            n_before = len(df)
            df = keep_most_complete(df, keep)
            n_dups += n_before - len(df)
        frames.append(df.set_index([C.ID, C.EVENT]).add_prefix(f"{key}:"))
    if not frames:
        raise ValueError("none of the visit tables were found")
    v = pd.concat(frames, axis=1, join="outer")

    out = pd.DataFrame(index=v.index)
    n_item_nan = {}
    for name, spec in C.OUTCOMES.items():
        cols = [f"{t}:{c}" for t, c in spec["items"]]
        required = [f"{t}:{c}" for t, c in spec["items"] if c not in spec.get("optional", [])]
        if any(c not in v.columns for c in required):
            out[name] = np.nan
            n_item_nan[name] = 0
            continue
        raw = v[[c for c in cols if c in v.columns]].apply(pd.to_numeric, errors="coerce")
        vals = raw.mask(raw.isin(spec.get("missing_codes", [])))
        for col, mapping in spec.get("recode", {}).items():       # per-item recoding, then ranges
            key = next((f"{t}:{c}" for t, c in spec["items"] if c == col), None)
            if key in vals.columns:
                for code, new in mapping.items():
                    vals[key] = vals[key].mask(vals[key] == code, np.nan if new is None else new)
        rng = spec.get("valid_range")
        if rng is not None:
            for t, c in spec["items"]:
                key = f"{t}:{c}"
                lo, hi = rng[c] if isinstance(rng, dict) else rng
                if key in vals.columns:
                    vals[key] = vals[key].mask((vals[key] < lo) | (vals[key] > hi))
        n_item_nan[name] = int((raw.notna() & vals.isna()).any(axis=1).sum())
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
    out = out.reset_index()
    out.attrs["n_item_nan"] = n_item_nan
    out.attrs["n_part3_ties"] = n_ties
    out.attrs["n_duplicate_rows"] = n_dups
    return out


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
    gen_cols = [c for c in C.GENETIC_ENROLL_COLS if c in status.columns]
    p = status[[C.ID, C.COHORT_COL] + gen_cols].drop_duplicates(C.ID, keep="last")
    p["genetic"] = (p[gen_cols].apply(pd.to_numeric, errors="coerce") == 1).any(axis=1) if gen_cols else False
    p = p.merge(demo[[C.ID, C.SEX_COL, C.BIRTH_COL]].drop_duplicates(C.ID, keep="last"), on=C.ID, how="left")
    p = p.merge(dx[[C.ID, C.DX_DATE_COL]].drop_duplicates(C.ID, keep="last"), on=C.ID, how="left")
    sex = pd.to_numeric(p[C.SEX_COL], errors="coerce")
    p["female"] = np.where(sex.isna(), np.nan, sex.isin(C.FEMALE_CODES).astype(float))
    p["birth_date"] = parse_date(p[C.BIRTH_COL])
    p["dx_date"] = parse_date(p[C.DX_DATE_COL])
    p["is_pd"] = p[C.COHORT_COL].astype("string").str.strip().str.lower() == C.COHORT_VALUE.lower()
    return p[[C.ID, "is_pd", "genetic", "female", "birth_date", "dx_date"]]


def select_cohort(patients, visits, criteria=None):
    """Apply the Hahnel et al. inclusion rules. Returns (patients indexed by PATNO, steps)."""
    cr = {**C.CRITERIA, **(criteria or {})}
    steps = []
    p = patients.copy()

    def check_empty():
        if len(p) == 0:
            table = "\n".join(f"  {n:6d}  {label}" for label, n in steps)
            err = ValueError(f"no patients left after the last rule:\n{table}")
            err.steps = list(steps)
            raise err

    def step(label, keep):
        nonlocal p
        p = p[keep.fillna(False).astype(bool) if isinstance(keep, pd.Series) else keep]
        steps.append((label, int(len(p))))
        check_empty()

    steps.append(("participants in the download", int(len(p))))
    step("PD cohort", p["is_pd"])
    bl = visits[visits[C.EVENT] == "BL"].drop_duplicates(C.ID).set_index(C.ID)
    p = p[p[C.ID].isin(bl.index)].copy()
    steps.append(("has a baseline visit", int(len(p))))
    check_empty()
    p["bl_date"] = p[C.ID].map(bl["visit_date"])
    p["hy_bl"] = p[C.ID].map(bl["hy"])
    p["pd_treatment_bl"] = p[C.ID].map(bl["pd_treatment"])
    lo, hi = (pd.Timestamp(d) for d in cr["baseline_date_range"])
    step(f"baseline between {lo.date()} and {hi.date()}", p["bl_date"].between(lo, hi))
    if cr.get("exclude_genetic"):
        step("not enrolled in a genetic cohort", ~p["genetic"].astype(bool))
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
    step(f">= {cr['min_visits']} visits with data", p["n_visits"] >= cr["min_visits"])
    p["age_dx"] = years_between(p["dx_date"], p["birth_date"])
    return p.set_index(C.ID), steps


def grid_visits(visits, patients, criteria=None):
    """Scheduled visits (VISIT_GRID) of the given patients with time variables; drops empty visits.

    Visits without a visit_date are dropped first (they cannot be placed in time); their number is
    stored in the result's .attrs["n_undated_visits"]. "grid" is months since baseline.
    """
    cr = {**C.CRITERIA, **(criteria or {})}
    v = visits[visits[C.EVENT].isin(C.VISIT_GRID) & visits[C.ID].isin(patients.index)].copy()
    n_undated = int(v["visit_date"].isna().sum())
    v = v[v["visit_date"].notna() & (v["visit_date"] <= pd.Timestamp(cr["max_visit_date"]))]
    v = v[v[C.OUTCOME_NAMES].notna().any(axis=1)]
    v["grid"] = v[C.EVENT].map(C.VISIT_GRID).astype(int)
    v["years_since_dx"] = years_between(v["visit_date"], v[C.ID].map(patients["dx_date"]))
    v["years_since_bl"] = years_between(v["visit_date"], v[C.ID].map(patients["bl_date"]))
    v = v.sort_values([C.ID, "grid"]).reset_index(drop=True)
    v.attrs["n_undated_visits"] = n_undated
    return v


def to_long(visits):
    """LTJMM input: one row per (patient, visit, outcome) with an observed value and a visit date."""
    long = visits.melt(id_vars=[C.ID, "grid", "years_since_dx"], value_vars=C.OUTCOME_NAMES,
                       var_name="outcome", value_name="value")
    return long.dropna(subset=["value", "years_since_dx"]).reset_index(drop=True)


def grid_arrays(visits, subjects, n_steps=None):
    """(N, T) years since diagnosis per scheduled visit (NaN if missing) and the 0/1 visit mask.

    Column j is the j-th event of ppmi_config.VISIT_GRID (BL, V01, ..., V17); T = len(VISIT_GRID).
    """
    T = n_steps or len(C.VISIT_GRID)
    col = {ev: j for j, ev in enumerate(C.VISIT_GRID)}
    pos = {p: i for i, p in enumerate(subjects)}
    t = np.full((len(subjects), T), np.nan)
    v = visits[visits[C.ID].isin(pos) & visits[C.EVENT].isin(col)]
    j = v[C.EVENT].map(col).to_numpy()
    ok = j < T
    t[v[C.ID].map(pos).to_numpy()[ok], j[ok]] = v["years_since_dx"].to_numpy()[ok]
    return t, (~np.isnan(t)).astype(float)


def baseline_features(visits, subjects, columns=None):
    """Raw baseline (BL, with screening fallback) values used to predict the subtype: (N, F)."""
    columns = columns or C.BASELINE_PREDICTORS
    bl = visits[visits["grid"] == 0].drop_duplicates(C.ID).set_index(C.ID)
    return bl.reindex(subjects)[columns].to_numpy(dtype=float)


def followup_features(visits, subjects, columns=None, event=C.FOLLOWUP_EVENT):
    """Hahnel's "baseline + one follow-up visit" predictors: (N, 2F) in the order
    [f1, d1, f2, d2, ...] where f = baseline value and d = value at `event` minus baseline
    (NaN if either is missing, or if the patient has no such visit)."""
    columns = columns or C.BASELINE_PREDICTORS
    base = baseline_features(visits, subjects, columns)
    fu = visits[visits[C.EVENT] == event].drop_duplicates(C.ID).set_index(C.ID)
    follow = fu.reindex(subjects)[columns].to_numpy(dtype=float)
    out = np.empty((len(base), 2 * len(columns)))
    out[:, 0::2] = base
    out[:, 1::2] = follow - base
    return out


def audit(patients, visits):
    """Counts and missingness by sex and visit (aggregate numbers only). "visit" = months since baseline."""
    v = visits.merge(patients[["female"]], left_on=C.ID, right_index=True)
    rows = []
    for (g, female), d in v.groupby(["grid", "female"]):
        row = {"visit": int(g), "event": d[C.EVENT].iloc[0], "sex": "women" if female == 1 else "men",
               "patients": int(d[C.ID].nunique())}
        for o in C.OUTCOME_NAMES:
            row[f"missing_{o}_%"] = round(100 * d[o].isna().mean(), 1)
        rows.append(row)
    return pd.DataFrame(rows)


def active_cohort():
    """Name of the cohort to use: $PPMI_COHORT (default "hahnel"); see ppmi_config.COHORTS."""
    name = os.environ.get("PPMI_COHORT", "hahnel").strip().lower() or "hahnel"
    if name not in C.COHORTS:
        raise ValueError(f"PPMI_COHORT={name!r} is not one of {sorted(C.COHORTS)}")
    return name


def load(data_dir, criteria=None):
    """Load the cohort. criteria=None uses the active cohort ($PPMI_COHORT); a dict overrides it."""
    cohort = active_cohort() if criteria is None else "custom"
    if criteria is None:
        criteria = C.COHORTS[cohort]
    if cohort != "hahnel":
        print(f"[ppmi] cohort: {cohort}", file=sys.stderr, flush=True)
    tables = load_tables(data_dir)
    raw = build_visits(tables)
    n_item_nan = dict(raw.attrs.get("n_item_nan", {}))
    visits_all = screening_fallback(raw, C.OUTCOME_NAMES + ["hy"])
    patients, steps = select_cohort(build_patients(tables), visits_all, criteria)
    visits = grid_visits(visits_all, patients, criteria)
    return {"patients": patients, "visits": visits, "long": to_long(visits), "steps": steps,
            "audit": audit(patients, visits), "n_undated_visits": visits.attrs["n_undated_visits"],
            "n_item_nan": n_item_nan, "n_part3_ties": raw.attrs.get("n_part3_ties", 0),
            "n_duplicate_rows": raw.attrs.get("n_duplicate_rows", 0), "cohort": cohort}


def later_decline(visits, subjects, window=(24, 48), columns=("updrs2", "updrs3")):
    """Real later decline in raw units (RQ2 outcome; no model involved).

    For each patient: sum of `columns` at baseline (grid == 0) and at the LATEST visit whose grid
    (months since baseline) lies in [window[0], window[1]] and has all `columns` present. Returns
    (change, month): `change` is (later - baseline) per year between the two visit dates (month
    arithmetic; grid months / 12 if a date is missing), NaN if either value is missing; `month` is the
    grid month of the later visit used (NaN if none). Both are float arrays aligned with `subjects`.
    """
    columns = list(columns)
    subjects = np.asarray(subjects)
    v = visits.copy()
    v["_total"] = v[columns].sum(axis=1, min_count=len(columns))
    bl = v[v["grid"] == 0].drop_duplicates(C.ID).set_index(C.ID)
    lo, hi = window
    lat = v[(v["grid"] >= lo) & (v["grid"] <= hi) & v["_total"].notna()]
    lat = lat.sort_values([C.ID, "grid"]).drop_duplicates(C.ID, keep="last").set_index(C.ID)
    b = bl.reindex(subjects)
    l = lat.reindex(subjects)
    d_total = (l["_total"] - b["_total"]).to_numpy(dtype=float)
    months = (l["grid"] - b["grid"]).to_numpy(dtype=float)
    dates = (l["visit_date"].reset_index(drop=True), b["visit_date"].reset_index(drop=True))
    ok = dates[0].notna() & dates[1].notna()
    years = months / 12
    if ok.any():
        yrs = years_between(dates[0][ok], dates[1][ok])
        years[ok.to_numpy()] = yrs.to_numpy(dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        change = np.where(years > 0, d_total / years, np.nan)
    return change, l["grid"].to_numpy(dtype=float)

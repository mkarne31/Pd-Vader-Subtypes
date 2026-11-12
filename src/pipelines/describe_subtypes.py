"""Describe the subtypes by sex: Table 1, time to starting dopaminergic treatment, and LEDD.

    python -m src.pipelines.describe_subtypes [--labels PATH] [--label-col fast] [--data-dir DIR] [--out DIR]
    python -m src.pipelines.describe_subtypes --list-columns      # column names of the optional tables only

Run it in a plain terminal (no AI tools: it reads PPMI data and patient-level labels).

Labels: a CSV with PATNO and a label column. Default: $PPMI_RESULTS_DIR/rq1/subtypes.csv with column `fast`
(0 = slow, 1 = fast). With --label-col rule_subtype the default is $PPMI_RESULTS_DIR/rq4/rule_subtypes.csv
(Fereshtehnejad subtypes; "unclassified" patients are left out). Patients of the cohort without a label are
left out and counted.

1. Table 1 by subtype x sex (and by subtype, by sex, and overall): age at baseline, age at diagnosis, years from
   diagnosis to baseline, education (if the Socio-Economics table is in the download), H&Y stage 2 at baseline,
   the 7 outcomes at baseline in raw units (BL, screening fallback as in ppmi.load), number of grid visits, and
   follow-up years. Median [IQR] for continuous variables, n (%) for binary ones, and the standardized mean
   difference (women - men) within each subtype. Descriptive only, no tests.
2. Time to starting dopaminergic treatment from the Part III treatment flag (PDTRTMNT, the visit's maximum over
   all its exams): the event time is the first grid visit flagged as treated (an upper bound: treatment started
   between that visit and the one before), censored at the last visit with a recorded flag. Kaplan-Meier by
   subtype x sex: median, % treated by 1, 2 and 3 years with the number at risk; log-rank tests between subtypes
   within each sex and between women and men within each subtype.
3. LEDD (only if the LEDD concomitant-medication log is in the download): total levodopa-equivalent daily dose
   at 1, 2 and 3 years after baseline (sum over the medications active on that date; COMT inhibitors given as
   "LD x 0.33" add that share of the concurrent levodopa dose). Only patients followed up to that time count.

Small cells: counts of 1-4 patients are shown as "<5" and the matching percentages and medians are hidden;
Kaplan-Meier estimates are hidden when fewer than 5 patients are at risk.

Outputs in $PPMI_RESULTS_DIR/describe_<label-col> (aggregate only): summary.json, table1.csv, treatment.csv,
ledd.csv (if LEDD was found), run.log. Nothing patient-level is written.
"""
import argparse
import os
import re

import numpy as np
import pandas as pd
from scipy import stats

from src.data import ppmi
from src.data import ppmi_config as C
from src.eval import rule_based as R
from src.paths import data_dir, outside_repo, results_dir
from src.pipelines.common import MIN_CELL, make_logger, results_base, small, write_json

# ---- Optional tables (names from memory: VERIFY with --list-columns) ------------------------------------------
LEDD_TABLE = {"ledd": r"^ledd_concomitant_medication_log"}          # LEDD_Concomitant_Medication_Log   VERIFY
LEDD_DRUG_COL = "LEDTRT"           # medication name                                                     VERIFY
LEDD_VALUE_COL = "LEDD"            # number, or "LD x 0.33" / "LD x 0.5" for COMT inhibitors             VERIFY
LEDD_START_COL = "STARTDT"         # "MM/YYYY"                                                           VERIFY
LEDD_STOP_COL = "STOPDT"           # "MM/YYYY", blank while still taken                                  VERIFY
LEVODOPA_PATTERN = r"levodopa|carbidopa|sinemet|rytary|stalevo|madopar|duopa|parcopa"            # VERIFY
COMT_PATTERN = r"^\s*ld\s*[x*×]\s*([0-9]*\.?[0-9]+)\s*$"     # "LD x 0.33" -> 0.33                 VERIFY
SOCIO_TABLE = {"socio": r"^socio_economics"}                       # Socio-Economics                     VERIFY
EDUC_COL = "EDUCYRS"               # years of education                                                  VERIFY
EDUC_RANGE = (0, 40)               # values outside become missing                                       VERIFY

YEARS = (1, 2, 3)                  # time points for "% treated by" and LEDD
FOLLOWUP_TOLERANCE = 0.25          # LEDD at year y counts patients followed up to at least y - 3 months

SEXES = (("women", 1), ("men", 0))


# ---- labels and groups --------------------------------------------------------------------------------------
def read_labels(path, col):
    """Series PATNO -> subtype name (NaN for unclassified / missing) and the order of the subtype names."""
    df = pd.read_csv(path)
    if C.ID not in df.columns or col not in df.columns:
        raise SystemExit(f"{path} needs columns {C.ID} and {col}")
    s = df.drop_duplicates(C.ID).set_index(C.ID)[col]
    vals = set(s.dropna().unique().tolist())
    if vals <= {0, 1} and col == "fast":
        return s.map({0: "slow", 1: "fast"}), ["slow", "fast"]
    if all(isinstance(v, (int, float, np.integer, np.floating)) for v in vals):
        names = s.map(lambda v: np.nan if pd.isna(v) else f"{col}_{int(v)}")
        return names, sorted(names.dropna().unique(), key=lambda x: int(x.rsplit("_", 1)[1]))
    s = s.map(lambda v: np.nan if pd.isna(v) or str(v) == R.UNCLASSIFIED else str(v)).astype(object)
    present = [str(v) for v in s.dropna().unique()]
    order = [v for v in R.ORDER if v in present] + sorted(v for v in present if v not in R.ORDER)
    return s, order


def group_masks(labels, female, order):
    """[(subtype or "all", sex or "all", mask)] in display order."""
    labels = np.asarray(labels, dtype=object)
    female = np.asarray(female)
    alls = np.ones(len(labels), dtype=bool)
    out = [("all", "all", alls)]
    out += [(g, "all", labels == g) for g in order]
    out += [("all", s, female == v) for s, v in SEXES]
    out += [(g, s, (labels == g) & (female == v)) for g in order for s, v in SEXES]
    return out


def col_name(sub, sex):
    return f"{sub} | {sex}"


# ---- Table 1 --------------------------------------------------------------------------------------------------
def describe_continuous(x):
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    n = len(x)
    if n < MIN_CELL:
        return {"n": small(n), "hidden": n > 0, "summary": f"n<{MIN_CELL}" if n else "-"}
    q1, med, q3 = np.percentile(x, [25, 50, 75])
    return {"n": n, "median": float(med), "q1": float(q1), "q3": float(q3), "mean": float(x.mean()),
            "sd": float(x.std(ddof=1)) if n > 1 else None,
            "summary": f"{med:.1f} [{q1:.1f}, {q3:.1f}]"}


def describe_binary(x):
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    n, k = len(x), int(x.sum())
    if n < MIN_CELL:
        return {"n": small(n), "hidden": n > 0, "summary": f"n<{MIN_CELL}" if n else "-"}
    if 0 < k < MIN_CELL:
        return {"n": n, "count": small(k), "hidden": True, "summary": f"<{MIN_CELL}"}
    if 0 < n - k < MIN_CELL:                     # the complement would be a small cell
        return {"n": n, "count": f">{n - MIN_CELL}", "hidden": True, "summary": f">{n - MIN_CELL} of {n}"}
    return {"n": n, "count": k, "pct": round(100 * k / n, 1), "summary": f"{k} ({100 * k / n:.1f}%)"}


def suppress_row(cells, kind):
    """Secondary suppression: the columns share margins (all = women + men, all = sum of subtypes), so one hidden
    cell could be recovered by subtraction. If any cell of a count row is hidden, every cell of the row is hidden;
    for a continuous row the per-cell n is dropped (medians and IQRs cannot be subtracted)."""
    if not any(c.get("hidden") for c in cells.values()):
        return cells
    if kind == "binary":
        return {col: {"hidden": True, "summary": "hidden (small cell in this row)"} for col in cells}
    return {col: {k: v for k, v in c.items() if k != "n"} for col, c in cells.items()}


def smd(x_w, x_m, binary):
    """Standardized mean difference, women - men; None if a sex has fewer than MIN_CELL values (or, for a binary
    variable, a count of 1-4 in either sex)."""
    a, b = np.asarray(x_w, dtype=float), np.asarray(x_m, dtype=float)
    a, b = a[~np.isnan(a)], b[~np.isnan(b)]
    if len(a) < MIN_CELL or len(b) < MIN_CELL:
        return None
    if binary:
        if any(0 < v.sum() < MIN_CELL for v in (a, b)):
            return None
        pa, pb = a.mean(), b.mean()
        pooled = np.sqrt((pa * (1 - pa) + pb * (1 - pb)) / 2)
        return float((pa - pb) / pooled) if pooled > 0 else 0.0
    pooled = np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2)
    scale = max(1.0, abs(a.mean()), abs(b.mean()))
    if pooled <= 1e-9 * scale:                 # no spread (up to float noise): SMD undefined, report 0
        return 0.0
    return float((a.mean() - b.mean()) / pooled)


def table1_variables(has_education):
    rows = [("age_bl", "continuous", "age at baseline (years)"),
            ("age_dx", "continuous", "age at diagnosis (years)"),
            ("years_dx_to_bl", "continuous", "years from diagnosis to baseline")]
    if has_education:
        rows.append(("education_years", "continuous", "education (years)"))
    rows += [("female", "binary", "women"),
             ("hy_stage2", "binary", "Hoehn & Yahr stage 2 at baseline")]
    rows += [(f"bl_{o}", "continuous", f"{o} at baseline") for o in C.OUTCOME_NAMES]
    rows += [("n_visits", "continuous", "grid visits with data"),
             ("followup_years", "continuous", "follow-up (years since baseline, last visit)")]
    return rows


def patient_table(patients, visits, subjects, education=None):
    """One row per patient with every Table 1 variable (patient level: kept in memory only)."""
    p = patients.reindex(subjects)
    df = pd.DataFrame(index=pd.Index(subjects, name=C.ID))
    df["age_bl"] = ppmi.years_between(p["bl_date"], p["birth_date"]).to_numpy(dtype=float)
    df["age_dx"] = p["age_dx"].to_numpy(dtype=float)
    df["years_dx_to_bl"] = p["years_dx_to_bl"].to_numpy(dtype=float)
    if education is not None:
        df["education_years"] = education.reindex(subjects).to_numpy(dtype=float)
    df["female"] = p["female"].to_numpy(dtype=float)
    hy = p["hy_bl"].to_numpy(dtype=float)
    df["hy_stage2"] = np.where(np.isnan(hy), np.nan, (hy == 2).astype(float))
    bl = visits[visits["grid"] == 0].drop_duplicates(C.ID).set_index(C.ID).reindex(subjects)
    for o in C.OUTCOME_NAMES:
        df[f"bl_{o}"] = bl[o].to_numpy(dtype=float)
    df["n_visits"] = p["n_visits"].to_numpy(dtype=float)
    df["followup_years"] = visits.groupby(C.ID)["years_since_bl"].max().reindex(subjects).to_numpy(dtype=float)
    return df


def table1(df, labels, female, order, variables):
    """(wide table as a DataFrame, structured dict). Columns: one per group, then SMD women - men per subtype."""
    groups = group_masks(labels, female, order)
    w = np.asarray(female) == 1
    m = np.asarray(female) == 0
    sizes = {col_name(g, s): int(mask.sum()) for g, s, mask in groups}
    if any(0 < v < MIN_CELL for v in sizes.values()):      # a small group: hide every group size (see suppress_row)
        wide = {"n patients": {c: "hidden (small cell in this row)" for c in sizes}}
    else:
        wide = {"n patients": dict(sizes)}
    struct = {}
    for var, kind, label in variables:
        x = df[var].to_numpy(dtype=float)
        desc = describe_binary if kind == "binary" else describe_continuous
        cells = suppress_row({col_name(g, s): desc(x[mask]) for g, s, mask in groups}, kind)
        smds = {}
        if var != "female":
            for g in ["all"] + list(order):
                sel = np.ones(len(x), dtype=bool) if g == "all" else (np.asarray(labels, dtype=object) == g)
                smds[g] = smd(x[sel & w], x[sel & m], kind == "binary")
        struct[var] = {"label": label, "kind": kind, "cells": cells, "smd_women_minus_men": smds}
        row = {c: v["summary"] for c, v in cells.items()}
        row.update({f"SMD W-M | {g}": (None if v is None else round(v, 2)) for g, v in smds.items()})
        wide[label] = row
    return pd.DataFrame.from_dict(wide, orient="index"), struct


# ---- time to treatment ---------------------------------------------------------------------------------------
def treatment_times(visits, subjects):
    """(time in years since baseline, event 0/1) per patient: first visit flagged as treated, else the last visit
    with a recorded flag (censored). NaN time if the patient has no recorded flag at all."""
    v = visits.dropna(subset=["pd_treatment", "years_since_bl"]).sort_values([C.ID, "grid"])
    time = pd.Series(np.nan, index=pd.Index(subjects))
    event = pd.Series(0.0, index=pd.Index(subjects))
    treated = v[v["pd_treatment"] >= 1].drop_duplicates(C.ID).set_index(C.ID)["years_since_bl"]
    last = v.groupby(C.ID)["years_since_bl"].max()
    time.loc[last.index.intersection(time.index)] = last.reindex(last.index.intersection(time.index))
    hit = treated.index.intersection(time.index)
    time.loc[hit] = treated.loc[hit]
    event.loc[hit] = 1.0
    return time.to_numpy(dtype=float), event.to_numpy(dtype=float)


def kaplan_meier(time, event):
    """Kaplan-Meier table at the distinct event times: time, at_risk, events, survival."""
    t, e = np.asarray(time, dtype=float), np.asarray(event, dtype=float)
    ok = ~np.isnan(t)
    t, e = t[ok], e[ok]
    rows, s = [], 1.0
    for u in np.unique(t[e == 1]):
        n = int((t >= u).sum())
        d = int(((t == u) & (e == 1)).sum())
        s *= 1 - d / n
        rows.append({"time": float(u), "at_risk": n, "events": d, "survival": s})
    return pd.DataFrame(rows, columns=["time", "at_risk", "events", "survival"])


def km_survival_at(km, t):
    """Kaplan-Meier survival just after time t (events at t included)."""
    s = km.loc[km["time"] <= t, "survival"]
    return float(s.iloc[-1]) if len(s) else 1.0


def km_summary(time, event, years=YEARS):
    """Median time to treatment and % treated by each year, hidden when fewer than MIN_CELL are at risk."""
    t, e = np.asarray(time, dtype=float), np.asarray(event, dtype=float)
    ok = ~np.isnan(t)
    t, e = t[ok], e[ok]
    n = len(t)
    n_treated = int(e.sum())
    out = {"n": small(n), "n_treated": small(n_treated) if not 0 < n - n_treated < MIN_CELL else f">{n - MIN_CELL}"}
    if n < MIN_CELL:
        out["hidden"] = n > 0
        return out
    km = kaplan_meier(t, e)
    below = km[km["survival"] <= 0.5]
    out["median_years"] = float(below["time"].iloc[0]) if len(below) else None
    out["median_note"] = None if len(below) else "not reached"
    for y in years:
        at_risk = int((t >= y).sum())
        out[f"at_risk_{y}y"] = small(at_risk)
        events = int(((t <= y) & (e == 1)).sum())       # a % could reveal a small number of treatment starts
        shown = at_risk >= MIN_CELL and not 0 < events < MIN_CELL
        out[f"pct_treated_{y}y"] = round(100 * (1 - km_survival_at(km, y)), 1) if shown else None
    return out


def logrank(time, event, group):
    """k-group log-rank test (hypergeometric variance, as in R's survdiff). Returns chi2, df, p."""
    t, e, g = np.asarray(time, dtype=float), np.asarray(event, dtype=float), np.asarray(group, dtype=object)
    ok = ~np.isnan(t)
    t, e, g = t[ok], e[ok], g[ok]
    levels = list(dict.fromkeys(g.tolist()))
    k = len(levels)
    if k < 2 or e.sum() == 0:
        return {"chi2": None, "df": k - 1, "p": None}
    O, E = np.zeros(k), np.zeros(k)
    V = np.zeros((k, k))
    for u in np.unique(t[e == 1]):
        at = t >= u
        n = at.sum()
        d = ((t == u) & (e == 1)).sum()
        n_g = np.array([(at & (g == lv)).sum() for lv in levels], dtype=float)
        d_g = np.array([((t == u) & (e == 1) & (g == lv)).sum() for lv in levels], dtype=float)
        O += d_g
        E += d * n_g / n
        if n > 1:
            frac = n_g / n
            V += d * (n - d) / (n - 1) * (np.diag(frac) - np.outer(frac, frac))
    diff = (O - E)[:-1]
    chi2 = float(diff @ np.linalg.pinv(V[:-1, :-1]) @ diff)
    return {"chi2": chi2, "df": k - 1, "p": float(stats.chi2.sf(chi2, k - 1)),
            "observed": dict(zip(levels, O.tolist())), "expected": dict(zip(levels, E.tolist()))}


def treatment_analysis(time, event, labels, female, order):
    labels, female = np.asarray(labels, dtype=object), np.asarray(female)
    groups = {col_name(g, s): km_summary(time[mask], event[mask]) for g, s, mask in group_masks(labels, female, order)}
    tests = []

    def add(name, mask, grouping):
        sizes = pd.Series(grouping[mask]).value_counts()
        if len(sizes) < 2 or sizes.min() < MIN_CELL or (~np.isnan(time[mask])).sum() < MIN_CELL:
            tests.append({"comparison": name, "skipped": f"a group has fewer than {MIN_CELL} patients"})
            return
        r = logrank(time[mask], event[mask], grouping[mask])
        tests.append({"comparison": name, "chi2": r["chi2"], "df": r["df"], "p": r["p"]})

    sex_name = np.where(female == 1, "women", "men").astype(object)
    has = pd.notna(labels)
    add("subtypes, all patients", has, labels)
    for s, v in SEXES:
        add(f"subtypes, {s}", has & (female == v), labels)
    add("women vs men, all patients", np.ones(len(labels), dtype=bool), sex_name)
    for g in order:
        add(f"women vs men, {g}", labels == g, sex_name)
    return groups, tests


# ---- LEDD and education ----------------------------------------------------------------------------------------
def comt_factor(value):
    m = re.match(COMT_PATTERN, str(value), flags=re.I)
    return float(m.group(1)) if m else np.nan


def prepare_ledd(df):
    """Clean LEDD log: PATNO, drug, numeric ledd, COMT factor, start and stop dates. Rows without a start date
    or without any LEDD value are dropped (counted in .attrs)."""
    out = pd.DataFrame({C.ID: df[C.ID], "drug": df[LEDD_DRUG_COL].astype("string").fillna("")})
    raw = df[LEDD_VALUE_COL]
    out["ledd"] = pd.to_numeric(raw, errors="coerce")
    out["comt"] = raw.map(comt_factor)
    out["start"] = ppmi.parse_date(df[LEDD_START_COL]).to_numpy()
    out["stop"] = ppmi.parse_date(df[LEDD_STOP_COL]).to_numpy() if LEDD_STOP_COL in df else pd.NaT
    out["levodopa"] = out["drug"].str.contains(LEVODOPA_PATTERN, case=False, regex=True).fillna(False)
    useful = out["ledd"].notna() | out["comt"].notna()
    n_no_start = int((useful & out["start"].isna()).sum())
    out = out[useful & out["start"].notna()].reset_index(drop=True)
    out.attrs.update({"n_rows_used": int(len(out)), "n_rows_no_start": n_no_start,
                      "n_comt_rows": int(out["comt"].notna().sum())})
    return out


def ledd_at(ledd, bl_dates, years=YEARS):
    """(N, len(years)) total LEDD per patient on bl_date + y years. bl_dates: Series PATNO -> baseline date.
    Patients without an active medication get 0 (the caller restricts to patients followed up to that time)."""
    out = np.zeros((len(bl_dates), len(years)))
    by_patient = {p: d for p, d in ledd.groupby(C.ID)}
    for i, (p, bl) in enumerate(bl_dates.items()):
        d = by_patient.get(p)
        if d is None or pd.isna(bl):
            continue
        for j, y in enumerate(years):
            date = bl + pd.DateOffset(years=y)
            active = d[(d["start"] <= date) & (d["stop"].isna() | (d["stop"] >= date))]
            total = active["ledd"].sum(min_count=1)
            total = 0.0 if pd.isna(total) else float(total)
            ld = active.loc[active["levodopa"], "ledd"].sum()
            total += float(np.nansum(active["comt"].to_numpy(dtype=float))) * float(ld)
            out[i, j] = total
    return out


def ledd_analysis(values, followup, labels, female, order, years=YEARS):
    """Per group and year: patients followed up, % on any medication, median [IQR] LEDD (all followed, and among
    those on medication)."""
    labels, female = np.asarray(labels, dtype=object), np.asarray(female)
    rows = []
    for j, y in enumerate(years):
        followed = followup >= y - FOLLOWUP_TOLERANCE
        for g, s, mask in group_masks(labels, female, order):
            sel = mask & followed
            v = values[sel, j]
            row = {"year": y, "group": col_name(g, s), "n_followed": small(sel.sum())}
            on = v > 0
            row["on_medication"] = describe_binary(on.astype(float))["summary"] if sel.sum() else "-"
            row["ledd_all"] = describe_continuous(v)["summary"]
            row["ledd_on_medication"] = describe_continuous(v[on])["summary"]
            rows.append(row)
    return pd.DataFrame(rows)


def read_education(folder):
    path = ppmi.find_tables(folder, SOCIO_TABLE)["socio"]
    if path is None:
        return None, None
    df = ppmi.read_table(path)
    if C.ID not in df.columns or EDUC_COL not in df.columns:
        return None, f"{path.name}: column {EDUC_COL} not found"
    e = pd.to_numeric(df[EDUC_COL], errors="coerce")
    e = e.where((e >= EDUC_RANGE[0]) & (e <= EDUC_RANGE[1]))
    s = pd.Series(e.to_numpy(), index=df[C.ID]).dropna()
    return s.groupby(level=0).last(), path.name


# ---- run ----------------------------------------------------------------------------------------------------------
def run(data_folder, labels_path, label_col="fast", log=print):
    log("1. Loading the cohort ...")
    data = ppmi.load(data_folder)
    patients, visits = data["patients"], data["visits"]
    lab, order = read_labels(labels_path, label_col)
    cohort = patients.index.to_numpy()
    labels_all = lab.reindex(cohort)
    keep = labels_all.notna().to_numpy()
    subjects = cohort[keep]
    labels = labels_all.to_numpy(dtype=object)[keep]
    female = patients.loc[subjects, "female"].to_numpy(dtype=int)
    log(f"   {len(cohort)} cohort patients, {len(subjects)} with a label ({label_col}): {order}")

    education, educ_note = read_education(data_folder)
    log(f"2. Table 1 (education: {educ_note or 'Socio-Economics table not found'}) ...")
    df = patient_table(patients, visits, subjects, education)
    wide, struct = table1(df, labels, female, order, table1_variables(education is not None))

    log("3. Time to dopaminergic treatment ...")
    time, event = treatment_times(visits, subjects)
    km_groups, tests = treatment_analysis(time, event, labels, female, order)
    for t in tests:
        if t.get("skipped"):
            msg = t["skipped"]
        elif t.get("chi2") is None:
            msg = "not estimable (no treatment start in these patients)"
        else:
            msg = f"chi2 {t['chi2']:.2f}, df {t['df']}, p {t['p']:.4f}"
        log(f"   log-rank {t['comparison']}: {msg}")

    log("4. LEDD ...")
    ledd_df, ledd_info = None, {"found": False}
    path = ppmi.find_tables(data_folder, LEDD_TABLE)["ledd"]
    if path is None:
        log("   LEDD log not found: skipped")
    else:
        raw = ppmi.read_table(path)
        need = [C.ID, LEDD_DRUG_COL, LEDD_VALUE_COL, LEDD_START_COL]
        missing = [c for c in need if c not in raw.columns]
        if missing:
            log(f"   {path.name} lacks columns {missing}: LEDD skipped (run --list-columns and fix the names)")
            ledd_info = {"found": True, "file": path.name, "skipped": f"missing columns {missing}"}
        else:
            led = prepare_ledd(raw)
            led = led[led[C.ID].isin(subjects)]
            values = ledd_at(led, patients.loc[subjects, "bl_date"])
            ledd_df = ledd_analysis(values, df["followup_years"].to_numpy(dtype=float), labels, female, order)
            ledd_info = {"found": True, "file": path.name, **led.attrs,
                         "note": "LEDD on bl_date + y years; patients followed up to at least y - 3 months; "
                                 "COMT rows ('LD x f') add f x the concurrent levodopa LEDD"}

    summary = {
        "labels": {"file": os.path.basename(str(labels_path)), "column": label_col, "groups": order,
                   "n_cohort": int(len(cohort)), "n_labelled": int(len(subjects)),
                   "n_without_label": int((~keep).sum())},
        "n_women": int((female == 1).sum()), "n_men": int((female == 0).sum()),
        "education": educ_note,
        "table1": struct,
        "treatment": {"definition": "first grid visit with PDTRTMNT = 1 (upper bound of the start), censored at "
                                    "the last visit with a recorded flag; Kaplan-Meier, log-rank",
                      "n_no_flag": int(np.isnan(time).sum()), "groups": km_groups, "logrank": tests},
        "ledd": {**ledd_info, "table": None if ledd_df is None else ledd_df.to_dict(orient="records")},
    }
    treat_df = pd.DataFrame([{"group": g, **v} for g, v in km_groups.items()])
    return summary, wide, treat_df, ledd_df


def list_columns(data_folder, log=print):
    """Print the column NAMES (no values) of the optional LEDD and Socio-Economics tables."""
    for key, pattern in {**LEDD_TABLE, **SOCIO_TABLE}.items():
        path = ppmi.find_tables(data_folder, {key: pattern})[key]
        if path is None:
            log(f"{key}: NOT FOUND (pattern {pattern})")
            continue
        cols = list(pd.read_csv(path, nrows=0).columns) if path.suffix.lower() == ".csv" else \
            list(ppmi.read_table(path).columns)
        log(f"{key}: {path.name}\n  columns: " + ", ".join(map(str, cols)))


def _blank(df):
    """Missing cells as empty strings, for printing."""
    return df.astype(object).where(df.notna(), "")


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--labels", default=None, help="labels CSV (default: rq1/subtypes.csv, or rq4/rule_subtypes.csv "
                                                   "for --label-col rule_subtype)")
    ap.add_argument("--label-col", default="fast")
    ap.add_argument("--list-columns", action="store_true", help="print the optional tables' column names and stop")
    ap.add_argument("--data-dir", default=None, help="default: $PPMI_DATA_DIR, else ~/PPMI/data")
    ap.add_argument("--out", default=None, help="default: $PPMI_RESULTS_DIR/describe_<label-col>")
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    folder = data_dir(args.data_dir)
    if args.list_columns:
        list_columns(folder)
        return None
    default = os.path.join(results_base(), *(("rq4", "rule_subtypes.csv") if args.label_col == "rule_subtype"
                                             else ("rq1", "subtypes.csv")))
    labels = outside_repo(args.labels or default, "labels file")
    if not labels.is_file():
        raise SystemExit(f"Labels file {labels} not found (pass --labels).")
    out = results_dir(args.out, f"describe_{args.label_col}")
    out.mkdir(parents=True, exist_ok=True)
    log = make_logger(out, vars(args))

    summary, wide, treat, ledd = run(folder, labels, args.label_col, log=log)
    write_json(out / "summary.json", summary)
    wide.to_csv(out / "table1.csv", index_label="variable")
    treat.to_csv(out / "treatment.csv", index=False)
    if ledd is not None:
        ledd.to_csv(out / "ledd.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 40, "display.max_colwidth", 30):
        log("\nTable 1 (median [IQR] or n (%); small cells hidden):\n" + _blank(wide).to_string())
        log("\nTime to dopaminergic treatment:\n" + _blank(treat).to_string(index=False))
        if ledd is not None:
            log("\nLEDD:\n" + ledd.to_string(index=False))
    log(f"\nwrote {out}/summary.json, table1.csv, treatment.csv" + (", ledd.csv" if ledd is not None else "")
        + " (aggregate only)")
    return summary


if __name__ == "__main__":
    main()

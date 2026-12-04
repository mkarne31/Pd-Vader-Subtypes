"""Shared raw-PPMI readers for the spot-check scripts (spot_check_rq1.py, _rq3.py, _rq4.py).

Written from the cohort rules and the PPMI file layout, NOT from src/, so the spot checks test the pipeline
instead of repeating it. Uses pandas / numpy only. Run the spot checks in a plain Terminal (PPMI DUA).

The rules below are the pipeline's Hahnel-cohort rules:
  * Part III: per visit, prefer the OFF or untreated exam (PDSTATE "OFF" or PDTRTMNT 0), then an exam of
    unknown state, then ON (PDSTATE "ON", or a blank PDSTATE on an ON page). The ON pages changed on 2 Dec 2026:
    runs made before then used NUPDRS3A only, later runs NUPDRS3A and NUPDR3ON (ON_RULES; the spot checks try
    both and report which one the run matches). A visit with only ON exams
    keeps its date but has no Part III scores. Ties: the exam with a total, then the earlier date, then file
    order. The visit counts as treated if ANY of its exams says PDTRTMNT 1.
  * Other tables: per visit, the row with the most filled-in items, then the earlier date, then file order.
  * Items outside their valid range become missing (101 = unable to rate). SCOPA-AUT code 9 = 3 on the
    urinary items 8-13 (catheter) and missing elsewhere; items 22-25 (sex-specific) are optional.
  * Baseline values missing at BL are taken from the screening visit (SC).
"""
import re
from pathlib import Path

import numpy as np
import pandas as pd

ON_RULES = {"ON page NUPDRS3A only (code before 2 Dec 2026)": ("NUPDRS3A",),
            "ON pages NUPDRS3A + NUPDR3ON (config audit of 2 Dec 2026)": ("NUPDRS3A", "NUPDR3ON")}
ON_PAGES = ("NUPDRS3A",)
VISIT_MONTH = {"BL": 0, "V01": 3, "V02": 6, "V03": 9, "V04": 12, "V05": 18, "V06": 24, "V07": 30, "V08": 36,
               "V09": 42, "V10": 48, "V11": 54, "V12": 60, "V13": 72, "V14": 84, "V15": 96, "V16": 108,
               "V17": 120}
HAHNEL = {"bl_from": "2010-01-01", "bl_to": "2013-12-31", "max_visit": "2020-12-31", "max_dx_years": 2.0,
          "max_hy": 2, "min_age": 30, "min_visits": 2}
FILES = {
    "status": r"^participant_status", "demographics": r"^demographics", "diagnosis": r"^pd_diagnosis_history",
    "updrs1_rater": r"^mds_updrs_part_i_\d", "updrs1_pq": r"^mds_updrs_part_i_patient_questionnaire",
    "updrs2": r"^mds_updrs_part_ii_patient_questionnaire", "updrs3": r"^mds_updrs_part_iii_\d",
    "updrs4": r"^mds_updrs_part_iv", "moca": r"^montreal_cognitive_assessment", "scopa": r"^scopa_aut",
}
OUTCOMES = ["updrs1", "updrs2", "updrs3", "updrs4", "pigd", "moca", "scopa"]
SCOPA_REQUIRED = [f"SCAU{i}" for i in range(1, 22)]
SCOPA_OPTIONAL = [f"SCAU{i}" for i in range(22, 26)]
P3_ITEMS = ["NP3TOT", "NHY", "NP3GAIT", "NP3FRZGT", "NP3PSTBL"]


def ok(flag):
    return "OK  " if flag else "FAIL"


class Tally:
    """Prints a check line and counts the failures."""
    def __init__(self):
        self.fails = []

    def __call__(self, flag, text):
        flag = bool(flag)
        print(f"  {ok(flag)} {text}")
        if not flag:
            self.fails.append(text)
        return flag

    def report(self):
        print("\n" + ("All checks passed." if not self.fails else
                      f"{len(self.fails)} check(s) FAILED:\n" + "\n".join(f"  - {t}" for t in self.fails)))


# ---- files ------------------------------------------------------------------------------------------
def _norm(name):
    return re.sub(r"_+", "_", re.sub(r"[^a-z0-9]+", "_", name.lower()))


def find(data_dir, pattern):
    """Newest .csv / .xlsx under data_dir whose normalised name matches `pattern` (as the pipeline picks it)."""
    hits = [p for p in Path(data_dir).rglob("*") if p.suffix.lower() in (".csv", ".xlsx")
            and re.match(pattern, _norm(p.name))]
    return max(hits, key=lambda p: p.stat().st_mtime) if hits else None


_READ = {}


def read(path):
    """Read a CSV / xlsx once per run (callers must not modify the returned frame in place)."""
    if path not in _READ:
        _READ[path] = pd.read_excel(path) if path.suffix.lower() == ".xlsx" else pd.read_csv(path, low_memory=False)
    return _READ[path]


def missing_columns(path, needed):
    """Required columns a file lacks (names only, no data)."""
    cols = set(read(path).columns)
    return [c for c in needed if c not in cols]


def check_files(files):
    """None if the visit and participant files have the columns the rebuild needs, else a message."""
    need = {"status": ["PATNO", "COHORT_DEFINITION"], "demographics": ["PATNO", "SEX", "BIRTHDT"],
            "diagnosis": ["PATNO", "PDDXDT"], "updrs3": ["PATNO", "EVENT_ID", "NP3TOT"]}
    probs = [f"{k}: not found" if files.get(k) is None else f"{k}: missing {missing_columns(files[k], cols)}"
             for k, cols in need.items() if files.get(k) is None or missing_columns(files[k], cols)]
    probs += [f"{k}: missing ['PATNO', 'EVENT_ID']" for k in ("updrs1_rater", "updrs1_pq", "updrs2", "updrs4", "moca",
                                                              "scopa")
              if files.get(k) is not None and missing_columns(files[k], ["PATNO", "EVENT_ID"])]
    return "; ".join(probs) or None


def both_rules(data_dir, files, score, label="mismatches"):
    """Rebuild the visits and the cohort under each ON-page rule, score each with score(vis, cohort) (lower is
    better: e.g. the number of disagreements with the run) and return (name, vis, cohort) of the best one."""
    built = {}
    for name, pages in ON_RULES.items():
        vis = visits(data_dir, on_pages=pages, files=files)
        built[name] = (vis, cohort(data_dir, vis, files=files))
    scores = {name: score(*built[name]) for name in built}
    best = min(scores, key=scores.get)
    for name, sc in scores.items():
        print(f"      {sc:6d} {label} with: {name}{'   <-- used below' if name == best else ''}")
    return (best, *built[best])


def show_files(files, results_file):
    """Print the files used; warn if one is newer than the results (then the run may have used another file)."""
    made = Path(results_file).stat().st_mtime
    for k, p in files.items():
        if p is None:
            print(f"  {k}: NOT FOUND")
            continue
        newer = p.stat().st_mtime > made
        print(f"  {k}: {p.name}" + ("   <-- NEWER than the results: the run may have used an older file"
                                    if newer else ""))


# ---- dates (PPMI: MM/YYYY; birth dates sometimes a bare year = 1 July) ---------------------------------
def to_month(values):
    s = pd.Series(values).astype("string").str.strip()
    out = pd.to_datetime(s, format="%m/%Y", errors="coerce")
    year = s.str.fullmatch(r"\d{4}(\.0)?").fillna(False).astype(bool)
    out[year] = pd.to_datetime(s[year].str[:4] + "-07-01")
    other = out.isna() & s.notna() & ~year
    if other.any():
        out[other] = pd.to_datetime(s[other], errors="coerce", format="mixed")
    return out


def years(later, earlier):
    """Whole months between two dates / 12 (PPMI dates carry no day)."""
    later, earlier = pd.to_datetime(later), pd.to_datetime(earlier)
    return ((later.dt.year - earlier.dt.year) * 12 + later.dt.month - earlier.dt.month) / 12


# ---- one row per visit -------------------------------------------------------------------------------
def part3_per_visit(df, on_pages=ON_PAGES):
    """One Part III exam per (PATNO, EVENT_ID), as described in the module docstring."""
    d = df.copy()
    d["_row"] = np.arange(len(d))
    state = d["PDSTATE"].astype("string").str.strip().str.upper() if "PDSTATE" in d else pd.Series(pd.NA, index=d.index, dtype="string")
    treat = pd.to_numeric(d["PDTRTMNT"], errors="coerce") if "PDTRTMNT" in d else pd.Series(np.nan, index=d.index)
    page = d["PAG_NAME"].astype("string").str.strip().str.upper() if "PAG_NAME" in d else pd.Series(pd.NA, index=d.index, dtype="string")
    is_off = state.eq("OFF").fillna(False) | treat.eq(0)
    blank = state.isna() | state.eq("")
    is_on = state.eq("ON").fillna(False) | (blank & page.isin([p.upper() for p in on_pages])).fillna(False)
    d["_rank"] = 1
    d.loc[is_on, "_rank"] = 2
    d.loc[is_off, "_rank"] = 0                      # OFF / untreated wins over an ON flag on the same row
    d["_nototal"] = pd.to_numeric(d.get("NP3TOT"), errors="coerce").isna()
    d["_date"] = to_month(d["INFODT"]) if "INFODT" in d else pd.NaT
    d["_treat"] = treat.groupby([d["PATNO"], d["EVENT_ID"]]).transform("max")
    d["_n_exams"] = d.groupby(["PATNO", "EVENT_ID"])["PATNO"].transform("size")
    d = d.sort_values(["PATNO", "EVENT_ID", "_rank", "_nototal", "_date", "_row"], na_position="last")
    d = d.drop_duplicates(["PATNO", "EVENT_ID"]).copy()
    for c in P3_ITEMS:
        if c in d:
            d[c] = pd.to_numeric(d[c], errors="coerce")
            d.loc[d["_rank"] == 2, c] = np.nan      # ON-only visit: no Part III scores
    d["PDTRTMNT"] = d["_treat"]
    return d


def most_complete_per_visit(df, items):
    d = df.copy()
    d["_row"] = np.arange(len(d))
    d["_missing"] = d.reindex(columns=items).isna().sum(axis=1)
    d["_date"] = to_month(d["INFODT"]) if "INFODT" in d else pd.NaT
    d = d.sort_values(["PATNO", "EVENT_ID", "_missing", "_date", "_row"], na_position="last")
    return d.drop_duplicates(["PATNO", "EVENT_ID"])


def _num(d, cols, lo, hi):
    """Numeric copies of `cols` with values outside [lo, hi] set to missing (absent column = all missing)."""
    out = pd.DataFrame(index=d.index)
    for c in cols:
        x = pd.to_numeric(d[c], errors="coerce") if c in d else pd.Series(np.nan, index=d.index)
        out[c] = x.where((x >= lo) & (x <= hi))
    return out


def visits(data_dir, on_pages=ON_PAGES, files=None):
    """One row per (PATNO, EVENT_ID) over every event in the 7 visit tables: the 7 outcomes, H&Y, the
    treatment flag, the visit date, and Part III bookkeeping. SC values fill missing BL values."""
    files = files or {k: find(data_dir, FILES[k]) for k in FILES}
    items = {"updrs1_rater": ["NP1RTOT"], "updrs1_pq": ["NP1PTOT"], "updrs2": ["NP2PTOT", "NP2WALK", "NP2FREZ"],
             "updrs4": ["NP4TOT"], "moca": ["MCATOT"], "scopa": SCOPA_REQUIRED + SCOPA_OPTIONAL}
    tables = {}
    for key in ("updrs1_rater", "updrs1_pq", "updrs2", "updrs3", "updrs4", "moca", "scopa"):
        if files.get(key) is None:
            continue
        raw = read(files[key])
        if key == "updrs3":
            keep = [c for c in ["PATNO", "EVENT_ID", "INFODT", "PDSTATE", "PDTRTMNT", "PAG_NAME"] + P3_ITEMS if c in raw]
            t = part3_per_visit(raw[keep], on_pages)
            t = t.rename(columns={"_rank": "p3_rank", "_n_exams": "p3_exams"})
        else:
            its = [c for c in items[key] if c in raw]
            keep = ["PATNO", "EVENT_ID"] + (["INFODT"] if "INFODT" in raw else []) + its
            t = most_complete_per_visit(raw[keep], its)
        t = t[[c for c in t.columns if not c.startswith("_")]].set_index(["PATNO", "EVENT_ID"])
        tables[key] = t.add_prefix(key + ".")
    v = pd.concat(tables.values(), axis=1, join="outer")
    g = lambda col: v[col] if col in v else pd.Series(np.nan, index=v.index)      # noqa: E731

    out = pd.DataFrame(index=v.index)
    r1 = _num(v, ["updrs1_rater.NP1RTOT"], 0, 24).iloc[:, 0]
    pq = _num(v, ["updrs1_pq.NP1PTOT"], 0, 28).iloc[:, 0]
    out["updrs1"] = r1 + pq
    out["updrs2"] = _num(v, ["updrs2.NP2PTOT"], 0, 52).iloc[:, 0]
    out["updrs3"] = _num(v, ["updrs3.NP3TOT"], 0, 132).iloc[:, 0]
    out["updrs4"] = _num(v, ["updrs4.NP4TOT"], 0, 24).iloc[:, 0]
    pig = _num(v, ["updrs2.NP2WALK", "updrs2.NP2FREZ", "updrs3.NP3GAIT", "updrs3.NP3FRZGT", "updrs3.NP3PSTBL"], 0, 4)
    out["pigd"] = pig.mean(axis=1).where(pig.notna().all(axis=1))
    out["moca"] = _num(v, ["moca.MCATOT"], 0, 30).iloc[:, 0]
    sc = pd.DataFrame(index=v.index)
    for i in range(1, 26):
        x = pd.to_numeric(g(f"scopa.SCAU{i}"), errors="coerce")
        x = x.mask(x == 9, 3 if 8 <= i <= 13 else np.nan)
        sc[f"SCAU{i}"] = x.where((x >= 0) & (x <= 3))
    out["scopa"] = sc.sum(axis=1).where(sc[SCOPA_REQUIRED].notna().all(axis=1))
    hy = pd.to_numeric(g("updrs3.NHY"), errors="coerce")
    out["hy"] = hy.where(~(hy > 5))
    out["treated"] = g("updrs3.PDTRTMNT")
    out["p3_rank"] = g("updrs3.p3_rank")
    out["p3_exams"] = g("updrs3.p3_exams")
    date = pd.Series(pd.NaT, index=v.index, dtype="datetime64[ns]")
    for key in ("updrs3", "updrs1_rater", "updrs1_pq", "updrs2", "updrs4", "moca", "scopa"):   # Part III date first
        if f"{key}.INFODT" in v:
            date = date.fillna(to_month(v[f"{key}.INFODT"]))
    out["date"] = date
    out = out.reset_index()

    # SC fills missing BL values (outcomes and H&Y)
    scr = out[out.EVENT_ID == "SC"].set_index("PATNO")
    bl = out.EVENT_ID == "BL"
    for c in OUTCOMES + ["hy"]:
        out.loc[bl, c] = out.loc[bl, c].fillna(out.loc[bl, "PATNO"].map(scr[c]))
    return out


def cohort(data_dir, vis, rules=HAHNEL, files=None):
    """Apply the Hahnel inclusion rules. Returns a dict: "patients" (included, indexed by PATNO), "all" (every
    participant, before the rules), "steps" [(rule, n left)], "grid" (grid visits of the included patients)."""
    files = files or {k: find(data_dir, FILES[k]) for k in ("status", "demographics", "diagnosis")}
    st = read(files["status"]).drop_duplicates("PATNO", keep="last")
    demo = read(files["demographics"]).drop_duplicates("PATNO", keep="last").set_index("PATNO")
    dx = read(files["diagnosis"]).drop_duplicates("PATNO", keep="last").set_index("PATNO")
    p = pd.DataFrame({"PATNO": st["PATNO"].to_numpy()}).set_index("PATNO", drop=False)
    p.index.name = None
    p["pd"] = st["COHORT_DEFINITION"].astype("string").str.strip().str.lower().eq("parkinson's disease").to_numpy()
    sex = pd.to_numeric(p.PATNO.map(demo["SEX"]), errors="coerce")
    p["female"] = np.where(sex.isna(), np.nan, (sex == 0).astype(float))
    p["birth"] = to_month(p.PATNO.map(demo["BIRTHDT"])).to_numpy()
    p["dx"] = to_month(p.PATNO.map(dx["PDDXDT"])).to_numpy()
    bl = vis[vis.EVENT_ID == "BL"].set_index("PATNO")
    p["bl_date"] = p.PATNO.map(bl["date"])
    p["hy_bl"] = p.PATNO.map(bl["hy"])
    p["treated_bl"] = p.PATNO.map(bl["treated"])
    p["dx_years"] = years(p.bl_date, p.dx)
    p["age"] = years(p.bl_date, p.birth)

    everyone = p.copy()
    steps = [("participants in the download", len(p))]

    def rule(label, keep):
        nonlocal p
        p = p[keep.fillna(False).astype(bool)]
        steps.append((label, len(p)))

    rule("PD cohort", p["pd"])
    rule("has a baseline visit", p.PATNO.isin(bl.index))
    rule("baseline date in range", p.bl_date.between(pd.Timestamp(rules["bl_from"]), pd.Timestamp(rules["bl_to"])))
    rule("diagnosis <= 2 years before baseline", p.dx_years.between(-1 / 12, rules["max_dx_years"]))
    rule("H&Y <= 2 at baseline", p.hy_bl <= rules["max_hy"])
    rule("untreated at baseline", p.treated_bl.fillna(0) == 0)
    rule("age > 30 at baseline", p.age > rules["min_age"])
    rule("sex recorded", p.female.notna())
    gv = grid(vis, p, rules)
    rule(">= 2 visits with data", p.PATNO.map(gv.groupby("PATNO").size()).fillna(0) >= rules["min_visits"])
    return {"patients": p, "all": everyone, "steps": steps, "grid": gv[gv.PATNO.isin(p.index)].copy()}


def grid(vis, patients, rules=HAHNEL):
    """Scheduled visits (BL..V17) of `patients` with a date up to max_visit and at least one outcome."""
    g = vis[vis.EVENT_ID.isin(VISIT_MONTH) & vis.PATNO.isin(patients.index)].copy()
    g = g[g.date.notna() & (g.date <= pd.Timestamp(rules["max_visit"]))]
    g = g[g[OUTCOMES].notna().any(axis=1)]
    g["month"] = g.EVENT_ID.map(VISIT_MONTH)
    g["years_since_dx"] = years(g.date, g.PATNO.map(patients["dx"]))
    return g.sort_values(["PATNO", "month"]).reset_index(drop=True)


def num(x):
    return "-" if pd.isna(x) else f"{x:g}"


def fmt_date(d):
    return "" if pd.isna(d) else f"{d.month:02d}/{d.year}"

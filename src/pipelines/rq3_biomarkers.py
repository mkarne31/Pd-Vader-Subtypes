"""RQ3: do subtypes differ in biomarkers that were never model inputs, and does that differ by sex?

    python -m src.pipelines.rq3_biomarkers [--labels {auto,vader,rule}] [--subtypes PATH]
                                           [--list-tests] [--data-dir DIR] [--out DIR]

Run it in a plain terminal (no AI tools: it reads PPMI data). Needs the RQ1 cohort tables plus
"Current Biospecimen Analysis Results" and "SAA Biospecimen Analysis Results" in $PPMI_DATA_DIR.

Subtype labels:
  vader  $PPMI_RESULTS_DIR/rq1/subtypes.csv: fast (1) vs slow (0)
  rule   $PPMI_RESULTS_DIR/rq4/rule_subtypes.csv: diffuse malignant (1) vs the rest (0)
  auto   (default) vader if that file exists, else rule

For each baseline biomarker (CSF Abeta42, p-tau, total tau, NfL; serum NfL; SAA status), one model
with a subtype x sex interaction, adjusted for age and disease duration at baseline:

    value ~ severe + female + severe:female + age + duration      (linear; log scale for skewed markers)
    SAA positive ~ the same                                        (logistic)

Reported: the severe-vs-other difference in men, in women, and the interaction (does the
difference differ between women and men), each with a 95% interval; plus a model without the
interaction for the overall subtype difference. p-values are FDR-corrected (Benjamini-Hochberg)
across biomarkers, separately for the overall effect and the interaction.

--list-tests prints the sample types and assay names in the biospecimen file and the SAA columns,
with patient counts only, so the names in ppmi_config.py (BIOMARKERS, SAA_*) can be checked.

Outputs in $PPMI_RESULTS_DIR/rq3_<labels>: summary.json and results.csv (aggregate; cells below 5
patients are not shown), biomarker_values.csv (patient level: never commit or share).
"""
import argparse
import json
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd

from src.data import ppmi
from src.data import ppmi_config as C
from src.eval import regression as reg
from src.paths import data_dir, outside_repo, results_dir

MIN_CELL = 5


def parse_value(v):
    """'12.3' -> (12.3, False); '<200' or '>1700' -> (200, True); anything else -> (NaN, False)."""
    s = str(v).strip().replace(",", "")
    m = re.fullmatch(r"([<>]=?)?\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)", s)
    if not m:
        return np.nan, False
    return float(m.group(2)), bool(m.group(1))


def baseline_biomarkers(bio, subjects):
    """Baseline (BL, else screening) value per patient for each configured biomarker. Several
    rows for the same patient (repeat runs) are averaged. Returns (values DataFrame, info dict)."""
    need = [C.ID, C.BIO_EVENT_COL, C.BIO_TYPE_COL, C.BIO_TEST_COL, C.BIO_VALUE_COL]
    missing = [c for c in need if c not in bio.columns]
    if missing:
        raise SystemExit(f"Biospecimen file is missing columns {missing}; run with --list-tests and fix "
                         "BIO_* in src/data/ppmi_config.py")
    b = bio[need].copy()
    parsed = b[C.BIO_VALUE_COL].map(parse_value)
    b["value"] = [x for x, _ in parsed]
    b["censored"] = [c for _, c in parsed]
    typ = b[C.BIO_TYPE_COL].astype("string").fillna("")
    test = b[C.BIO_TEST_COL].astype("string").fillna("")
    out = pd.DataFrame(index=pd.Index(subjects, name=C.ID))
    info = {}
    for name, spec in C.BIOMARKERS.items():
        sel = typ.str.contains(spec["type"], case=False, regex=True) & \
              test.str.contains(spec["test"], case=False, regex=True)
        d = b[sel & b["value"].notna() & b[C.ID].isin(subjects)]
        bl = d[d[C.BIO_EVENT_COL] == "BL"].groupby(C.ID)["value"].mean()
        sc = d[d[C.BIO_EVENT_COL] == C.SCREENING_EVENT].groupby(C.ID)["value"].mean()
        out[name] = bl.reindex(subjects).fillna(sc.reindex(subjects)).to_numpy()
        used = d[d[C.BIO_EVENT_COL].isin(["BL", C.SCREENING_EVENT])]
        info[name] = {"assay_names": sorted(test[sel].dropna().unique().tolist())[:10],
                      "n_patients": int(out[name].notna().sum()),
                      "n_censored_rows": int(used["censored"].sum())}
    return out, info


def baseline_saa(saa, subjects):
    need = [C.ID, C.SAA_EVENT_COL, C.SAA_STATUS_COL]
    missing = [c for c in need if c not in saa.columns]
    if missing:
        raise SystemExit(f"SAA file is missing columns {missing}; run with --list-tests and fix SAA_* in "
                         "src/data/ppmi_config.py")
    s = saa[need].copy()
    status = s[C.SAA_STATUS_COL].astype("string").str.strip().str.lower()
    s["pos"] = np.where(status.isin(C.SAA_POSITIVE), 1.0, np.where(status.isin(C.SAA_NEGATIVE), 0.0, np.nan))
    s = s.dropna(subset=["pos"])
    bl = s[s[C.SAA_EVENT_COL] == "BL"].groupby(C.ID)["pos"].max()
    sc = s[s[C.SAA_EVENT_COL] == C.SCREENING_EVENT].groupby(C.ID)["pos"].max()
    return bl.reindex(subjects).fillna(sc.reindex(subjects)).to_numpy()


def covariates(patients, visits, subjects):
    bl = visits[visits["grid"] == 0].drop_duplicates(C.ID).set_index(C.ID)["visit_date"].reindex(subjects)
    p = patients.reindex(subjects)
    age = ppmi.years_between(bl.reset_index(drop=True), p["birth_date"].reset_index(drop=True)).to_numpy(float)
    dur = ppmi.years_between(bl.reset_index(drop=True), p["dx_date"].reset_index(drop=True)).to_numpy(float)
    return age, dur


def load_labels(source, path):
    df = pd.read_csv(path)
    if source == "vader":
        return df.set_index(C.ID)["fast"].astype(float), "VaDER fast vs slow"
    lab = df.set_index(C.ID)["rule_subtype"]
    sev = (lab == "diffuse_malignant").astype(float).where(lab != "unclassified")
    return sev, "rule-based diffuse malignant vs the rest"


def cell_summary(y, severe, female, binary):
    """Descriptive stats per subtype x sex; cells under MIN_CELL patients are hidden."""
    out = {}
    for s_name, s in (("other", 0), ("severe", 1)):
        for f_name, f in (("men", 0), ("women", 1)):
            v = y[(severe == s) & (female == f)]
            n = len(v)
            if n < MIN_CELL:
                out[f"{s_name}_{f_name}"] = {"n": f"<{MIN_CELL}" if n else 0}
            elif binary:
                out[f"{s_name}_{f_name}"] = {"n": n, "positive_%": round(100 * v.mean(), 1)}
            else:
                q1, med, q3 = np.percentile(v, [25, 50, 75])
                out[f"{s_name}_{f_name}"] = {"n": n, "median": round(float(med), 3),
                                             "iqr": [round(float(q1), 3), round(float(q3), 3)]}
    return out


def analyse(y, severe, female, age, dur, binary, log_scale):
    ok = ~np.isnan(y) & ~np.isnan(severe) & ~np.isnan(female) & ~np.isnan(age) & ~np.isnan(dur)
    y, s, f, a, d = y[ok], severe[ok], female[ok], age[ok], dur[ok]
    res = {"n": int(ok.sum()), "cells": cell_summary(y, s, f, binary)}
    if ok.sum() == 0:
        res["skipped"] = "no patients with this biomarker (check --list-tests and BIOMARKERS)"
        return res
    small = min(((s == i) & (f == j)).sum() for i in (0, 1) for j in (0, 1))
    if small < MIN_CELL:
        res["skipped"] = f"a subtype x sex cell has fewer than {MIN_CELL} patients"
        return res
    if binary and min(((s == i) & (f == j) & (y == k)).sum() for i in (0, 1) for j in (0, 1) for k in (0, 1)) == 0:
        res["skipped"] = "a subtype x sex cell is all positive or all negative (logistic model not estimable)"
        return res
    yy = np.log(y) if (log_scale and not binary) else y
    if log_scale and not binary and np.any(y <= 0):
        res["skipped"] = "non-positive values on a log-scale marker"
        return res
    ones = np.ones_like(s)
    covs = [c for c in (a, d) if np.nanstd(c) > 1e-8]      # a constant covariate would duplicate the intercept
    X_int = np.column_stack([ones, s, f, s * f] + covs)
    X_main = np.column_stack([ones, s, f] + covs)
    k = len(covs)
    fit = (reg.logit if binary else reg.ols)
    m_int, m_main = fit(yy, X_int), fit(yy, X_main)
    if binary and not (m_int["converged"] and m_main["converged"]):
        res["skipped"] = "logistic model did not converge (separation)"
        return res
    scale = ("odds ratio" if binary else ("ratio (log scale)" if log_scale else "difference"))
    res.update({
        "effect_scale": scale + ", severe vs other",
        "covariates_used": k,
        "overall": reg.contrast(m_main, [0, 1, 0] + [0] * k),
        "in_men": reg.contrast(m_int, [0, 1, 0, 0] + [0] * k),
        "in_women": reg.contrast(m_int, [0, 1, 0, 1] + [0] * k),
        "interaction": reg.contrast(m_int, [0, 0, 0, 1] + [0] * k),
    })
    if binary or log_scale:                      # report exp() for ratios / odds ratios
        for k in ("overall", "in_men", "in_women", "interaction"):
            r = res[k]
            r.update({"exp_estimate": float(np.exp(r["estimate"])), "exp_lower": float(np.exp(r["lower"])),
                      "exp_upper": float(np.exp(r["upper"]))})
    return res


def run(data_folder, labels_source, labels_path, log=print):
    log("1. Loading the cohort ...")
    data = ppmi.load(data_folder)
    patients, visits = data["patients"], data["visits"]
    subjects = patients.index.to_numpy()
    female = patients["female"].to_numpy(float)
    age, dur = covariates(patients, visits, subjects)

    log(f"2. Subtype labels ({labels_source}) ...")
    lab, lab_desc = load_labels(labels_source, labels_path)
    severe = lab.reindex(subjects).to_numpy(float)

    log("3. Biomarkers ...")
    found = ppmi.find_tables(data_folder, C.BIO_TABLES)
    values = pd.DataFrame(index=pd.Index(subjects, name=C.ID))
    info, specs = {}, {}
    if found["biospecimen"] is not None:
        vals, info = baseline_biomarkers(ppmi.read_table(found["biospecimen"]), subjects)
        values = values.join(vals)
        specs.update({k: (False, v["log"]) for k, v in C.BIOMARKERS.items()})
    else:
        log("   Current Biospecimen Analysis Results not found: skipping CSF / serum markers")
    if found["saa"] is not None:
        values["saa_positive"] = baseline_saa(ppmi.read_table(found["saa"]), subjects)
        specs["saa_positive"] = (True, False)
        info["saa_positive"] = {"n_patients": int(values["saa_positive"].notna().sum())}
    else:
        log("   SAA Biospecimen Analysis Results not found: skipping SAA")
    if not specs:
        raise SystemExit("No biomarker files found in the data folder (see the module docstring).")

    log("4. Models ...")
    results = {}
    for name, (binary, log_scale) in specs.items():
        results[name] = analyse(values[name].to_numpy(float), severe, female, age, dur, binary, log_scale)
        results[name]["source"] = info.get(name, {})
    for key in ("overall", "interaction"):
        names = [n for n in results if key in results[n]]
        q = reg.bh_fdr([results[n][key]["p"] for n in names])
        for n, qq in zip(names, q):
            results[n][key]["p_fdr"] = float(qq)

    summary = {"labels": {"source": labels_source, "file": Path(labels_path).name, "meaning": lab_desc,
                          "n_with_label": int((~np.isnan(severe)).sum())},
               "n_patients": int(len(subjects)), "n_women": int((female == 1).sum()),
               "covariates": ["age at baseline", "years since diagnosis at baseline"],
               "biomarkers": results}
    rows = values.assign(severe=severe, female=female, age=age, duration=dur).reset_index()
    return summary, rows


def results_table(summary):
    rows = []
    for name, r in summary["biomarkers"].items():
        row = {"biomarker": name, "n": r["n"], "note": r.get("skipped", "")}
        for k in ("overall", "in_men", "in_women", "interaction"):
            if k in r:
                e = r[k]
                use = "exp_" if "exp_estimate" in e else ""
                row[k] = f"{e[use + 'estimate']:.3f} [{e[use + 'lower']:.3f}, {e[use + 'upper']:.3f}]"
                row[f"p_{k}"] = round(e["p"], 4)
                if "p_fdr" in e:
                    row[f"q_{k}"] = round(e["p_fdr"], 4)
        rows.append(row)
    return pd.DataFrame(rows)


# --list-tests: assay names worth checking for RQ3 (matched against TESTNAME, case-insensitive). Lipids,
# SNPs, urine BMP and the like are left out of the listing.
CANDIDATE_TESTS = r"beta|tau|nfl|neurofilament|gfap|qc"
BIO_EXTRA_KEYS = ("PROJECTID", "UNITS")                 # shown when the file has them
SAA_KEYS = ("TYPE", "SAAMethod", "SAA_Type", "PROJECTID")


def _count(k):
    return f"<{MIN_CELL}" if 0 < k < MIN_CELL else int(k)


def _at_baseline(df, event_col, subjects):
    return df[df[C.ID].isin(subjects) & df[event_col].isin(["BL", C.SCREENING_EVENT])]


def _matched_by(sample_type, test):
    """Which BIOMARKERS entries pick up this (sample type, assay name) with the current config."""
    names = [n for n, s in C.BIOMARKERS.items()
             if re.search(s["type"], str(sample_type), re.I) and re.search(s["test"], str(test), re.I)]
    return ", ".join(names) or "-"


def list_tests(data_folder, log=print):
    """Check the RQ3 config against the download. Counts are patients of the cohort with a baseline
    (BL or screening) row, cells under MIN_CELL hidden; no values are printed except the categories of
    QC-flag rows. For the biospecimen file: each candidate assay by sample type, name, project and units,
    with the number of patients whose value is censored ('<x' / '>x') and the BIOMARKERS entry that would
    use it. For the SAA file: status by sample type, method, SAA type and project."""
    found = ppmi.find_tables(data_folder, C.BIO_TABLES)
    subjects = ppmi.load(data_folder)["patients"].index
    log(f"Patients counted: the {len(subjects)}-patient cohort, baseline rows only "
        f"(BL, or {C.SCREENING_EVENT}); counts below {MIN_CELL} shown as <{MIN_CELL}.")
    for key, path in found.items():
        log(f"\n{key}: {path.name if path else 'NOT FOUND (pattern ' + C.BIO_TABLES[key] + ')'}")
        if path is None:
            continue
        df = ppmi.read_table(path)
        log("  columns: " + ", ".join(map(str, df.columns)))
        if key == "biospecimen":
            need = [C.ID, C.BIO_EVENT_COL, C.BIO_TYPE_COL, C.BIO_TEST_COL, C.BIO_VALUE_COL]
            if any(c not in df.columns for c in need):
                log(f"  missing some of {need}: fix BIO_* in src/data/ppmi_config.py")
                continue
            b = _at_baseline(df, C.BIO_EVENT_COL, subjects)
            b = b[b[C.BIO_TEST_COL].astype(str).str.contains(CANDIDATE_TESTS, case=False, regex=True)].copy()
            b["_censored"] = [c for _, c in b[C.BIO_VALUE_COL].map(parse_value)]
            keys = [C.BIO_TYPE_COL, C.BIO_TEST_COL] + [c for c in BIO_EXTRA_KEYS if c in b.columns]
            log("  candidate assays: " + " | ".join(keys) + " | patients | censored | used by")
            for idx, grp in b.groupby(keys, dropna=False):
                n = grp[C.ID].nunique()
                n_cens = grp.loc[grp["_censored"], C.ID].nunique()
                log("    " + " | ".join(map(str, idx)) + f" | {_count(n)} | {_count(n_cens)} | "
                    + _matched_by(idx[0], idx[1]))
            qc = b[b[C.BIO_TEST_COL].astype(str).str.contains("qc", case=False)]
            for (test, value), grp in qc.groupby([C.BIO_TEST_COL, C.BIO_VALUE_COL], dropna=False):
                log(f"  {test} = {value}: {_count(grp[C.ID].nunique())} patients")
        if key == "saa":
            if any(c not in df.columns for c in (C.ID, C.SAA_EVENT_COL, C.SAA_STATUS_COL)):
                log("  missing some SAA columns: fix SAA_* in src/data/ppmi_config.py")
                continue
            s = _at_baseline(df, C.SAA_EVENT_COL, subjects)
            keys = [c for c in SAA_KEYS if c in s.columns] + [C.SAA_STATUS_COL]
            log("  " + " | ".join(keys) + " | patients")
            for idx, grp in s.groupby(keys, dropna=False):
                log("    " + " | ".join(map(str, idx)) + f" | {_count(grp[C.ID].nunique())}")


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.generic):
        o = o.item()
    if isinstance(o, float) and not np.isfinite(o):
        return None
    return o


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--labels", choices=["auto", "vader", "rule"], default="auto")
    ap.add_argument("--subtypes", default=None, help="labels file (default: rq1/subtypes.csv or rq4/rule_subtypes.csv)")
    ap.add_argument("--list-tests", action="store_true", help="print sample types, assay names and SAA values, then stop")
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    folder = data_dir(args.data_dir)
    if args.list_tests:
        list_tests(folder)
        return
    base = os.environ.get("PPMI_RESULTS_DIR") or "~/PPMI/results"
    default = {"vader": os.path.join(base, "rq1", "subtypes.csv"), "rule": os.path.join(base, "rq4", "rule_subtypes.csv")}
    source = args.labels
    if source == "auto":
        source = "vader" if outside_repo(default["vader"], "labels file").is_file() else "rule"
    path = outside_repo(args.subtypes or default[source], "labels file")
    if not path.is_file():
        raise SystemExit(f"Labels file {path} not found. For rule-based labels run "
                         "`python -m src.pipelines.rq4_rule_based` first; VaDER labels come from RQ1.")
    out = results_dir(args.out, f"rq3_{source}")
    out.mkdir(parents=True, exist_ok=True)

    summary, rows = run(folder, source, path)
    (out / "summary.json").write_text(json.dumps(_jsonable(summary), indent=2, allow_nan=False))
    table = results_table(summary)
    table.to_csv(out / "results.csv", index=False)
    rows.to_csv(out / "biomarker_values.csv", index=False)

    print(f"\nLabels: {summary['labels']['meaning']} ({summary['labels']['n_with_label']} patients)")
    print("Effects are severe vs other: ratio for log-scale markers, odds ratio for SAA, difference otherwise.\n")
    show = [c for c in ["biomarker", "n", "overall", "in_men", "in_women", "interaction", "q_interaction", "note"]
            if c in table.columns]
    with pd.option_context("display.width", 250, "display.max_columns", 20, "display.max_colwidth", 60):
        print(table[show].fillna("").to_string(index=False))
    print(f"\nwrote {out}/summary.json, results.csv (aggregate) and biomarker_values.csv (patient level: do not share)")


if __name__ == "__main__":
    main()

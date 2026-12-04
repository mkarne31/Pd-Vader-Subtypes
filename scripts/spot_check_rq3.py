"""Independent spot check of an RQ3 results folder (run in a plain Terminal, not an AI tool).

    python scripts/spot_check_rq3.py "$PPMI_RESULTS_DIR"/rq3_vader [LABELS_CSV]
    python scripts/spot_check_rq3.py "$PPMI_RESULTS_DIR"/rq3_rule  [LABELS_CSV]

LABELS_CSV defaults to OUT/../rq1/<file> (VaDER labels) or OUT/../rq4/<file> (rule-based), the file named in
summary.json. Uses only pandas / numpy / scipy / scikit-learn (and spot_check_raw.py next to this file), NOT the
project's own code.

Part A (always) reads OUT/summary.json and OUT/biomarker_values.csv:
  1. patients, sex and subtype labels against the labels file     2. covariates (age, years since diagnosis)
  3. every model refitted (least squares; logistic for SAA): estimates, intervals, p-values
  4. Benjamini-Hochberg q-values within each family               5. medians / % positive per subtype x sex
Part B (only if PPMI_DATA_DIR is set) recomputes from the raw CSVs:
  6. each marker's baseline value from the assay named in summary.json   7. CSF SAA status
  8. age and disease duration                                            9. raw rows of 3 patients
"""
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from scipy import stats
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).resolve().parent))
import spot_check_raw as raw  # noqa: E402

EFFECTS = {"overall": "main", "in_men": "int", "in_women": "int", "interaction": "int"}
MIN_CELL = 5


# ---- models ----------------------------------------------------------------------------------------------
def fit_ols(y, X):
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    df = len(y) - X.shape[1]
    s2 = np.sum((y - X @ coef) ** 2) / df
    return coef, s2 * np.linalg.inv(X.T @ X), stats.t(df)


def fit_logit(y, X):
    # unpenalised: C=inf on scikit-learn >= 1.8 (penalty=None is deprecated there), penalty=None before
    new = tuple(int(x) for x in sklearn.__version__.split(".")[:2]) >= (1, 8)
    m = LogisticRegression(**({"C": np.inf} if new else {"penalty": None}), fit_intercept=False,
                           solver="newton-cholesky", tol=1e-12, max_iter=500)
    coef = m.fit(X, y).coef_[0]
    mu = 1 / (1 + np.exp(-X @ coef))
    return coef, np.linalg.inv(X.T @ (X * (mu * (1 - mu))[:, None])), stats.norm()


def effect(fit, c):
    coef, cov, dist = fit
    c = np.asarray(c, float)
    est, se = float(c @ coef), float(np.sqrt(c @ cov @ c))
    q = dist.ppf(0.975)
    return {"estimate": est, "lower": est - q * se, "upper": est + q * se, "p": float(2 * dist.sf(abs(est / se)))}


def bh(p):
    """Benjamini-Hochberg: q_(i) = min over j >= i of p_(j) * m / j."""
    p = np.asarray(p, float)
    m = len(p)
    order = np.argsort(p)
    q = np.empty(m)
    running = 1.0
    for rank in range(m, 0, -1):
        i = order[rank - 1]
        running = min(running, p[i] * m / rank)
        q[i] = running
    return q


def refit(d, name, r, binary, log_scale):
    """Both models for one marker on the complete rows of `d`. Returns {effect: dict} and the n used."""
    keep = d[[name, "severe", "female", "age", "duration"]].dropna()
    y = keep[name].to_numpy(float)
    if log_scale and not binary:
        y = np.log(y)
    s, f = keep.severe.to_numpy(float), keep.female.to_numpy(float)
    covs = [keep[c].to_numpy(float) for c in ("age", "duration") if keep[c].std(ddof=0) > 1e-8]
    one = np.ones(len(keep))
    X = {"main": np.column_stack([one, s, f] + covs), "int": np.column_stack([one, s, f, s * f] + covs)}
    k = len(covs)
    contrast = {"overall": [0, 1, 0] + [0] * k, "in_men": [0, 1, 0, 0] + [0] * k,
                "in_women": [0, 1, 0, 1] + [0] * k, "interaction": [0, 0, 0, 1] + [0] * k}
    fitter = fit_logit if binary else fit_ols
    fits = {m: fitter(y, X[m]) for m in X}
    return {e: effect(fits[m], contrast[e]) for e, m in EFFECTS.items()}, len(keep), k


# ---- Part A ---------------------------------------------------------------------------------------------------
def load_labels(summ, out, labels_path):
    lab = summ["labels"]
    src = lab["source"]
    path = Path(labels_path) if labels_path else out.parent / ("rq1" if src == "vader" else "rq4") / lab["file"]
    if not path.is_file():
        return None, path
    df = pd.read_csv(path).set_index("PATNO")
    if src == "vader":
        sev = df["fast"].astype(float)
    else:
        sev = (df["rule_subtype"] == "diffuse_malignant").astype(float).where(df["rule_subtype"] != "unclassified")
    return pd.DataFrame({"severe": sev, "female": df.get("female")}), path


def cells(y, s, f, binary):
    out = {}
    for s_name, sv in (("other", 0), ("severe", 1)):
        for f_name, fv in (("men", 0), ("women", 1)):
            v = y[(s == sv) & (f == fv)]
            key = f"{s_name}_{f_name}"
            if len(v) < MIN_CELL:
                out[key] = {"n": f"<{MIN_CELL}" if len(v) else 0}
            elif binary:
                out[key] = {"n": len(v), "positive_%": round(100 * v.mean(), 1)}
            else:
                q1, med, q3 = np.quantile(v, [0.25, 0.5, 0.75])
                out[key] = {"n": len(v), "median": round(float(med), 3), "iqr": [round(float(q1), 3), round(float(q3), 3)]}
    return out


def main(out, labels_path=None):
    out = Path(out)
    check = raw.Tally()
    summ = json.loads((out / "summary.json").read_text())
    d = pd.read_csv(out / "biomarker_values.csv")
    print(f"Folder: {out}\nLabels: {summ['labels']['meaning']} (file {summ['labels']['file']})\n")

    print("1. Patients, sex and labels")
    n, nw = len(d), int((d.female == 1).sum())
    check(d.PATNO.is_unique, f"each patient appears once ({n} patients, {nw} women)")
    check(n == summ["n_patients"] and nw == summ["n_women"], "counts match summary.json")
    nl = int(d.severe.notna().sum())
    check(nl == summ["labels"]["n_with_label"], f"{nl} patients have a subtype label ({int(d.severe.sum())} severe)")
    lab, path = load_labels(summ, out, labels_path)
    if lab is None:
        print(f"  ---- labels file {path} not found: pass it as the 2nd argument to check the labels")
    else:
        print(f"      labels file: {path}")
        check(set(lab.index) == set(d.PATNO), f"labels file has the same patients ({len(lab)})")
        mine = d.PATNO.map(lab.severe)
        same = (mine == d.severe) | (mine.isna() & d.severe.isna())
        check(same.all(), f"'severe' matches the labels file for {int(same.sum())} of {n} patients")
        if lab.female.notna().any():
            check(d.PATNO.map(lab.female).eq(d.female).all(), "sex matches the labels file")

    print("\n2. Covariates")
    print(f"      age {d.age.min():.1f}-{d.age.max():.1f} years; years since diagnosis {d.duration.min():.2f}-"
          f"{d.duration.max():.2f}; missing: age {int(d.age.isna().sum())}, duration {int(d.duration.isna().sum())}")
    check((d.age.dropna() > 30).all(), "everyone is older than 30 at baseline (cohort rule)")
    check(d.duration.dropna().between(-1 / 12 - 1e-9, 2 + 1e-9).all(), "diagnosis 0-2 years before baseline (cohort rule)")

    print("\n3. Models refitted (value ~ severe * female + age + duration; logistic for SAA)")
    print("      each line: recomputed estimate [95% interval] p   ('!' = differs from summary.json)")
    mine_p = {}
    for name, r in summ["biomarkers"].items():
        binary = name == "saa_positive"
        log_scale = "log scale" in r.get("effect_scale", "")
        if name not in d:
            check(False, f"{name}: column missing from biomarker_values.csv")
            continue
        n_ok = int(d[[name, "severe", "female", "age", "duration"]].notna().all(axis=1).sum())
        check(n_ok == r["n"], f"{name}: n = {n_ok}")
        if "skipped" in r:
            print(f"      skipped by the pipeline: {r['skipped']}")
            continue
        if not binary and log_scale and (d[name].dropna() <= 0).any():
            check(False, f"{name}: non-positive values on a log-scale marker")
            continue
        try:
            eff, _, k = refit(d, name, r, binary, log_scale)
        except (np.linalg.LinAlgError, ValueError) as e:
            check(False, f"{name}: refit failed ({e})")
            continue
        tol = 1e-4 if binary else 1e-6
        bad = []
        for e, m in eff.items():
            ref = r[e]
            if not all(abs(m[x] - ref[x]) <= tol * max(1, abs(ref[x])) for x in ("estimate", "lower", "upper")) \
                    or abs(m["p"] - ref["p"]) > max(tol, 1e-3 * ref["p"]):
                bad.append(e)
            shown = {x: np.exp(m[x]) for x in ("estimate", "lower", "upper")} if (binary or log_scale) else m
            if "exp_estimate" in ref and abs(np.exp(m["estimate"]) - ref["exp_estimate"]) > tol * max(1, ref["exp_estimate"]):
                bad.append(e + " (exp)")
            print(f"        {e:<12} {shown['estimate']:9.3f} [{shown['lower']:9.3f}, {shown['upper']:9.3f}]  "
                  f"p {m['p']:.4f}{'  !' if e in bad else ''}")
        mine_p[name] = {e: eff[e]["p"] for e in ("overall", "interaction")}
        check(not bad and k == r.get("covariates_used", k),
              f"{name} ({r['effect_scale']}): all four effects match" + (f" (not: {bad})" if bad else ""))

    print("\n4. FDR (Benjamini-Hochberg within each family, separately for overall and interaction)")
    for e in ("overall", "interaction"):
        for fam in sorted({r.get("family", "primary") for r in summ["biomarkers"].values()}):
            names = [nm for nm, r in summ["biomarkers"].items() if e in r and r.get("family", "primary") == fam]
            if not names:
                continue
            q_mine = bh([summ["biomarkers"][nm][e]["p"] for nm in names])
            q_rep = [summ["biomarkers"][nm][e].get("p_fdr", np.nan) for nm in names]
            good = np.allclose(q_mine, q_rep, rtol=1e-9, atol=1e-12)
            check(good, f"{e}, {fam}: q = " + ", ".join(f"{nm} {q:.3f}" for nm, q in zip(names, q_mine)))

    print("\n5. Medians (IQR) or % positive per subtype x sex (cells under 5 patients hidden)")
    bad = []
    for name, r in summ["biomarkers"].items():
        if name not in d:
            continue
        keep = d[[name, "severe", "female", "age", "duration"]].dropna()
        mine = cells(keep[name].to_numpy(float), keep.severe.to_numpy(), keep.female.to_numpy(), name == "saa_positive")
        if mine != r["cells"]:
            bad.append(name)
    check(not bad, "cell summaries match summary.json for every marker" + (f" (not: {bad})" if bad else ""))

    data = os.environ.get("PPMI_DATA_DIR")
    if data:
        part_b(out, summ, d, data, check)
    else:
        print("\n6-9. skipped: set PPMI_DATA_DIR to recompute the values from the raw CSVs")
    check.report()
    return check


# ---- Part B ---------------------------------------------------------------------------------------------------
def covariates_from_raw(d, ids, data_dir, check):
    files = {k: raw.find(data_dir, pat) for k, pat in raw.FILES.items()}
    problem = raw.check_files(files)
    if problem:
        print(f"  skipped: {problem}")
        return
    print("    Part III ON-page rule (patients whose cohort membership disagrees with the run):")
    _, vis, c = raw.both_rules(data_dir, files, lambda vis, c: len(set(c["patients"].index) ^ ids))
    check(set(c["patients"].index) == ids,
          f"same patients as the raw Hahnel cohort ({len(set(c['patients'].index) & ids)} in both)")
    allp = c["all"].reindex(d.PATNO)
    gv = raw.grid(vis, allp)
    bl_date = d.PATNO.map(gv[gv.month == 0].set_index("PATNO")["date"])
    age = raw.years(bl_date, d.PATNO.map(allp["birth"])).to_numpy(float)
    dur = raw.years(bl_date, d.PATNO.map(allp["dx"])).to_numpy(float)
    for nm, mine in (("age", age), ("duration", dur)):
        theirs = d[nm].to_numpy(float)
        same = (np.isnan(mine) & np.isnan(theirs)) | (np.abs(mine - theirs) < 1e-9)
        check(same.all(), f"{nm}: {int(same.sum())} of {len(d)} patients match")


def parse_value(v):
    """'12.3' -> 12.3; '<200' / '>1700' -> 200 / 1700 (the limit); anything else -> NaN."""
    m = re.fullmatch(r"\s*([<>]=?)?\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)\s*", str(v).replace(",", ""))
    return float(m.group(2)) if m else np.nan


def as_text(s, col):
    t = s.astype("string").fillna("")
    return t.str.replace(r"\.0$", "", regex=True) if col == "PROJECTID" else t


def baseline_from(rows, value, event_col, how):
    """Per patient: the BL value (mean or max over rows), else the screening value."""
    bl = rows[rows[event_col] == "BL"].groupby("PATNO")[value].agg(how)
    sc = rows[rows[event_col] == "SC"].groupby("PATNO")[value].agg(how)
    return bl.combine_first(sc)


def part_b(out, summ, d, data_dir, check, n_walk=3):
    ids = set(d.PATNO)
    bio_path = raw.find(data_dir, r"^current_biospecimen_analysis_results")
    saa_path = raw.find(data_dir, r"^saa_biospecimen_analysis_results")
    print(f"\n6. Baseline biomarker values recomputed from the raw CSVs in {data_dir}")
    raw.show_files({"biospecimen": bio_path, "saa": saa_path}, out / "summary.json")
    used = {}
    bio_need = ["PATNO", "CLINICAL_EVENT", "TYPE", "TESTNAME", "TESTVALUE"]
    if bio_path is not None and raw.missing_columns(bio_path, bio_need):
        print(f"  biospecimen file is missing columns {raw.missing_columns(bio_path, bio_need)}: skipped")
    elif bio_path is not None:
        b = raw.read(bio_path)
        b = b[b.PATNO.isin(ids) & b.CLINICAL_EVENT.isin(["BL", "SC"])].copy()
        b["value"] = b.TESTVALUE.map(parse_value)
        b = b[b.value.notna()]
        for name, r in summ["biomarkers"].items():
            if name == "saa_positive":
                continue
            assay = (r.get("source") or {}).get("assay")
            if not assay:
                print(f"  ---- {name}: no assay recorded in summary.json")
                continue
            sel = pd.Series(True, index=b.index)
            for col, val in assay.items():
                if col != "n_patients" and col in b:
                    sel &= as_text(b[col], col).eq(str(val))
            rows = b[sel]
            used[name] = rows
            mine = d.PATNO.map(baseline_from(rows, "value", "CLINICAL_EVENT", "mean")).to_numpy(float)
            theirs = d[name].to_numpy(float)
            same = (np.isnan(mine) & np.isnan(theirs)) | (np.abs(mine - theirs) <= 1e-9 * np.maximum(1, np.abs(theirs)))
            desc = " / ".join(str(v) for k, v in assay.items() if k != "n_patients")
            check(same.all(), f"{name} [{desc}]: {int(same.sum())} of {len(d)} patients match; "
                  f"{int((~np.isnan(mine)).sum())} with a value (summary {r['source'].get('n_patients')}); "
                  f"{int(rows.TESTVALUE.astype(str).str.contains('[<>]').sum())} censored rows")
            if not same.all():
                print(pd.DataFrame({"PATNO": d.PATNO[~same], "pipeline": theirs[~same], "raw": mine[~same]})
                      .head(10).to_string(index=False))
            alts = r["source"].get("other_matching_assays") or []
            if alts:
                print("        other matching assays (not used): "
                      + "; ".join(" / ".join(str(v) for k, v in a.items() if k != "n_patients")
                                  + f" ({a['n_patients']} patients)" for a in alts))
    else:
        print("  biospecimen file not found")

    print("\n7. CSF SAA status (positive if any baseline row of the chosen assay is positive)")
    r = summ["biomarkers"].get("saa_positive")
    saa_need = ["PATNO", "CLINICAL_EVENT", "SAA_Status"]
    if saa_path is not None and raw.missing_columns(saa_path, saa_need):
        print(f"  SAA file is missing columns {raw.missing_columns(saa_path, saa_need)}: skipped")
    elif saa_path is not None and r is not None:
        s = raw.read(saa_path)
        s = s[s.PATNO.isin(ids) & s.CLINICAL_EVENT.isin(["BL", "SC"])].copy()
        if "TYPE" in s:
            s = s[s.TYPE.astype("string").str.strip().str.fullmatch(r"cerebrospinal fluid|csf", case=False).fillna(False)]
        st = s.SAA_Status.astype("string").str.strip().str.lower()
        s["pos"] = np.where(st.eq("positive"), 1.0, np.where(st.eq("negative"), 0.0, np.nan))
        s = s[s.pos.notna()]
        for col, val in ((r.get("source") or {}).get("assay") or {}).items():
            if col != "n_patients" and col in s:
                s = s[as_text(s[col], col).eq(str(val))]
        used["saa_positive"] = s
        mine = d.PATNO.map(baseline_from(s, "pos", "CLINICAL_EVENT", "max")).to_numpy(float)
        theirs = d.saa_positive.to_numpy(float)
        same = (np.isnan(mine) & np.isnan(theirs)) | (mine == theirs)
        desc = " / ".join(str(v) for k, v in ((r.get("source") or {}).get("assay") or {}).items() if k != "n_patients")
        check(same.all(), f"SAA [{desc}]: {int(same.sum())} of {len(d)} patients match; "
              f"{int((~np.isnan(mine)).sum())} with a status, {int(np.nansum(mine))} positive")
    else:
        print("  SAA file or result not found")

    print("\n8. Age and years since diagnosis at baseline")
    covariates_from_raw(d, ids, data_dir, check)

    print(f"\n9. Raw rows of {n_walk} patients (check against the PPMI CSVs by hand)")
    for _, p in d.sample(min(n_walk, len(d)), random_state=8).iterrows():
        print(f"  PATNO {int(p.PATNO)}: severe {p.severe}, {'woman' if p.female else 'man'}, age {p.age:.2f}, "
              f"duration {p.duration:.2f}")
        for name, rows in used.items():
            rr = rows[rows.PATNO == p.PATNO]
            if len(rr):
                vals = ", ".join(f"{e} {v}" for e, v in zip(rr.CLINICAL_EVENT,
                                                            rr.SAA_Status if name == "saa_positive" else rr.TESTVALUE))
                print(f"    {name:<15} rows: {vals}  ->  pipeline value {p[name]}")


if __name__ == "__main__":
    if len(sys.argv) not in (2, 3):
        raise SystemExit(__doc__)
    sys.exit(1 if main(*sys.argv[1:]).fails else 0)

"""Independent spot check of an RQ4 results folder (run in a plain Terminal, not an AI tool).

    python scripts/spot_check_rq4.py "$PPMI_RESULTS_DIR"/rq4 [VADER_SUBTYPES_CSV]

VADER_SUBTYPES_CSV defaults to OUT/../rq1/<the file named in summary.json>. Uses only pandas / numpy /
scikit-learn (and spot_check_raw.py next to this file), NOT the project's own code.

Part A (always) reads OUT/summary.json and OUT/rule_subtypes.csv:
  1. patients and sex             2. cut-offs (75th percentile; 25th for MoCA)
  3. every patient re-classified with an independently written rule, under both tie rules
  4. counts, percentages, patients at a cut-off and the women-minus-men gap
  5. agreement with VaDER: crosstab, ARI and the sex gaps (point estimates; the intervals are random)
Part B (only if PPMI_DATA_DIR is set) rebuilds the cohort and the four baseline scores from the raw CSVs:
  6. cohort and sex (Part III ON pages: both the pre- and post-2 Dec 2026 rule are tried; the matching one is used)
  7. baseline motor (UPDRS II + III), MoCA, SCOPA-AUT and RBDSQ per patient
  8. raw values of 3 patients to check by hand
"""
import itertools
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import spot_check_raw as raw  # noqa: E402

MILD, INTER, DIFFUSE, UNCL = "mild_motor_predominant", "intermediate", "diffuse_malignant", "unclassified"
ORDER = [MILD, INTER, DIFFUSE]
SCORES = ["motor", "moca", "rbdsq", "scopa"]
CUT_KEY = {"motor": "motor", "moca": "moca", "rbdsq": "rbd", "scopa": "scopa"}
RBD_CORE = ["DRMVIVID", "DRMAGRAC", "DRMNOCTB", "SLPLMBMV", "SLPINJUR", "DRMVERBL", "DRMFIGHT", "DRMUMV",
            "DRMOBJFL", "MVAWAKEN", "DRMREMEM", "SLPDSTRB"]
RBD_NEURO = ["STROKE", "HETRA", "PARKISM", "RLS", "NARCLPSY", "DEPRS", "EPILEPSY", "BRNINFM", "CNSOTH"]


def same_count(reported, n):
    """summary.json hides counts 1-4 as '<5'."""
    if isinstance(reported, str) and reported.startswith("<"):
        return 0 < n < int(reported[1:])
    return int(reported) == int(n)


def state(x, cut, low_is_bad=False):
    """'bad' (beyond the cut-off), 'at' (exactly on it), 'good', or None if missing."""
    if pd.isna(x):
        return None
    if x == cut:
        return "at"
    return "bad" if ((x < cut) if low_is_bad else (x > cut)) else "good"


def label_of(states, ties):
    """Fereshtehnejad 2017 for complete states (motor, cognition, RBD, autonomic)."""
    m, *nm = states
    if (m == "bad" and "bad" in nm) or all(s == "bad" for s in nm):
        return DIFFUSE
    mild = all(s == "good" for s in states) if ties == "intermediate" else all(s != "bad" for s in states)
    return MILD if mild else INTER


def classify(row, cuts, ties):
    """Try every possible state for each missing score; classified only if they all give the same subtype."""
    st = [state(row[s], cuts[CUT_KEY[s]], low_is_bad=(s == "moca")) for s in SCORES]
    options = [[x] if x is not None else ["bad", "at", "good"] for x in st]
    labels = {label_of(list(c), ties) for c in itertools.product(*options)}
    return labels.pop() if len(labels) == 1 else UNCL


def sex_gap(sev, female):
    sev, female = np.asarray(sev, float), np.asarray(female)
    return {"women": 100 * sev[female == 1].mean(), "men": 100 * sev[female == 0].mean(),
            "gap": sev[female == 1].mean() - sev[female == 0].mean(),
            "men_in_severe": 100 * (female[sev == 1] == 0).mean() if sev.sum() else None,
            "men_in_rest": 100 * (female[sev == 0] == 0).mean() if (sev == 0).sum() else None}


def check_gap(check, mine, rep, what):
    good = (abs(mine["gap"] - rep["estimate"]) < 1e-9 and round(mine["women"], 1) == rep["women_severe_%"]
            and round(mine["men"], 1) == rep["men_severe_%"]
            and (rep.get("men_in_severe_%") is None or round(mine["men_in_severe"], 1) == rep["men_in_severe_%"])
            and (rep.get("men_in_rest_%") is None or round(mine["men_in_rest"], 1) == rep["men_in_rest_%"]))
    check(good, f"{what}: women {mine['women']:.1f}%, men {mine['men']:.1f}%, gap W-M {mine['gap']:+.3f} "
          f"(summary interval [{rep['lower']:+.3f}, {rep['upper']:+.3f}])")


def counts_check(check, labels, female, rep, what):
    bad = []
    for name in ORDER + [UNCL]:
        sel = labels == name
        mine = {"all": sel.sum(), "women": (sel & (female == 1)).sum(), "men": (sel & (female == 0)).sum()}
        if not all(same_count(rep[name][k], mine[k]) for k in mine):
            bad.append(name)
        print(f"      {name:<24} all {mine['all']:>4}  women {mine['women']:>4}  men {mine['men']:>4}   "
              f"(summary {rep[name]['all']} / {rep[name]['women']} / {rep[name]['men']})")
    check(not bad, f"{what}: counts by subtype and sex match summary.json" + (f" (not: {bad})" if bad else ""))


def percent_check(check, labels, rep, what):
    cl = labels[labels != UNCL]
    mine = {n: round(100 * float(np.mean(cl == n)), 1) for n in ORDER}
    check(mine == {n: rep[n] for n in ORDER}, f"{what}: % of classified {mine}")


def main(out, vader_path=None):
    out = Path(out)
    check = raw.Tally()
    summ = json.loads((out / "summary.json").read_text())
    rows = pd.read_csv(out / "rule_subtypes.csv")
    ties, other = summ.get("ties", "intermediate"), summ.get("tie_sensitivity", {}).get("other_rule", "mild")
    print(f"Folder: {out}  (tie rule: {ties}; sensitivity: {other})\n")

    print("1. Patients and sex")
    n, nw = len(rows), int((rows.female == 1).sum())
    check(rows.PATNO.is_unique, f"each patient appears once ({n} patients, {nw} women)")
    check(n == summ["n_patients"] and nw == summ["n_women"], "counts match summary.json")
    miss = {s: int(rows[s].isna().sum()) for s in SCORES}
    rep_miss = summ["missing_baseline"]
    check(miss == {"motor": rep_miss["motor"], "moca": rep_miss["moca"], "rbdsq": rep_miss["rbdsq"],
                   "scopa": rep_miss["scopa"]}, f"missing baseline scores {miss}")
    print("      score ranges: " + ", ".join(f"{s} {rows[s].min():g}-{rows[s].max():g}" for s in SCORES)
          + "  (motor 0-184, MoCA 0-30, RBDSQ 0-13, SCOPA-AUT 0-69)")
    check(rows.motor.dropna().between(0, 184).all() and rows.moca.dropna().between(0, 30).all()
          and rows.rbdsq.dropna().between(0, 13).all() and rows.scopa.dropna().between(0, 69).all(),
          "every score is inside its possible range")

    print("\n2. Cut-offs")
    cuts = {"motor": rows.motor.quantile(0.75), "moca": rows.moca.quantile(0.25),
            "rbd": rows.rbdsq.quantile(0.75), "scopa": rows.scopa.quantile(0.75)}
    check(all(abs(cuts[k] - summ["cutoffs"][k]) < 1e-9 for k in cuts),
          "recomputed " + ", ".join(f"{k} {v:g}" for k, v in cuts.items())
          + "  (summary " + ", ".join(f"{k} {v:g}" for k, v in summ["cutoffs"].items()) + ")")
    cuts = summ["cutoffs"]                     # classify with the run's own cut-offs from here on

    print("\n3. Re-classification (missing scores: classified only if every possible value gives the same subtype)")
    other_col = f"rule_subtype_ties_{other}"
    rows["mine"] = rows.apply(classify, axis=1, cuts=cuts, ties=ties)
    rows["mine_other"] = rows.apply(classify, axis=1, cuts=cuts, ties=other)
    for col, mcol, rule in (("rule_subtype", "mine", ties), (other_col, "mine_other", other)):
        if col not in rows:
            print(f"      {col}: not in this file")
            continue
        diff = rows[col] != rows[mcol]
        check(not diff.any(), f"ties -> {rule}: {int((~diff).sum())} of {n} patients get the same subtype")
        if diff.any():
            print(rows.loc[diff, ["PATNO"] + SCORES + [col, mcol]].head(10).to_string(index=False))

    print("\n4. Counts and the sex gap in diffuse malignant")
    lab, fem = rows.rule_subtype.to_numpy(), rows.female.to_numpy()
    counts_check(check, lab, fem, summ["subtype_counts"], f"ties -> {ties}")
    check(int((lab != UNCL).sum()) == summ["n_classified"], f"{int((lab != UNCL).sum())} patients classified")
    percent_check(check, lab, summ["subtype_percent"], f"ties -> {ties}")
    cl = lab != UNCL
    check_gap(check, sex_gap(lab[cl] == DIFFUSE, fem[cl]), summ["rule_sex"], "diffuse malignant by sex")
    ts = summ.get("tie_sensitivity")
    if ts and other_col in rows:
        at = {k: int((rows[s] == cuts[k]).sum()) for s, k in CUT_KEY.items()}
        check(all(same_count(ts["patients_exactly_at_cutoff"][k], v) for k, v in at.items()),
              f"patients exactly at a cut-off {at}")
        lab2 = rows[other_col].to_numpy()
        changed = int((lab != lab2).sum())
        check(changed == ts["n_patients_changing_subtype"], f"{changed} patients change subtype under ties -> {other}")
        counts_check(check, lab2, fem, ts["subtype_counts"], f"ties -> {other}")
        percent_check(check, lab2, ts["subtype_percent"], f"ties -> {other}")
        cl2 = lab2 != UNCL
        check_gap(check, sex_gap(lab2[cl2] == DIFFUSE, fem[cl2]), ts["rule_sex"], f"diffuse malignant by sex, ties -> {other}")
        print(f"      Fereshtehnejad 2017 (PPMI, n 421): {ts['fereshtehnejad_2017_ppmi']['percent']}")

    cmp_ = summ.get("comparison")
    print("\n5. Agreement with VaDER")
    if cmp_ is None:
        print("      no comparison in summary.json (the run had no VaDER file)")
    else:
        vader_path = Path(vader_path) if vader_path else out.parent / "rq1" / cmp_["vader_file"]
        if not vader_path.is_file():
            print(f"      skipped: {vader_path} not found (pass the VaDER subtypes.csv as the 2nd argument)")
        else:
            v = pd.read_csv(vader_path).set_index("PATNO")
            print(f"      VaDER file: {vader_path}")
            check(set(v.index) == set(rows.PATNO), f"VaDER file has the same patients ({len(v)})")
            vf = rows.PATNO.map(v["female"])
            check(vf.eq(rows.female).all(), "sex agrees with the VaDER file for every patient")
            fast = rows.PATNO.map(v["fast"]).to_numpy(float)
            both = cl & ~np.isnan(fast)
            lb, fb, sx = lab[both], fast[both].astype(int), fem[both]
            check(int(both.sum()) == cmp_["n_both"], f"{int(both.sum())} patients have both labels")
            bad = [r for r in ORDER for c, f in (("vader_slow", 0), ("vader_fast", 1))
                   if not same_count(cmp_["crosstab"][r][c], ((lb == r) & (fb == f)).sum())]
            for r in ORDER:
                print(f"      {r:<24} slow {((lb == r) & (fb == 0)).sum():>4}   fast {((lb == r) & (fb == 1)).sum():>4}")
            check(not bad, "crosstab matches summary.json")
            ari = adjusted_rand_score(lb, fb)
            check(abs(ari - cmp_["ari_3_vs_2"]) < 1e-9, f"adjusted Rand index {ari:.4f}")
            dm = lb == DIFFUSE
            a = round(100 * fb[dm].mean(), 1) if dm.any() else None
            b = round(100 * dm[fb == 1].mean(), 1) if fb.any() else None
            check(a == cmp_["diffuse_malignant_that_are_fast_%"] and b == cmp_["fast_that_are_diffuse_malignant_%"],
                  f"{a}% of diffuse malignant are VaDER-fast; {b}% of VaDER-fast are diffuse malignant")
            g_r, g_v = sex_gap(dm, sx), sex_gap(fb, sx)
            check_gap(check, g_r, cmp_["rule_sex_same_patients"], "rule-based, same patients")
            check_gap(check, g_v, cmp_["vader_sex_same_patients"], "VaDER fast, same patients")
            d = cmp_["rule_minus_vader_sex_gap"]
            check(abs((g_r["gap"] - g_v["gap"]) - d["estimate"]) < 1e-9,
                  f"rule minus VaDER sex gap {g_r['gap'] - g_v['gap']:+.3f} "
                  f"(summary interval [{d['lower']:+.3f}, {d['upper']:+.3f}])")

    data = os.environ.get("PPMI_DATA_DIR")
    if data:
        part_b(out, rows, data, check)
    else:
        print("\n6-8. skipped: set PPMI_DATA_DIR to rebuild the scores from the raw CSVs")
    check.report()
    return check


def rbdsq(data_dir):
    """Baseline RBDSQ per patient: 1 point per 'yes' (1) on the 12 core items (all must be 0/1), plus 1 if any
    nervous-system disease item is 'yes'. First BL row with a total in file order, else the first SC row."""
    path = raw.find(data_dir, r"^rem_sleep_behavior_disorder_(screening_)?questionnaire")
    if path is None:
        return None, None, None
    if raw.missing_columns(path, ["PATNO", "EVENT_ID"]):
        print(f"  RBD questionnaire is missing columns {raw.missing_columns(path, ['PATNO', 'EVENT_ID'])}")
        return None, None, None
    d = raw.read(path).copy()
    core = pd.DataFrame({c: pd.to_numeric(d[c], errors="coerce") if c in d else np.nan for c in RBD_CORE})
    core = core.where(core.isin([0, 1]))
    neuro = pd.DataFrame({c: pd.to_numeric(d[c], errors="coerce") for c in RBD_NEURO if c in d})
    d["total"] = (core.sum(axis=1) + (neuro == 1).any(axis=1).astype(int)).where(core.notna().all(axis=1))
    have = d[d.total.notna()]
    bl = have[have.EVENT_ID == "BL"].drop_duplicates("PATNO").set_index("PATNO")["total"]
    sc = have[have.EVENT_ID == "SC"].drop_duplicates("PATNO").set_index("PATNO")["total"]
    return bl, sc, path


def part_b(out, rows, data_dir, check, n_walk=3):
    files = {k: raw.find(data_dir, pat) for k, pat in raw.FILES.items()}
    print(f"\n6. Cohort and sex rebuilt from the raw CSVs in {data_dir}")
    raw.show_files(files, out / "summary.json")
    problem = raw.check_files(files)
    if problem:
        print(f"  skipped: {problem}")
        return

    def baseline(vis, c):
        gv = raw.grid(vis, c["all"].reindex(rows.PATNO))
        b = gv[gv.month == 0].set_index("PATNO")
        return pd.DataFrame({"motor": b.updrs2 + b.updrs3, "moca": b.moca, "scopa": b.scopa}).reindex(rows.PATNO)

    def disagreements(vis, c):
        m, r = baseline(vis, c).motor.to_numpy(float), rows.motor.to_numpy(float)
        same = (np.isnan(m) & np.isnan(r)) | (m == r)
        return int((~same).sum()) + len(set(c["patients"].index) ^ set(rows.PATNO))
    print("    Part III ON-page rule (patients whose cohort membership or baseline motor score disagrees with the run):")
    rule_name, vis, c = raw.both_rules(data_dir, files, disagreements)
    ids_raw, ids = set(c["patients"].index), set(rows.PATNO)
    check(ids_raw == ids, f"same patients as the raw Hahnel cohort ({len(ids_raw & ids)} in both; only in raw "
          f"{sorted(ids_raw - ids)[:10]}; only in rule_subtypes.csv {sorted(ids - ids_raw)[:10]})")
    agree = rows.PATNO.map(c["all"]["female"]).eq(rows.female)
    check(agree.all(), f"sex matches raw SEX (0 = female) for {int(agree.sum())} of {len(rows)} patients")

    print("\n7. Baseline scores per patient (BL, else screening; visits with a date up to 2020 only)")
    mine = baseline(vis, c)
    bl, sc, path = rbdsq(data_dir)
    if path is None:
        print("  RBD questionnaire not found: RBDSQ not checked")
        mine["rbdsq"] = np.nan
    else:
        print(f"  rbd: {path.name}")
        mine["rbdsq"] = rows.PATNO.map(bl).fillna(rows.PATNO.map(sc)).to_numpy()
    for s in SCORES:
        if s == "rbdsq" and path is None:
            continue
        a, r = mine[s].to_numpy(float), rows[s].to_numpy(float)
        same = (np.isnan(a) & np.isnan(r)) | (np.abs(a - r) < 1e-9)
        check(same.all(), f"{s}: {int(same.sum())} of {len(rows)} patients match "
              f"({int(np.isnan(r).sum())} missing in the pipeline, {int(np.isnan(a).sum())} in the raw rebuild)")
        if not same.all():
            bad = pd.DataFrame({"PATNO": rows.PATNO[~same], "pipeline": r[~same], "raw": a[~same]})
            print(bad.head(10).to_string(index=False))

    print(f"\n8. Raw rows behind {n_walk} patients' baseline scores (check against the PPMI CSVs by hand)")
    print("   motor = NP2PTOT + NP3TOT at BL; Part III: the OFF (PDSTATE OFF) or untreated (PDTRTMNT 0) exam, else one of")
    print("   unknown state; MoCA and SCOPA-AUT at BL, else SC; SCOPA-AUT = SCAU1-25 with 9 -> 3 on items 8-13,")
    print("   9 -> missing elsewhere, 22-25 optional; RBDSQ = 12 core items + 1 if any nervous-system disease item is 1")
    show = {"updrs2": ["NP2PTOT"], "updrs3": ["PDSTATE", "PDTRTMNT", "PAG_NAME", "NP3TOT"], "moca": ["MCATOT"]}
    for _, r in rows.sample(min(n_walk, len(rows)), random_state=5).iterrows():
        print(f"  PATNO {int(r.PATNO)}: {r.rule_subtype}; pipeline motor {r.motor:g}, MoCA {r.moca:g}, "
              f"RBDSQ {r.rbdsq:g}, SCOPA-AUT {r.scopa:g}")
        for key, cols in show.items():
            if files.get(key) is None:
                continue
            t = raw.read(files[key])
            t = t[(t.PATNO == r.PATNO) & t.EVENT_ID.isin(["SC", "BL"])]
            for _, x in t.iterrows():
                print(f"    {key:<7} {x.EVENT_ID:<3} {str(x.get('INFODT', '')):>8}  "
                      + "  ".join(f"{c} {x.get(c)}" for c in cols if c in t))
        if files.get("scopa") is not None:
            t = raw.read(files["scopa"])
            for _, x in t[(t.PATNO == r.PATNO) & t.EVENT_ID.isin(["SC", "BL"])].iterrows():
                print(f"    scopa   {x.EVENT_ID:<3} {str(x.get('INFODT', '')):>8}  "
                      + " ".join(f"{i}:{x.get(f'SCAU{i}')}" for i in range(1, 26) if f"SCAU{i}" in t))

if __name__ == "__main__":
    if len(sys.argv) not in (2, 3):
        raise SystemExit(__doc__)
    sys.exit(1 if main(*sys.argv[1:]).fails else 0)

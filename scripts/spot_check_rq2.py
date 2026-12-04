"""Independent spot check of an RQ2 prognosis results folder (run in a plain Terminal, not an AI tool).

    python scripts/spot_check_rq2.py "$PPMI_RESULTS_DIR"/rq2_light
    python scripts/spot_check_rq2.py "$PPMI_RESULTS_DIR"/rq2_fast_expanded [MAX_VISIT_DATE]

Uses only pandas / numpy / scikit-learn, NOT the project's own code, so it checks the pipeline rather than
repeating it. Reads OUT/oof_predictions.csv, OUT/summary.json and OUT/fold*/ltjmm.npz (checks 1-6), and,
if PPMI_DATA_DIR is set, the raw MDS-UPDRS Part II / Part III and Demographics CSVs (checks 7-8).
MAX_VISIT_DATE defaults to 2020-12-31 (Hahnel cohort), or 2026-12-31 if the folder name contains "expanded".
"""
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

PROBS = ["p_fast_baseline", "p_fast_followup", "p_rapid_direct_baseline", "p_rapid_direct_followup"]


def ok(flag):
    return "OK  " if flag else "FAIL"


def main(out):
    out = Path(out)
    oof = pd.read_csv(out / "oof_predictions.csv")
    summ = json.loads((out / "summary.json").read_text())
    print(f"Folder: {out}\n")

    # 1. Folds: every patient held out exactly once, sex balanced across folds
    print("1. Folds")
    print(f"  {ok(oof['PATNO'].is_unique)} each patient appears once ({len(oof)} patients, "
          f"{int(oof['female'].sum())} women)")
    print(f"  {ok((oof['fold'] >= 0).all())} every patient has a held-out fold")
    print("  per fold: n / % women  " + ", ".join(
        f"{f}: {len(g)} / {100 * g['female'].mean():.1f}%" for f, g in oof.groupby("fold")))

    # 2. Leakage: no held-out patient in that fold's LTJMM fit; LTJMM = the training patients
    print("\n2. Leakage (held-out patients never in their fold's LTJMM fit)")
    for f, g in oof.groupby("fold"):
        npz = out / f"fold{f}" / "ltjmm.npz"
        if not npz.exists():
            print(f"  ---- fold {f}: {npz.name} not found, skipped")
            continue
        subj = set(np.load(npz, allow_pickle=True)["subjects"].tolist())
        held = set(g["PATNO"])
        train = set(oof["PATNO"]) - held
        print(f"  {ok(not subj & held)} fold {f}: {len(subj & held)} held-out patients in LTJMM; "
              f"LTJMM has {len(subj)} patients, {len(subj - train)} outside the training set")

    # 3. Outcome: rapid = top quartile of change_per_year among patients with an outcome
    print("\n3. Outcome")
    has = oof["change_per_year"].notna()
    cut = np.quantile(oof.loc[has, "change_per_year"], 0.75)
    rapid_re = (oof.loc[has, "change_per_year"] >= cut).astype(float)
    o = summ["outcome"]
    print(f"  {ok(abs(cut - o['cutoff_per_year']) < 1e-9)} cut-off {cut:.3f} points/year "
          f"(summary {o['cutoff_per_year']:.3f})")
    print(f"  {ok((rapid_re == oof.loc[has, 'rapid']).all())} rapid label = change >= cut-off for every patient")
    print(f"  {ok(oof['rapid'][~has].isna().all())} patients without an outcome have no rapid label")
    for name, m in (("women", oof["female"] == 1), ("men", oof["female"] == 0)):
        n, r = int((has & m).sum()), int(oof.loc[has & m, "rapid"].sum())
        s = o["by_sex"][name]
        print(f"  {ok(n == s['n_outcome'] and r == s['n_rapid'])} {name}: {n} with outcome, {r} rapid")
    print(f"  change_per_year among scored: median {oof.loc[has, 'change_per_year'].median():.2f}, "
          f"min {oof.loc[has, 'change_per_year'].min():.1f}, max {oof.loc[has, 'change_per_year'].max():.1f}")
    folds = summ.get("folds", [])
    if folds and "train_rapid_cutoff_per_year" in folds[0]:
        print("  training-fold cut-offs (direct model labels): "
              + ", ".join(f"{r['train_rapid_cutoff_per_year']:.2f}" for r in folds))
    else:
        print("  NOTE: no train_rapid_cutoff_per_year in summary.json -> direct model trained on the "
              "cohort-wide cut-off (pre-12-Nov code)")

    # 4. AUCs recomputed with scikit-learn
    print("\n4. Pooled AUCs recomputed with scikit-learn (vs summary.json)")
    d = oof[has]
    print(f"  {'probability':<26}{'all':>14}{'women':>14}{'men':>14}{'gap W-M':>10}")
    for p in PROBS:
        vals = [roc_auc_score(d["rapid"], d[p]),
                roc_auc_score(d.loc[d.female == 1, "rapid"], d.loc[d.female == 1, p]),
                roc_auc_score(d.loc[d.female == 0, "rapid"], d.loc[d.female == 0, p])]
        s = summ["pooled"][p]
        ref = [s["auc_overall"], s["auc_women"], s["auc_men"]]
        cells = "".join(f"{v:.3f}/{r:.3f}{'' if abs(v - r) < 1e-6 else '!'}".rjust(14) for v, r in zip(vals, ref))
        print(f"  {p:<26}{cells}{vals[1] - vals[2]:>+10.3f}")
    print("  (each cell: recomputed / summary; '!' marks a mismatch)")
    print(f"  missing probabilities among scored patients: {int(d[PROBS].isna().sum().sum())}")

    # 5. Paired differences (point estimates only)
    print("\n5. Direct minus subtype AUC, same patients")
    for fs in ("baseline", "followup"):
        diff = roc_auc_score(d["rapid"], d[f"p_rapid_direct_{fs}"]) - roc_auc_score(d["rapid"], d[f"p_fast_{fs}"])
        print(f"  {fs}: {diff:+.3f}")

    # 6. Patients to check by hand
    print("\n6. Check these by hand in the raw MDS-UPDRS Part II (NP2PTOT) and Part III (NP3TOT) CSVs:")
    print("   change/yr = [(NP2PTOT + NP3TOT) at the LATEST of V06-V10 (24-48 months) with both present]")
    print("             - [(NP2PTOT + NP3TOT) at BL], divided by years between the two INFODT dates.")
    print("   Part III: use the OFF (or untreated) exam if a visit has two rows (PDSTATE / PAG_NAME).")
    for _, r in d.sample(5, random_state=7).iterrows():
        print(f"   PATNO {int(r.PATNO)}: change/yr {r.change_per_year:.2f}, rapid {int(r.rapid)}, "
              f"{'woman' if r.female else 'man'}")
    return oof


# ---- 7-8. Independent recomputation from the raw PPMI CSVs ----------------------------------------------
WINDOW = {"V06": 24, "V07": 30, "V08": 36, "V09": 42, "V10": 48}    # PPMI visit -> months since baseline


def _norm(name):
    return re.sub(r"_+", "_", re.sub(r"[^a-z0-9]+", "_", name.lower()))


def _find(data_dir, pattern):
    hits = sorted((p for p in Path(data_dir).rglob("*.csv") if re.match(pattern, _norm(p.name))),
                  key=lambda p: p.stat().st_mtime)
    return hits[-1] if hits else None


def _month_index(s):
    dt = pd.to_datetime(s.astype("string").str.strip(), format="%m/%Y", errors="coerce")
    return dt.dt.year * 12 + dt.dt.month


ON_PAGES_RUNS = ["NUPDRS3A"]                 # what every run so far used (config before the 2 Dec audit)
ON_PAGES_NOW = ["NUPDRS3A", "NUPDR3ON"]      # the audited config on main


def recompute(p2, p3, oof, max_visit, on_pages):
    """Change/yr of UPDRS II + III from raw rows, written from the rules, not from the project's code.
    Part III: per visit prefer OFF/untreated, then unknown state; a visit with only ON exams counts as missing."""
    p3 = p3.copy()
    state = p3.get("PDSTATE", pd.Series(index=p3.index, dtype="string")).astype("string").str.strip().str.upper()
    treat = pd.to_numeric(p3.get("PDTRTMNT", pd.Series(index=p3.index, dtype=float)), errors="coerce")
    page = p3.get("PAG_NAME", pd.Series(index=p3.index, dtype="string")).astype("string").str.strip().str.upper()
    off = (state == "OFF").fillna(False) | (treat == 0).fillna(False)
    on = (state == "ON").fillna(False) | ((state.isna() | (state == "")) & page.isin(on_pages)).fillna(False)
    p3["rank"] = np.where(off, 0, np.where(on, 2, 1))
    p3["np3"] = pd.to_numeric(p3.NP3TOT, errors="coerce").where(lambda x: x.between(0, 132))
    p3["m"] = _month_index(p3.INFODT)
    p3["n_exams"] = p3.groupby(["PATNO", "EVENT_ID"]).PATNO.transform("size")
    p3 = p3.sort_values(["PATNO", "EVENT_ID", "rank", "np3", "m"], na_position="last") \
           .drop_duplicates(["PATNO", "EVENT_ID"])
    p3.loc[p3["rank"] == 2, "np3"] = np.nan

    v = p3[["PATNO", "EVENT_ID", "np3", "m", "rank", "n_exams"]].merge(
        p2[["PATNO", "EVENT_ID", "np2", "m"]], on=["PATNO", "EVENT_ID"], how="outer", suffixes=("", "_p2"))
    v["m"] = v["m"].fillna(v["m_p2"])                          # date: Part III, else Part II
    cap = pd.Timestamp(max_visit)
    v = v[v["m"].isna() | (v["m"] <= cap.year * 12 + cap.month)]
    v["total"] = v.np2 + v.np3
    v["grid"] = v.EVENT_ID.map({"BL": 0, **WINDOW})

    bl = v[v.EVENT_ID == "BL"].set_index("PATNO")
    late = v[(v.EVENT_ID != "BL") & v.total.notna()].sort_values(["PATNO", "grid"]) \
            .drop_duplicates("PATNO", keep="last").set_index("PATNO")
    r = pd.DataFrame({"PATNO": oof.PATNO.to_numpy()})
    r["bl_total"] = r.PATNO.map(bl.total)
    r["late_event"] = r.PATNO.map(late.EVENT_ID)
    r["late_total"] = r.PATNO.map(late.total)
    months = r.PATNO.map(late.m) - r.PATNO.map(bl.m)
    months = months.fillna(r.PATNO.map(late.grid))             # no date: scheduled months
    r["change_raw"] = np.where(months / 12 > 0, (r.late_total - r.bl_total) / (months / 12), np.nan)
    r["change_pipeline"] = oof.change_per_year.to_numpy()
    return v, r


def raw_check(oof, data_dir, max_visit, n_show=10, n_walk=3):
    files = {"Part II": _find(data_dir, r"^mds_updrs_part_ii_patient_questionnaire"),
             "Part III": _find(data_dir, r"^mds_updrs_part_iii_\d"),
             "Demographics": _find(data_dir, r"^demographics")}
    print(f"\n7. Raw-data recomputation (files in {data_dir}; visits up to {max_visit})")
    for k, p in files.items():
        print(f"  {k}: {p.name if p else 'NOT FOUND'}")
    if not all(files.values()):
        print("  skipped: a file is missing")
        return
    ids = set(oof["PATNO"])
    events = ["BL"] + list(WINDOW)

    # Sex: PPMI SEX 0 = female
    demo = pd.read_csv(files["Demographics"], low_memory=False).drop_duplicates("PATNO", keep="last")
    sex = oof["PATNO"].map(demo.set_index("PATNO")["SEX"])
    agree = ((sex == 0).astype(int) == oof["female"]) & sex.notna()
    print(f"  {ok(agree.all())} sex in oof_predictions matches raw SEX (0 = female) for "
          f"{int(agree.sum())} of {len(oof)} patients")

    # Part II: one row per visit, NP2PTOT in 0-52, prefer a row with a total, then the earlier date
    p2 = pd.read_csv(files["Part II"], low_memory=False, usecols=lambda c: c in
                     ("PATNO", "EVENT_ID", "INFODT", "NP2PTOT"))
    p2 = p2[p2.PATNO.isin(ids) & p2.EVENT_ID.isin(events)].copy()
    p2["np2"] = pd.to_numeric(p2.NP2PTOT, errors="coerce").where(lambda x: x.between(0, 52))
    p2["m"] = _month_index(p2.INFODT)
    p2 = p2.sort_values(["PATNO", "EVENT_ID", "np2", "m"], na_position="last") \
           .drop_duplicates(["PATNO", "EVENT_ID"])

    p3_raw = pd.read_csv(files["Part III"], low_memory=False, usecols=lambda c: c in
                         ("PATNO", "EVENT_ID", "INFODT", "NP3TOT", "PDSTATE", "PDTRTMNT", "PAG_NAME"))
    p3_raw = p3_raw[p3_raw.PATNO.isin(ids) & p3_raw.EVENT_ID.isin(events)].copy()
    # Runs up to 2 Dec used ON_PAGES_RUNS; a run on today's main uses ON_PAGES_NOW. Compare with both.
    res = {}
    for label, pages in (("as in runs up to 2 Dec", ON_PAGES_RUNS), ("audited config on main", ON_PAGES_NOW)):
        v_, r_ = recompute(p2, p3_raw, oof, max_visit, pages)
        m_ = (r_.change_raw.isna() & r_.change_pipeline.isna()) | ((r_.change_raw - r_.change_pipeline).abs() < 1e-6)
        res[label] = (v_, r_, m_, pages)
    label = max(res, key=lambda k: int(res[k][2].sum()))       # the page list the pipeline run used
    v, r, match, pages = res[label]
    print(f"  {ok(match.all())} change/yr recomputed from raw CSVs matches the pipeline for "
          f"{int(match.sum())} of {len(r)} patients (best match: ON pages {pages}, {label})")
    print(f"    with an outcome: pipeline {int(r.change_pipeline.notna().sum())}, "
          f"raw recomputation {int(r.change_raw.notna().sum())}")
    print(f"    later visit used (raw): {r.late_event.value_counts().sort_index().to_dict()}")
    if not match.all():
        print(f"    first {n_show} mismatches (investigate these by hand):")
        print(r[~match].head(n_show).to_string(index=False, float_format=lambda x: f"{x:.2f}"))

    # Effect of the 2 Dec config audit (NUPDR3ON added as an ON page)
    a, b = res["as in runs up to 2 Dec"][1].change_raw, res["audited config on main"][1].change_raw
    same = (a.isna() & b.isna()) | ((a - b).abs() < 1e-6)
    cut = np.nanquantile(a, 0.75)
    flips = ((a >= cut) != (b >= cut)) & a.notna() & b.notna()
    print(f"  INFO effect of adding NUPDR3ON as an ON page: change/yr differs for {int((~same).sum())} patients, "
          f"outcome gained/lost for {int((a.notna() != b.notna()).sum())}, rapid label flips for {int(flips.sum())}")

    # 8. Walk-through: the raw rows behind a few patients
    print(f"\n8. Walk-through of {n_walk} patients (raw rows used; Part III rank 0 = OFF/untreated, "
          f"1 = unknown, 2 = ON only -> missing)")
    pick = r[r.change_pipeline.notna()].sample(min(n_walk, int(r.change_pipeline.notna().sum())), random_state=3)
    for _, row in pick.iterrows():
        rows = v[v.PATNO == row.PATNO].sort_values("grid")
        print(f"  PATNO {int(row.PATNO)}: pipeline {row.change_pipeline:.2f}/yr, raw {row.change_raw:.2f}/yr, "
              f"rapid {int(oof.loc[oof.PATNO == row.PATNO, 'rapid'].iloc[0])}")
        for _, x in rows.iterrows():
            date = "" if pd.isna(x.m) else f"{int((x.m - 1) % 12) + 1:02d}/{int((x.m - 1) // 12)}"
            print(f"    {x.EVENT_ID:<4} {date:>8}  Part II {x.np2:>5}  Part III {x.np3:>6} "
                  f"(rank {x['rank']}, {x.n_exams} exam(s))  total {x.total}")


if __name__ == "__main__":
    if len(sys.argv) not in (2, 3):
        raise SystemExit(__doc__)
    out_dir = sys.argv[1]
    oof = main(out_dir)
    data = os.environ.get("PPMI_DATA_DIR")
    if data:
        default_cap = "2026-12-31" if "expanded" in Path(out_dir).name else "2020-12-31"
        raw_check(oof, data, sys.argv[2] if len(sys.argv) == 3 else default_cap)
    else:
        print("\n7-8. skipped: set PPMI_DATA_DIR to recompute the outcome from the raw CSVs")

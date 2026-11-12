"""RQ4: rule-based subtypes (Fereshtehnejad et al. 2017) vs VaDER subtypes, by sex.

    python -m src.pipelines.rq4_rule_based [--data-dir DIR] [--vader PATH] [--out DIR] [--seed S]
                                           [--ties {intermediate,mild}]

Run it in a plain terminal (no AI tools: it reads PPMI data). It needs the RQ1 cohort tables plus
the REM Sleep Behavior Disorder Questionnaire CSV in $PPMI_DATA_DIR. If --vader (default
$PPMI_RESULTS_DIR/rq1/subtypes.csv) exists, the rule-based subtypes are compared with VaDER's.

Questions answered:
  1. How many patients fall in each rule-based subtype, overall and by sex?
  2. Are men over-represented in the most severe subtype (diffuse malignant), as for VaDER-fast?
     Reported as the women-minus-men difference in the share of patients in the severe subtype,
     with a 95% patient-bootstrap interval stratified by sex.
  3. Do the two methods agree (cross-table, adjusted Rand index)?
  4. Does the sex difference depend on the method? Paired bootstrap of
     (rule-based sex difference) - (VaDER sex difference) on the same patients.
  5. Sensitivity: how many patients sit exactly at a cut-off, and the split (and question 2) when a score at
     the cut-off counts as not severe (--ties mild) instead of ruling out "mild" (default), next to the split
     Fereshtehnejad et al. 2017 report for PPMI (223 / 146 / 52 of 421).

Outputs in $PPMI_RESULTS_DIR/rq4:
  summary.json          counts and metrics only (cells below 5 patients are shown as "<5")
  rule_subtypes.csv     one row per PATNO: patient level, never commit or share
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

from src.data import ppmi
from src.data import ppmi_config as C
from src.eval import rule_based as R
from src.eval.bootstrap import bootstrap_gap
from src.paths import data_dir, outside_repo, results_dir

MIN_CELL = 5          # counts below this are not printed or saved in the shareable summary


def small(n):
    return f"<{MIN_CELL}" if 0 < n < MIN_CELL else int(n)


def baseline_rbd(data_folder, subjects):
    """Baseline RBDSQ total per patient (BL visit, else screening)."""
    path = ppmi.find_tables(data_folder, C.RBD_TABLE)["rbd"]
    if path is None:
        raise SystemExit("REM Sleep Behavior Disorder Questionnaire CSV not found in the data folder "
                         f"(pattern {C.RBD_TABLE['rbd']}). Download it from IDA (Non-motor Assessments > "
                         "Sleep Disorder Tests).")
    df = ppmi.read_table(path)
    missing = [c for c in [C.ID, C.EVENT] + C.RBD_CORE_ITEMS if c not in df.columns]
    if missing:
        raise SystemExit(f"RBD questionnaire is missing columns {missing}; fix RBD_* in ppmi_config.py")
    df = df.assign(rbdsq=R.rbdsq_total(df, C.RBD_CORE_ITEMS, C.RBD_NEURO_ITEMS))
    bl = df[df[C.EVENT] == "BL"].dropna(subset=["rbdsq"]).drop_duplicates(C.ID).set_index(C.ID)["rbdsq"]
    sc = df[df[C.EVENT] == C.SCREENING_EVENT].dropna(subset=["rbdsq"]).drop_duplicates(C.ID).set_index(C.ID)["rbdsq"]
    return bl.reindex(subjects).fillna(sc.reindex(subjects)).to_numpy(dtype=float), path.name


def rate_gap(severe, female, n_boot, seed):
    """Women-minus-men difference in the share of patients in the severe subtype."""
    sev = np.asarray(severe, dtype=float)
    out = bootstrap_gap(lambda idx: float(np.mean(sev[idx])), female, n_boot=n_boot, seed=seed)
    out["women_severe_%"] = round(100 * sev[female == 1].mean(), 1)
    out["men_severe_%"] = round(100 * sev[female == 0].mean(), 1)
    out["men_in_severe_%"] = round(100 * (female[sev == 1] == 0).mean(), 1) if sev.sum() else None
    out["men_in_rest_%"] = round(100 * (female[sev == 0] == 0).mean(), 1) if (sev == 0).sum() else None
    return out


def method_difference(sev_a, sev_b, female, n_boot, seed):
    """Paired bootstrap (patients resampled within sex) of gap_a - gap_b, where
    gap = women severe share - men severe share."""
    rng = np.random.default_rng(seed)
    w, m = np.where(female == 1)[0], np.where(female == 0)[0]

    def diff(iw, im):
        return (sev_a[iw].mean() - sev_a[im].mean()) - (sev_b[iw].mean() - sev_b[im].mean())

    est = diff(w, m)
    boots = np.array([diff(rng.choice(w, len(w)), rng.choice(m, len(m))) for _ in range(n_boot)])
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"estimate": float(est), "lower": float(lo), "upper": float(hi),
            "interval_excludes_0": bool(lo > 0 or hi < 0)}


def split_counts(labels, female):
    out = {}
    for name in R.ORDER + [R.UNCLASSIFIED]:
        sel = labels == name
        out[name] = {"all": small(sel.sum()), "women": small((sel & (female == 1)).sum()),
                     "men": small((sel & (female == 0)).sum())}
    return out


def split_percent(labels):
    classified = labels != R.UNCLASSIFIED
    n = int(classified.sum())
    return {name: round(100 * float(np.mean(labels[classified] == name)), 1) if n else None for name in R.ORDER}


def run(data_folder, vader_path=None, n_boot=2000, seed=0, ties="intermediate", log=print):
    log("1. Loading the cohort (Hahnel et al. rules) ...")
    data = ppmi.load(data_folder)
    patients, visits = data["patients"], data["visits"]
    subjects = patients.index.to_numpy()
    female = patients["female"].to_numpy(dtype=float)

    log("2. Baseline scores ...")
    base = ppmi.baseline_features(visits, subjects, ["updrs2", "updrs3", "moca", "scopa"])
    motor = base[:, 0] + base[:, 1]
    moca, scopa = base[:, 2], base[:, 3]
    rbd, rbd_file = baseline_rbd(data_folder, subjects)

    log("3. Rule-based subtypes ...")
    labels, cuts = R.classify(motor, moca, rbd, scopa, ties=ties)
    other_ties = "mild" if ties == "intermediate" else "intermediate"
    labels_other, _ = R.classify(motor, moca, rbd, scopa, cuts=cuts, ties=other_ties)
    classified = labels != R.UNCLASSIFIED
    counts = split_counts(labels, female)

    fc = female[classified]
    sev_rule = (labels[classified] == R.DIFFUSE).astype(float)
    summary = {
        "data_files": {"rbd": rbd_file},
        "n_patients": int(len(subjects)), "n_women": int((female == 1).sum()),
        "n_classified": int(classified.sum()),
        "missing_baseline": {"motor": int(np.isnan(motor).sum()), "moca": int(np.isnan(moca).sum()),
                             "rbdsq": int(np.isnan(rbd).sum()), "scopa": int(np.isnan(scopa).sum())},
        "cutoffs": cuts,
        "ties": ties,
        "subtype_counts": counts,
        "subtype_percent": split_percent(labels),
        "rule_sex": rate_gap(sev_rule, fc, n_boot, seed),
    }
    cl_other = labels_other != R.UNCLASSIFIED
    ref = R.FERESHTEHNEJAD_2017_PPMI
    summary["tie_sensitivity"] = {
        "patients_exactly_at_cutoff": {k: small(v) for k, v in R.at_cutoff(motor, moca, rbd, scopa, cuts).items()},
        "other_rule": other_ties,
        "subtype_counts": split_counts(labels_other, female),
        "subtype_percent": split_percent(labels_other),
        "rule_sex": rate_gap((labels_other[cl_other] == R.DIFFUSE).astype(float), female[cl_other], n_boot, seed),
        "n_patients_changing_subtype": int(np.sum(labels != labels_other)),
        "fereshtehnejad_2017_ppmi": {"counts": ref, "n": sum(ref.values()),
                                     "percent": {k: round(100 * v / sum(ref.values()), 1) for k, v in ref.items()}},
        "note": "Diffuse malignant needs scores ABOVE a cut-off, so the tie rule moves patients only between mild "
                "and intermediate; the diffuse malignant rows (and the sex gap) can change only through "
                "unclassified patients.",
    }

    if vader_path is not None and Path(vader_path).is_file():
        log("4. Comparing with VaDER subtypes ...")
        v = pd.read_csv(vader_path).set_index(C.ID)
        fast = v["fast"].reindex(subjects).to_numpy(dtype=float)
        both = classified & ~np.isnan(fast)
        lab, fst, fb = labels[both], fast[both].astype(int), female[both]
        table = pd.crosstab(pd.Categorical(lab, R.ORDER), pd.Series(fst).map({0: "vader_slow", 1: "vader_fast"}))
        sev_r, sev_v = (lab == R.DIFFUSE).astype(float), fst.astype(float)
        summary["comparison"] = {
            "vader_file": Path(vader_path).name,
            "n_both": int(both.sum()),
            "crosstab": {r: {c: small(table.loc[r, c]) if c in table.columns else 0
                             for c in ["vader_slow", "vader_fast"]} for r in R.ORDER},
            "ari_3_vs_2": float(adjusted_rand_score(lab, fst)),
            "diffuse_malignant_that_are_fast_%": round(100 * fst[lab == R.DIFFUSE].mean(), 1)
            if (lab == R.DIFFUSE).any() else None,
            "fast_that_are_diffuse_malignant_%": round(100 * (lab[fst == 1] == R.DIFFUSE).mean(), 1)
            if fst.any() else None,
            "rule_sex_same_patients": rate_gap(sev_r, fb, n_boot, seed),
            "vader_sex_same_patients": rate_gap(sev_v, fb, n_boot, seed),
            "rule_minus_vader_sex_gap": method_difference(sev_r, sev_v, fb, n_boot, seed),
        }
    else:
        log(f"4. No VaDER subtypes at {vader_path}: skipping the comparison.")

    rows = pd.DataFrame({C.ID: subjects, "female": female, "motor": motor, "moca": moca,
                         "rbdsq": rbd, "scopa": scopa, "rule_subtype": labels,
                         f"rule_subtype_ties_{other_ties}": labels_other})
    return summary, rows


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
    ap.add_argument("--data-dir", default=None, help="default: $PPMI_DATA_DIR, else ~/PPMI/data")
    ap.add_argument("--vader", default=None, help="RQ1 subtypes.csv (default: $PPMI_RESULTS_DIR/rq1/subtypes.csv)")
    ap.add_argument("--out", default=None, help="default: $PPMI_RESULTS_DIR/rq4")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ties", choices=list(R.TIES), default="intermediate",
                    help="a score exactly at its cut-off: rules out mild (default) or counts as not severe")
    args = ap.parse_args()

    folder = data_dir(args.data_dir)
    out = results_dir(args.out, "rq4")
    out.mkdir(parents=True, exist_ok=True)
    vader = args.vader or os.path.join(os.environ.get("PPMI_RESULTS_DIR") or "~/PPMI/results", "rq1", "subtypes.csv")
    vader = outside_repo(vader, "VaDER subtypes file")

    summary, rows = run(folder, vader, n_boot=args.n_boot, seed=args.seed, ties=args.ties)
    (out / "summary.json").write_text(json.dumps(_jsonable(summary), indent=2, allow_nan=False))
    rows.to_csv(out / "rule_subtypes.csv", index=False)

    print("\nRule-based subtypes (counts below 5 shown as <5):")
    for name, c in summary["subtype_counts"].items():
        print(f"  {name:24s} all {str(c['all']):>4}   women {str(c['women']):>4}   men {str(c['men']):>4}")
    g = summary["rule_sex"]
    print(f"\nDiffuse malignant: women {g['women_severe_%']}%, men {g['men_severe_%']}% "
          f"(women - men {g['estimate']:+.3f} [{g['lower']:+.3f}, {g['upper']:+.3f}])")
    t = summary["tie_sensitivity"]
    print(f"\nSplit (% of classified): ours ({summary['ties']}) {summary['subtype_percent']}; "
          f"ties -> {t['other_rule']} {t['subtype_percent']}; Fereshtehnejad 2017 {t['fereshtehnejad_2017_ppmi']['percent']}")
    print(f"Patients exactly at a cut-off: {t['patients_exactly_at_cutoff']}; "
          f"{t['n_patients_changing_subtype']} patients change subtype under the other tie rule")
    if "comparison" in summary:
        cmp_ = summary["comparison"]
        print(f"\nVaDER comparison on {cmp_['n_both']} patients: ARI {cmp_['ari_3_vs_2']:.3f}")
        for r, cells in cmp_["crosstab"].items():
            print(f"  {r:24s} slow {str(cells['vader_slow']):>4}   fast {str(cells['vader_fast']):>4}")
        v, d = cmp_["vader_sex_same_patients"], cmp_["rule_minus_vader_sex_gap"]
        print(f"VaDER fast: women {v['women_severe_%']}%, men {v['men_severe_%']}% "
              f"(women - men {v['estimate']:+.3f} [{v['lower']:+.3f}, {v['upper']:+.3f}])")
        print(f"Rule minus VaDER sex gap: {d['estimate']:+.3f} [{d['lower']:+.3f}, {d['upper']:+.3f}]")
    print(f"\nwrote {out}/summary.json and rule_subtypes.csv (patient level: do not commit or share)")


if __name__ == "__main__":
    main()

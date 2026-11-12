"""Stability of the subtypes over PATIENT BOOTSTRAP RESAMPLES, by sex (proposal, "Reliability").

    python -m src.pipelines.stability_bootstrap [--rq1 DIR] [--n-boot 200] [--k K] [--seed 1] [--quick] [--out DIR]

Run it in a plain terminal (no AI tools): it reads patient-level RQ1 outputs. Needs a finished RQ1 run folder
(default $PPMI_RESULTS_DIR/rq1) with ltjmm.npz and subtypes.csv; no PPMI tables and no new LTJMM fit.

RQ1 measured stability over VaDER random seeds only (the same 402 patients every time). The proposal also
promised stability over patient bootstrap resamples "on the LTJMM-aligned data". Here:
  1. the VaDER input X is rebuilt from the cached LTJMM fit, exactly as in RQ1;
  2. --n-boot times: patients are resampled with replacement within each sex, VaDER is fitted on the resample
     (K and hyperparameters of the RQ1 run, Hahnel's training settings), and EVERY patient is labelled by it;
  3. each run's clusters are ordered by mean progression rate, so the last one is "fast" (the proposal's
     matching rule), and compared with the RQ1 consensus labels.
Per patient: "all" = share of runs that give the RQ1 subtype; "oob" = the same over the runs whose resample did
not contain the patient (a model that never saw them; about 37 % of runs). Women-minus-men gaps of the mean
stability get the usual 2,000-resample interval and the +/-0.10 verdict. The runs also show how much the fast
fraction and its sex difference move when the patients change (RQ1's "more men in fast").

Outputs in OUT (default $PPMI_RESULTS_DIR/stability_bootstrap_<rq1 folder name>):
  summary.json             aggregate only
  runs.csv                 one row per bootstrap run: fast fraction overall / women / men, ARI vs RQ1 (aggregate)
  patient_stability.csv    PATNO, female, RQ1 subtype, stability (all, oob): PATIENT-LEVEL, never commit or share
  run.log
Run time: about 2-4 s per VaDER fit, so 200 runs take about 10 minutes.
"""
import argparse
import json

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

from src.data import ppmi_config as C
from src.eval.bootstrap import gap_with_verdict
from src.eval.labels import progression_rate
from src.eval.stability import bootstrap_label_runs, bootstrap_stability, per_patient_stability
from src.model import tuning, vader
from src.paths import results_dir
from src.pipelines import common
from src.pipelines import rq1_reproduce as rq1

STABLE_AT = 0.9          # a patient is "stable" if at least this share of runs agrees with RQ1


def vader_params(folder, k):
    """VaDER hyperparameters the RQ1 run used for this K (summary.json), else Hahnel's published PPMI values."""
    f = folder / "summary.json"
    if f.is_file():
        hp = json.loads(f.read_text()).get("vader_hyperparameters", {}).get(str(k))
        if hp:
            return dict(hp), "the RQ1 run's summary.json"
    return dict(tuning.HAHNEL_PPMI_PARAMS), "Hahnel et al.'s published PPMI values"


def by_sex_summary(values, female, seed, n_boot=2000):
    """Mean overall / women / men and the women-minus-men gap with its verdict (NaN patients ignored)."""
    v = np.asarray(values, dtype=float)
    w = np.asarray(female) == 1
    return {"all": float(np.nanmean(v)), "women": float(np.nanmean(v[w])), "men": float(np.nanmean(v[~w])),
            "gap_women_minus_men": gap_with_verdict(lambda i: float(np.nanmean(v[i])), female, seed=seed,
                                                    n_boot=n_boot)}


def run_metrics(labels, reference, female, k):
    """Per successful run: fast fraction overall / women / men and the ARI against the reference labels."""
    w = np.asarray(female) == 1
    rows = []
    for b, lab in enumerate(labels):
        if (lab < 0).any():
            rows.append({"run": b, "ok": False})
            continue
        fast = lab == k - 1
        rows.append({"run": b, "ok": True, "fast_fraction": float(fast.mean()),
                     "fast_fraction_women": float(fast[w].mean()), "fast_fraction_men": float(fast[~w].mean()),
                     "ari_vs_rq1": float(adjusted_rand_score(reference, lab))})
    return pd.DataFrame(rows)


def interval(x):
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    if not len(x):
        return None
    return {"mean": float(x.mean()), "sd": float(x.std(ddof=1)) if len(x) > 1 else None,
            "p2.5": float(np.percentile(x, 2.5)), "p97.5": float(np.percentile(x, 97.5))}


def analyse(d, n_boot, seed=1, k=None, params=None, fit_kw=None, n_gap_boot=2000, log=print):
    """Bootstrap stability on the RQ1 data `d` (common.load_rq1). Returns (summary dict, patient table, runs table)."""
    X, M, female = d["X"], d["M"], d["female"]
    k = int(k or d["k"])
    ref = d["subtype"]
    if k != d["k"]:
        raise SystemExit(f"--k {k} differs from the RQ1 run's K = {d['k']}: the labels would not be comparable")
    params = dict(params or tuning.HAHNEL_PPMI_PARAMS)
    fit_kw = dict(fit_kw or rq1.LIGHT["vader"])

    def fit_predict(Xa, Ma, kk, s):
        model = vader.fit(Xa, Ma, n_clusters=kk, seed=s, **params, **fit_kw)
        return lambda Xb, Mb: vader.predict(model, Xb, Mb)[0]

    rate = progression_rate(X, M)
    log(f"  {n_boot} bootstrap runs, K = {k}, {len(X)} patients ({int(female.sum())} women)")
    labels, in_bag, notes = bootstrap_label_runs(X, M, k, fit_predict, n_boot, rate, strata=female, seed=seed)
    st = bootstrap_stability(ref, labels, in_bag)
    if st["n_runs"] == 0:
        raise RuntimeError("every bootstrap run failed")
    ok_runs = [lab for lab in labels if (lab >= 0).all()]
    matched = per_patient_stability(ref, ok_runs)        # Hungarian matching instead of progression order
    runs = run_metrics(labels, ref, female, k)
    good = runs[runs["ok"]]
    gap_runs = good["fast_fraction_women"] - good["fast_fraction_men"]
    w = female == 1
    summary = {
        "n_patients": int(len(X)), "n_women": int(w.sum()), "k": k,
        "n_boot": int(n_boot), "n_runs_ok": st["n_runs"], "failures": notes[:20], "n_failures": len(notes),
        "oob_runs_per_patient": {"median": float(np.median(st["n_oob"])), "min": int(st["n_oob"].min())},
        "stability_all_runs": by_sex_summary(st["all"], female, seed, n_gap_boot),
        "stability_out_of_bag": by_sex_summary(st["oob"], female, seed, n_gap_boot),
        "stability_hungarian_matching": float(np.nanmean(matched)),
        "share_stable": {"threshold": STABLE_AT,
                         "all": float(np.mean(st["all"] >= STABLE_AT)),
                         "women": float(np.mean(st["all"][w] >= STABLE_AT)),
                         "men": float(np.mean(st["all"][~w] >= STABLE_AT))},
        "ari_vs_rq1": interval(good["ari_vs_rq1"]),
        "fast_fraction": {"rq1": {"all": float((ref == k - 1).mean()), "women": float((ref[w] == k - 1).mean()),
                                  "men": float((ref[~w] == k - 1).mean())},
                          "runs_all": interval(good["fast_fraction"]),
                          "runs_women": interval(good["fast_fraction_women"]),
                          "runs_men": interval(good["fast_fraction_men"]),
                          "runs_women_minus_men": interval(gap_runs),
                          "share_of_runs_men_higher": float(np.mean(gap_runs < 0)) if len(gap_runs) else None},
        "note": "Stability over patient bootstrap resamples of the LTJMM-aligned data (the LTJMM fit is not redone). "
                "'all' counts every run; 'out_of_bag' only runs whose resample left the patient out. Each run is a "
                "single VaDER fit compared with the RQ1 20-run consensus, as in RQ1's seed stability.",
    }
    patients = pd.DataFrame({C.ID: d["subjects"], "female": female, "rq1_subtype": ref,
                             "stability_all": st["all"], "stability_oob": st["oob"], "n_oob_runs": st["n_oob"]})
    return summary, patients, runs


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rq1", default=None, help="RQ1 run folder (default $PPMI_RESULTS_DIR/rq1)")
    ap.add_argument("--n-boot", type=int, default=200)
    ap.add_argument("--k", type=int, default=None, help="must equal the RQ1 run's K (default: read from it)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--quick", action="store_true", help="5 runs with tiny VaDER training (crash check)")
    ap.add_argument("--out", default=None)
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    folder = common.rq1_dir(args.rq1)
    name = f"stability_bootstrap_{folder.name}" + ("_quick" if args.quick else "")
    out = results_dir(args.out, name)
    out.mkdir(parents=True, exist_ok=True)
    log = common.make_logger(out, vars(args))
    log(f"1. Loading the RQ1 run {folder} ...")
    d = common.load_rq1(folder)
    k = args.k or d["k"]
    params, source = vader_params(folder, k)
    fit_kw = rq1.QUICK["vader"] if args.quick else rq1.LIGHT["vader"]
    n_boot = 5 if args.quick else args.n_boot
    log(f"  VaDER hyperparameters {params} (from {source}); training settings {fit_kw}")
    log("2. Bootstrap runs ...")
    summary, patients, runs = analyse(d, n_boot, seed=args.seed, k=k, params=params, fit_kw=fit_kw,
                                      n_gap_boot=200 if args.quick else 2000, log=log)
    summary["settings"] = {"rq1_folder": folder.name, "vader_params": params, "vader_params_source": source,
                           "vader_training": fit_kw, "seed": args.seed, "quick": args.quick}
    summary["ltjmm_diagnostics"] = d["ltjmm_diagnostics"]
    common.write_json(out / "summary.json", summary)
    runs.to_csv(out / "runs.csv", index=False)
    patients.to_csv(out / "patient_stability.csv", index=False)

    log("\nStability over patient bootstrap resamples (women - men, verdict against +/-0.10)")
    for key in ("stability_all_runs", "stability_out_of_bag"):
        s = summary[key]
        g = s["gap_women_minus_men"]
        log(f"  {key:<22} all {s['all']:.3f}  women {s['women']:.3f}  men {s['men']:.3f}  "
            f"gap {g['estimate']:+.3f} [{g['lower']:+.3f}, {g['upper']:+.3f}] {g['verdict']}")
    ff = summary["fast_fraction"]
    log(f"  runs OK {summary['n_runs_ok']}/{n_boot}; ARI vs RQ1 {summary['ari_vs_rq1']['mean']:.3f}; fast fraction "
        f"{ff['runs_all']['mean']:.3f} [{ff['runs_all']['p2.5']:.3f}, {ff['runs_all']['p97.5']:.3f}] (RQ1 {ff['rq1']['all']:.3f})")
    g = ff["runs_women_minus_men"]
    log(f"  fast fraction women - men over runs {g['mean']:+.3f} [{g['p2.5']:+.3f}, {g['p97.5']:+.3f}]; "
        f"men higher in {100 * ff['share_of_runs_men_higher']:.0f} % of runs")
    log(f"wrote {out}/summary.json, runs.csv (aggregate) and patient_stability.csv (patient level: do not share)")
    return summary


if __name__ == "__main__":
    main()

"""SexVaDER (stretch goal): does conditioning VaDER on sex, or sex-balanced training, make subtypes more reliable
for women and men?

    python -m src.pipelines.sexvader [--rq1 DIR] [--out DIR] [--data-dir DIR] [--variants LIST]
                                     [--n-runs 20] [--cv-repeats 20] [--seed 1] [--quick]

Run it in a plain terminal (no AI tools): it reads the PATIENT-LEVEL outputs of a finished RQ1 run (--rq1,
default $PPMI_RESULTS_DIR/rq1: ltjmm.npz and subtypes.csv) and, only when --data-dir DIR is given, the PPMI
tables for the baseline predictors (pass --data-dir "$PPMI_DATA_DIR").

Variants, all on the same VaDER input X (rebuilt from the cached LTJMM fit), the same K (the RQ1 K), Hahnel's
published PPMI settings and the same seeds as rq1_reproduce's final runs:
  plain              VaDER as in RQ1 (its consensus should reproduce the RQ1 labels: ARI vs RQ1 near 1)
  plain_balanced     plain, trained with sex-balanced sampling (women and men equally likely in each epoch)
  sexvader           sex as an extra input of encoder and decoder (conditional VAE, Sohn et al. 2015)
  sexvader_balanced  both
The proposal's question is NOT whether the latent space becomes sex-invariant (LTJMM already adjusts for sex),
only whether these variants make subtypes more reliable for men and women.

Per variant: --n-runs fits + complete-linkage consensus; "fast" = the cluster with the fastest mean progression.
Reported: subtype sizes and fast share by sex (women minus men, patient bootstrap), seed stability by sex with the
pre-set +/-0.10 verdict, pairwise ARI between runs, ARI and agreement with the RQ1 consensus labels, the subtype
trajectories (fast minus slow per outcome), and with --data-dir the baseline (and baseline + year-1) prediction of
the variant's own fast subtype by nested-CV logistic regression, overall and by sex with the verdict (as in RQ1).

Outputs in OUT (default $PPMI_RESULTS_DIR/sexvader): summary.json and run.log, aggregate only. No labels, model
weights or samples are written.
"""
import argparse

import numpy as np
from sklearn.metrics import adjusted_rand_score

from src.data import ppmi
from src.eval.bootstrap import bootstrap_gap, gap_with_verdict
from src.eval.consensus import consensus_labels
from src.eval.labels import order_by_progression, progression_rate
from src.eval.stability import pairwise_ari, per_patient_stability
from src.model import tuning, vader
from src.paths import data_dir, results_dir
from src.pipelines import common
from src.pipelines import rq1_reproduce as rq1

VARIANTS = {
    "plain": dict(cond=False, balance_sex=False),
    "plain_balanced": dict(cond=False, balance_sex=True),
    "sexvader": dict(cond=True, balance_sex=False),
    "sexvader_balanced": dict(cond=True, balance_sex=True),
}


def fit_runs(X, M, female, k, variant, n_runs, seed, params, fit_kw):
    """n_runs labelings of all patients (runs that leave a cluster empty or fail are skipped, as in RQ1).

    Seeds are rq1_reproduce's final-run seeds (seed + 10_000 + attempt), so `plain` repeats RQ1's final runs."""
    v = VARIANTS[variant]
    sex_fit = female if (v["cond"] or v["balance_sex"]) else None
    sex_pred = female if v["cond"] else None
    runs, attempt = [], 0
    while len(runs) < n_runs and attempt < 3 * n_runs:
        s = seed + 10_000 + attempt
        attempt += 1
        try:
            model = vader.fit(X, M, sex=sex_fit, n_clusters=k, seed=s, **v, **params, **fit_kw)
            lab = vader.predict(model, X, M, sex=sex_pred)[0]
        except (FloatingPointError, ValueError, RuntimeError):
            continue
        if len(np.unique(lab)) == k:
            runs.append(lab)
    return runs, attempt


def describe(labels, runs, female, k, X, outcomes, rq1_subtype, seed):
    """Aggregate description of one variant's consensus subtypes."""
    w = female == 1
    fast = (labels == k - 1).astype(int)
    stab = per_patient_stability(labels, runs)
    ari = pairwise_ari(runs) if len(runs) > 1 else (float("nan"), float("nan"))
    names = ["slow", "fast"] if k == 2 else [f"subtype_{c}" for c in range(k - 1)] + ["fastest"]
    fast_gap = bootstrap_gap(lambda i: float(np.mean(fast[i])), female, seed=seed)
    traj = rq1.subtype_trajectories(X, fast, outcomes)
    return {
        "subtype_counts": {names[c]: {"all": common.small((labels == c).sum()),
                                      "women": common.small(((labels == c) & w).sum()),
                                      "men": common.small(((labels == c) & ~w).sum())} for c in range(k)},
        "fast_fraction": {"all": float(fast.mean()), "women": float(fast[w].mean()), "men": float(fast[~w].mean())},
        "fast_share_women_minus_men": fast_gap,
        "male_pct": {"fast": float(100 * np.mean(~w[fast == 1])) if fast.any() else None,
                     "rest": float(100 * np.mean(~w[fast == 0])) if (fast == 0).any() else None},
        "seed_stability": {
            "ari_mean": ari[0], "ari_sd": ari[1],
            "per_patient_mean": {"all": float(np.mean(stab)), "women": float(np.mean(stab[w])),
                                 "men": float(np.mean(stab[~w]))},
            "gap_women_minus_men": gap_with_verdict(lambda i: float(np.mean(stab[i])), female, seed=seed),
        },
        "vs_rq1": {"ari": float(adjusted_rand_score(rq1_subtype, labels)),
                   "fast_agreement": float(np.mean(fast == (rq1_subtype == k - 1)))},
        "subtype_trajectories": traj,
    }, fast


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rq1", default=None, help="finished RQ1 run folder (default: $PPMI_RESULTS_DIR/rq1)")
    ap.add_argument("--out", default=None, help="default: $PPMI_RESULTS_DIR/sexvader")
    ap.add_argument("--data-dir", default=None,
                    help="PPMI data folder; given -> also predict each variant's fast subtype from baseline visits")
    ap.add_argument("--variants", default=",".join(VARIANTS), help=f"comma list from {', '.join(VARIANTS)}")
    ap.add_argument("--n-runs", type=int, default=20, help="VaDER runs per variant (RQ1: 20)")
    ap.add_argument("--cv-repeats", type=int, default=20, help="outer and inner CV repeats (RQ1: 20)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--quick", action="store_true", help="tiny settings to check that everything runs")
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    variants = [v.strip() for v in args.variants.split(",") if v.strip()]
    bad = [v for v in variants if v not in VARIANTS]
    if bad or not variants:
        raise SystemExit(f"unknown variants {bad}; choose from {', '.join(VARIANTS)}")
    n_runs = 3 if args.quick else args.n_runs
    cv_repeats = 2 if args.quick else args.cv_repeats
    if n_runs < 1 or cv_repeats < 1:
        raise SystemExit("--n-runs and --cv-repeats must be at least 1")
    folder = common.rq1_dir(args.rq1)
    out = results_dir(args.out, "sexvader_quick" if args.quick else "sexvader")
    out.mkdir(parents=True, exist_ok=True)
    log = common.make_logger(out, vars(args))

    log(f"1. Loading the RQ1 run in {folder} ...")
    d = common.load_rq1(folder)
    X, M, female, k, subjects = d["X"], d["M"], d["female"], d["k"], d["subjects"]
    log(f"  X {X.shape}, K = {k}, {int(female.sum())} women")
    feats = None
    if args.data_dir is not None:
        log("  loading the PPMI tables for the baseline predictors ...")
        data = ppmi.load(data_dir(args.data_dir))
        missing = [p for p in subjects if p not in data["patients"].index]
        if missing:
            raise SystemExit(f"{len(missing)} RQ1 patients are not in the cohort built from {args.data_dir}: "
                             "the RQ1 run and the data folder do not match")
        visits = data["visits"]
        feats = {"baseline": ppmi.baseline_features(visits, subjects),
                 "followup": ppmi.followup_features(visits, subjects)}

    params = dict(tuning.HAHNEL_PPMI_PARAMS)
    fit_kw = dict((rq1.QUICK if args.quick else rq1.LIGHT)["vader"])
    rate = progression_rate(X, M)
    results, table = {}, []
    for i, name in enumerate(variants):
        log(f"2.{i + 1} {name}: {n_runs} runs + consensus ...")
        runs, attempts = fit_runs(X, M, female, k, name, n_runs, args.seed, params, fit_kw)
        if not runs:
            log(f"  {name}: no run used all {k} clusters; skipped")
            results[name] = {"skipped": f"no run used all {k} clusters", "n_run_attempts": attempts}
            continue
        labels = order_by_progression(consensus_labels(runs, k, method="complete"), rate)
        res, fast = describe(labels, runs, female, k, X, d["outcomes"], d["subtype"], args.seed)
        res = {"settings": VARIANTS[name], "n_runs_used": len(runs), "n_run_attempts": attempts, **res}
        if feats is not None and len(np.unique(fast)) == 2:
            res["prediction"] = {}
            for fs, F in feats.items():
                log(f"  {name}: predicting the fast subtype from {fs} features")
                p = rq1.predict_subtype(F, fast, female, {"cv_repeats": cv_repeats}, seed=args.seed, log=log)
                res["prediction"][fs] = {m: {kk: v for kk, v in r.items() if kk != "oof_prob"} for m, r in p.items()}
        results[name] = res
        st = res["seed_stability"]
        row = {"variant": name, "fast_women": res["fast_fraction"]["women"], "fast_men": res["fast_fraction"]["men"],
               "stability_gap": st["gap_women_minus_men"]["estimate"],
               "stability_verdict": st["gap_women_minus_men"]["verdict"], "ari_runs": st["ari_mean"],
               "ari_vs_rq1": res["vs_rq1"]["ari"]}
        for fs in ("baseline", "followup"):
            lg = res.get("prediction", {}).get(fs, {}).get("logistic")
            if lg:
                row[f"auc_{fs}_women"], row[f"auc_{fs}_men"] = lg["auc_women"], lg["auc_men"]
                row[f"auc_{fs}_verdict"] = lg["gap_women_minus_men"]["verdict"]
        table.append(row)
        log(f"  {name}: fast {res['fast_fraction']['all']:.3f} (women {row['fast_women']:.3f}, men "
            f"{row['fast_men']:.3f}); stability gap {row['stability_gap']:+.3f} ({row['stability_verdict']}); "
            f"ARI runs {row['ari_runs']:.3f}; ARI vs RQ1 {row['ari_vs_rq1']:.3f}")

    summary = {"settings": {"flags": vars(args), "n_runs": n_runs, "cv_repeats": cv_repeats,
                            "vader_params": params, "vader_fit": fit_kw, "rq1_folder": folder.name},
               "n_patients": int(len(subjects)), "n_women": int(female.sum()), "k": k,
               "variants": results, "comparison": table,
               "notes": ["women minus men throughout; verdicts use the pre-set +/-0.10 margin on 2,000 patient "
                         "bootstrap resamples stratified by sex",
                         "auc_women / auc_men are pooled out-of-fold AUCs for predicting the variant's OWN fast "
                         "subtype (a reproduction-type metric, not prognosis)"]}
    common.write_json(out / "summary.json", summary)
    log("\nvariant              fast W / M      stability gap        ARI runs  ARI vs RQ1  baseline AUC W / M")
    for r in table:
        auc = (f"{r['auc_baseline_women']:.3f} / {r['auc_baseline_men']:.3f} ({r['auc_baseline_verdict']})"
               if "auc_baseline_women" in r else "-")
        log(f"{r['variant']:<20} {r['fast_women']:.3f} / {r['fast_men']:.3f}   {r['stability_gap']:+.3f} "
            f"{r['stability_verdict']:<13} {r['ari_runs']:.3f}     {r['ari_vs_rq1']:.3f}       {auc}")
    log(f"wrote {out}/summary.json (aggregate only)")
    return summary


if __name__ == "__main__":
    main()

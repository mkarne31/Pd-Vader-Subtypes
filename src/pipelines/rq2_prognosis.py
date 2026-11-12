"""RQ2: leakage-free prognosis test of the fast/slow progression subtypes (Hahnel et al. 2024 on PPMI).

    python -m src.pipelines.rq2_prognosis [--folds 5] [--ltjmm {light,fast,hahnel}] [--parallel N] [--quick]
                                          [--refit-ltjmm] [--rq1-subtypes PATH] [--seed 1]
                                          [--data-dir DIR] [--out DIR]
    python -m src.pipelines.rq2_prognosis --rescore [--out DIR]     # re-score a finished run in seconds

Run this in your own terminal, not through an AI tool (PPMI Data Use Agreement). Data come from
$PPMI_DATA_DIR, results go to $PPMI_RESULTS_DIR/<rq2|rq2_quick>; both must be OUTSIDE the repo (src/paths.py).

What it tests. RQ1's full-cohort AUC is a reproduction metric, not a prognosis test: every patient's subtype
was built from his or her own later visits. RQ2 asks the question the proposal promised: in HELD-OUT patients,
does a subtype probability predicted from EARLY visits only forecast their REAL later decline?

Why it is leakage-free.
  * Outcome: the annualised change of UPDRS II + III from baseline to the latest visit 24-48 months after
    baseline (ppmi.later_decline), in raw units, no model. "Rapid" = top quartile of that change. The SCORING
    label uses the cohort-wide cut-off (a definition on raw data). The direct model's TRAINING labels use the
    cut-off of the training patients only, so no held-out outcome enters training (since 12 Nov 2026; run 8 used
    the cohort-wide cut-off for training too, a negligible difference). Each fold's cut-off is in summary.json.
  * Folds: StratifiedKFold over ALL cohort patients, stratified by sex. In each fold, LTJMM and VaDER (K = 2,
    Hahnel's published settings, 20 runs + consensus) are fitted on the TRAINING patients only. Held-out
    patients never enter LTJMM or VaDER (asserted).
  * Classifiers (logistic regression, Hahnel's C grid) are trained on training patients only and see only
    baseline (or baseline + 12-month) features of the held-out patients. Two approaches are compared:
    "subtype mediated" (predict the training patients' fast subtype, p_fast) and "direct" (predict the
    rapid label itself from the same features, p_rapid_direct; trained on training patients with an outcome).
  * Out-of-fold probabilities are pooled and scored against the held-out patients' rapid label.

Scores per probability: AUC overall / women / men, women-minus-men gap with bootstrap verdict, enrichment
(share of rapid progressors among the 30 % of patients with the highest probability vs the base rate), and
per-fold AUC mean +/- sd.

Paired tests and calibration ("paired_tests", "calibration", "risk_by_predicted_subtype" in summary.json):
  * subtype-mediated vs direct, and baseline + year 1 vs baseline, on the SAME held-out patients: DeLong test of
    the AUC difference, and a 2,000-resample patient-bootstrap interval stratified by sex; also within women and
    within men (DeLong).
  * calibration of the direct probabilities against the rapid label (Brier, calibration intercept and slope,
    mean predicted vs observed, quintile table), overall and by sex. The classifiers use balanced class weights,
    which shifts every probability towards 0.5, so expect a negative intercept; the slope is the informative part.
  * P(fast subtype) predicts a different target, so its "calibration" against rapid decline is not meaningful;
    instead: the rapid rate among patients predicted fast (p >= 0.5) vs slow, and their ratio.
--rescore recomputes these from OUT/oof_predictions.csv and adds them to OUT/summary.json (no LTJMM, no VaDER).

--parallel N runs up to N fold LTJMM fits at once (each uses 4 cores). Folds whose cached fit is still valid
are skipped. Run time: a light LTJMM fit takes about 67 min on the author's laptop (--ltjmm fast: about 25 min), so 5 folds take about
5.5 h in series and about 3.5 h with --parallel 2. VaDER and the classifiers add a few minutes per fold.

Outputs in OUT/ (outside the repo):
  summary.json         aggregates only: settings, cohort, outcome counts, per-fold diagnostics, pooled metrics
  run.log              the printed log
  oof_predictions.csv  PATNO, fold, female, change_per_year, rapid, four probabilities. PATIENT-LEVEL: never commit
  fold<f>/ltjmm.npz    cached LTJMM fit of fold f (patient level, never commit)
  fold<f>/stan_csv/    Stan's raw draws (patient level, never share)
"""
import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score
from sklearn.model_selection import StratifiedKFold

from src.data import ppmi
from src.data import ppmi_config as C
from src.eval.baseline_prediction import HAHNEL_CS, make_classifier
from src.eval.bootstrap import gap_with_verdict
from src.eval.compare import calibration_summary, delong_paired, paired_auc_gap, risk_by_class
from src.eval.crossfit import rapid_progression
from src.eval.metrics import auc
from src.ltjmm import ltjmm
from src.paths import data_dir, results_dir
from src.pipelines import rq1_reproduce as rq1

QUICK_MCMC = dict(chains=2, iter_warmup=200, iter_sampling=200, thin=1)
FAST_MCMC = dict(chains=4, iter_warmup=1000, iter_sampling=1000, thin=4)     # about 25 min per fit
PROBS = ("p_fast_baseline", "p_fast_followup", "p_rapid_direct_baseline", "p_rapid_direct_followup")
TOP_SHARE = 0.30
# (first, second): AUC(first) - AUC(second) on the same held-out patients
PAIRS = (("p_fast_baseline", "p_rapid_direct_baseline"), ("p_fast_followup", "p_rapid_direct_followup"),
         ("p_fast_followup", "p_fast_baseline"), ("p_rapid_direct_followup", "p_rapid_direct_baseline"))


def _fit_worker(long, patients, mcmc, seed, output_dir, cache):
    """Module level (macOS spawn): fit LTJMM on the given patients, save to `cache`, return the path."""
    res = ltjmm.fit(long, patients, seed=seed, output_dir=str(output_dir), **mcmc)
    res.save(cache)
    return str(cache)


def _fit_classifier(F, y, inner_repeats, seed):
    """Logistic regression (Hahnel's C grid); inner CV folds are capped by the minority class size."""
    y = np.asarray(y).astype(int)
    if len(np.unique(y)) < 2:
        raise ValueError("a classifier needs both classes in its training patients")
    n_splits = int(max(2, min(5, np.bincount(y).min())))
    return make_classifier(HAHNEL_CS, n_splits=n_splits, n_repeats=inner_repeats, seed=seed,
                           solver="liblinear").fit(F, y)


def enrichment(rapid, p, share=TOP_SHARE):
    """Share of rapid progressors among the `share` of patients with the highest probability, and the base rate."""
    rapid, p = np.asarray(rapid, dtype=float), np.asarray(p, dtype=float)
    n_top = int(np.ceil(share * len(rapid)))
    top = np.argsort(-p, kind="stable")[:n_top]
    return {"top_share": share, "n_top": n_top, "rapid_share_in_top": float(rapid[top].mean()),
            "base_rate": float(rapid.mean())}


def ari_vs_rq1(rq1_labels, subjects, labels):
    """Adjusted Rand index between `labels` (aligned with `subjects`) and the RQ1 labels (Series by PATNO)."""
    s = pd.Series(np.asarray(labels), index=np.asarray(subjects))
    common = s.index.intersection(rq1_labels.index)
    if len(common) < 2:
        return {"n_common": int(len(common)), "ari": None}
    return {"n_common": int(len(common)),
            "ari": float(adjusted_rand_score(rq1_labels.loc[common].to_numpy(), s.loc[common].to_numpy()))}


def pooled_metrics(rapid, female, probs, seed=1):
    """Pooled out-of-fold scores of each probability on the scored patients (rapid is 0/1, no NaN)."""
    rapid, female = np.asarray(rapid, dtype=float), np.asarray(female)
    w = female == 1
    out = {}
    for name, p in probs.items():
        out[name] = {
            "auc_overall": auc(rapid, p), "auc_women": auc(rapid[w], p[w]), "auc_men": auc(rapid[~w], p[~w]),
            "gap_women_minus_men": gap_with_verdict(lambda i, p=p: auc(rapid[i], p[i]), female, seed=seed),
            "enrichment": enrichment(rapid, p),
        }
    return out


def extra_metrics(rapid, female, probs, seed=1, n_boot=2000):
    """Paired AUC comparisons, calibration of the direct probabilities, and the rapid rate by predicted subtype,
    on the scored patients (rapid is 0/1 without NaN). Aggregate numbers only."""
    rapid, female = np.asarray(rapid, dtype=float), np.asarray(female).astype(int)
    probs = {n: np.asarray(p, dtype=float) for n, p in probs.items()}
    w = female == 1
    groups = {"all": np.ones(len(rapid), dtype=bool), "women": w, "men": ~w}
    paired = {}
    for a, b in PAIRS:
        if a not in probs or b not in probs:
            continue
        paired[f"{a}_minus_{b}"] = {
            "delong": delong_paired(rapid, probs[a], probs[b]),
            "bootstrap": paired_auc_gap(rapid, probs[a], probs[b], strata=female, n_boot=n_boot, seed=seed),
            "delong_women": delong_paired(rapid[w], probs[a][w], probs[b][w]),
            "delong_men": delong_paired(rapid[~w], probs[a][~w], probs[b][~w]),
        }
    calib = {n: {g: calibration_summary(rapid[m], probs[n][m]) for g, m in groups.items()}
             for n in probs if n.startswith("p_rapid_direct")}
    risk = {n: {g: risk_by_class(rapid[m], probs[n][m]) for g, m in groups.items()}
            for n in probs if n.startswith("p_fast")}
    return {"paired_tests": paired, "calibration": calib, "risk_by_predicted_subtype": risk,
            "calibration_note": "Classifiers use balanced class weights, so probabilities are shifted towards 0.5 "
                                "and the calibration intercept is expected to be negative; read the slope. "
                                "P(fast subtype) targets the subtype, not rapid decline: see "
                                "risk_by_predicted_subtype instead of calibration for it."}


def log_extra(extra, log):
    log("\nPaired AUC differences on the same held-out patients (DeLong p; bootstrap 95 % interval)")
    for name, r in extra["paired_tests"].items():
        d, bt = r["delong"], r["bootstrap"]
        log(f"  {name:<52} {d['difference']:+.3f}  p={d['p']:.3f}  [{bt['lower']:+.3f}, {bt['upper']:+.3f}]  "
            f"women {r['delong_women']['difference']:+.3f}  men {r['delong_men']['difference']:+.3f}")
    log("Calibration of the direct probabilities (slope; mean predicted vs observed)")
    for name, by in extra["calibration"].items():
        log("  " + name + ": " + "; ".join(
            f"{g} slope {c['slope']:.2f}, {c['mean_predicted']:.2f} vs {c['observed_rate']:.2f}" for g, c in by.items()))
    log("Rapid rate among patients predicted fast vs slow (p >= 0.5)")
    for name, by in extra["risk_by_predicted_subtype"].items():
        log("  " + name + ": " + "; ".join(
            f"{g} {r['rate_high']:.2f} vs {r['rate_low']:.2f}" for g, r in by.items()))


def rescore(out, seed=1, log=print):
    """Add the paired tests and calibration to a finished run's summary.json, from its oof_predictions.csv."""
    oof_file, summ_file = out / "oof_predictions.csv", out / "summary.json"
    if not oof_file.is_file():
        raise SystemExit(f"{oof_file} not found: run the pipeline first (or point --out at the run folder)")
    oof = pd.read_csv(oof_file)
    s = oof["rapid"].notna().to_numpy()
    probs = {n: oof.loc[s, n].to_numpy(dtype=float) for n in PROBS if n in oof.columns}
    extra = extra_metrics(oof.loc[s, "rapid"].to_numpy(), oof.loc[s, "female"].to_numpy(), probs, seed=seed)
    summary = json.loads(summ_file.read_text()) if summ_file.is_file() else {}
    summary.update(extra)
    summary["rescored"] = time.strftime("%Y-%m-%d %H:%M:%S")
    summ_file.write_text(json.dumps(rq1._jsonable(summary), indent=2, allow_nan=False))
    log(f"Re-scored {int(s.sum())} held-out patients with an outcome from {oof_file.name}")
    log_extra(extra, log)
    log(f"updated {summ_file}")
    return summary


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rescore", action="store_true",
                    help="only add paired tests and calibration to OUT/summary.json from OUT/oof_predictions.csv")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--ltjmm", choices=["light", "hahnel", "fast"], default="light",
                    help="MCMC settings (fast: 4 x 2000 iterations, about 25 min per fit)")
    ap.add_argument("--parallel", type=int, default=1, metavar="N", help="concurrent fold LTJMM fits")
    ap.add_argument("--quick", action="store_true", help="tiny settings to check that everything runs")
    ap.add_argument("--refit-ltjmm", action="store_true", help="ignore cached LTJMM fits")
    ap.add_argument("--rq1-subtypes", default=None, metavar="PATH",
                    help="CSV with PATNO, subtype from the RQ1 run; reports the ARI per fold")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--data-dir", default=None, help="default: $PPMI_DATA_DIR, else ~/PPMI/data")
    ap.add_argument("--out", default=None, help="default: $PPMI_RESULTS_DIR/<rq2|rq2_quick>")
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.folds < 2 or args.parallel < 1:
        raise SystemExit("--folds must be at least 2 and --parallel at least 1")
    cfg = rq1.make_config(quick=args.quick, ltjmm_mode=args.ltjmm)
    mcmc = dict(QUICK_MCMC) if args.quick else (dict(FAST_MCMC) if args.ltjmm == "fast" else dict(cfg["ltjmm"]))
    cfg["ltjmm"] = mcmc
    inner_repeats = 2 if args.quick else 5
    if args.rescore:
        return rescore(results_dir(args.out, "rq2_quick" if args.quick else "rq2"), seed=args.seed)
    folder = data_dir(args.data_dir)
    out = results_dir(args.out, "rq2_quick" if args.quick else "rq2")
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    logfile = out / "run.log"
    with open(logfile, "a") as f:
        f.write(f"\n=== run started {time.strftime('%Y-%m-%d %H:%M:%S')} args={vars(args)}\n")

    def log(msg=""):
        line = f"[{(time.time() - t0) / 60:6.1f} min] {msg}"
        print(line, flush=True)
        with open(logfile, "a") as f:
            f.write(line + "\n")

    log(f"1. Loading PPMI from {folder} ...")
    try:
        data = ppmi.load(folder)
    except ValueError as e:
        log(f"Cannot build the cohort: {e}")
        for step in getattr(e, "steps", None) or []:
            log(f"  {step[1]:6d}  {step[0]}")
        raise SystemExit(1)
    patients, visits, long = data["patients"], data["visits"], data["long"]
    for label, n in data["steps"]:
        log(f"  {n:6d}  {label}")
    ids = np.asarray(patients.index)
    female = patients["female"].to_numpy(dtype=int)

    log("2. Outcome: annualised change of UPDRS II + III, baseline to the latest visit at 24-48 months ...")
    change, month = ppmi.later_decline(visits, ids)
    has = ~np.isnan(change)
    rapid = rapid_progression(change)           # cohort-wide cut-off on raw data: a definition, not leakage
    cut = float(np.nanquantile(change, 0.75)) if has.any() else float("nan")
    w = female == 1
    outcome_info = {
        "definition": "annualised change of updrs2 + updrs3, baseline to latest visit 24-48 months; "
                      "rapid = top quartile over all patients with an outcome",
        "cutoff_per_year": cut, "n_outcome": int(has.sum()), "n_rapid": int(np.nansum(rapid)),
        "by_sex": {"women": {"n_outcome": int(has[w].sum()), "n_rapid": int(np.nansum(rapid[w]))},
                   "men": {"n_outcome": int(has[~w].sum()), "n_rapid": int(np.nansum(rapid[~w]))}},
        "later_visit_month_counts": {str(int(m)): int((month[has] == m).sum()) for m in np.unique(month[has])},
    }
    log(f"  cut-off {cut:.3f} points/year, {outcome_info['n_outcome']} of {len(ids)} patients with an outcome, "
        f"{outcome_info['n_rapid']} rapid; later-visit months {outcome_info['later_visit_month_counts']}")
    if has.sum() < 2 * args.folds or len(np.unique(rapid[has])) < 2:
        log("Too few patients with an outcome for this design.")
        raise SystemExit(1)

    rq1_labels = None
    if args.rq1_subtypes:
        tab = pd.read_csv(args.rq1_subtypes)
        rq1_labels = tab.drop_duplicates("PATNO").set_index("PATNO")["subtype"]
        log(f"  RQ1 subtypes read for {len(rq1_labels)} patients (used only for the ARI diagnostic)")

    log(f"3. {args.folds} folds stratified by sex; LTJMM on training patients ({args.ltjmm}, {mcmc}) ...")
    skf = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
    splits = list(skf.split(ids, female))
    fold_data, todo = {}, []
    for f, (tr, te) in enumerate(splits):
        fdir = out / f"fold{f}"
        fdir.mkdir(exist_ok=True)
        long_tr = long[long["PATNO"].isin(ids[tr])]
        patients_tr = patients.loc[ids[tr]]
        cache = fdir / "ltjmm.npz"
        res, status = rq1.load_cached_ltjmm(cache, args.refit_ltjmm, long_tr, patients_tr, mcmc, args.seed)
        fold_data[f] = {"tr": tr, "te": te, "long_tr": long_tr, "patients_tr": patients_tr, "cache": cache,
                        "res": res, "status": status}
        log(f"  fold {f}: {len(tr)} training, {len(te)} held-out; LTJMM {status}")
        if res is None:
            todo.append(f)
    if todo:
        log(f"  fitting folds {todo} (--parallel {args.parallel}); this takes hours with real settings")
        jobs = {f: (fold_data[f]["long_tr"], fold_data[f]["patients_tr"], mcmc, args.seed,
                    out / f"fold{f}" / "stan_csv", fold_data[f]["cache"]) for f in todo}
        if args.parallel > 1 and len(todo) > 1:
            with ProcessPoolExecutor(max_workers=args.parallel) as ex:
                futs = {f: ex.submit(_fit_worker, *jobs[f]) for f in todo}
                for f, fut in futs.items():
                    fut.result()
                    log(f"  fold {f}: LTJMM fit finished")
        else:
            for f in todo:
                _fit_worker(*jobs[f])
                log(f"  fold {f}: LTJMM fit finished")

    feats = {"baseline": ppmi.baseline_features, "followup": ppmi.followup_features}
    probs = {name: np.full(len(ids), np.nan) for name in PROBS}
    fold_of = np.full(len(ids), -1)
    folds_out = []
    for f in range(args.folds):
        fd = fold_data[f]
        tr, te = fd["tr"], fd["te"]
        log(f"4. Fold {f}: subtypes and classifiers ...")
        res = ltjmm.LTJMMResult.load(fd["cache"]) if fd["res"] is None else fd["res"]
        assert not set(res.subjects) & set(ids[te]), "a held-out patient entered LTJMM"
        assert set(res.subjects) <= set(ids[tr])
        dg = res.diagnostics
        X, M, _ = ltjmm.latent_time_scores(res, cfg["latent_times"])
        sub = rq1.run_subtyping(X, M, cfg, k=2, seed=args.seed + 100 * f, log=log)
        subj = np.asarray(res.subjects)
        fast_tr = (sub["labels"] == 1).astype(int)
        log(f"  fold {f}: training fast fraction {fast_tr.mean():.3f}, ARI {sub['ari'][0]:.3f}")
        if len(np.unique(fast_tr)) < 2:
            raise ValueError(f"fold {f}: training subtypes contain only one class")
        tr_out = tr[has[tr]]                                     # training patients with an outcome
        in_train = np.zeros(len(ids), dtype=bool)
        in_train[tr] = True
        rapid_tr = rapid_progression(change, train_mask=in_train)  # training labels: training patients' cut-off
        for fs, fn in feats.items():
            F_te = fn(visits, ids[te])
            clf = _fit_classifier(fn(visits, subj), fast_tr, inner_repeats, args.seed)
            probs[f"p_fast_{fs}"][te] = clf.predict_proba(F_te)[:, 1]
            clf = _fit_classifier(fn(visits, ids[tr_out]), rapid_tr[tr_out], inner_repeats, args.seed)
            probs[f"p_rapid_direct_{fs}"][te] = clf.predict_proba(F_te)[:, 1]
        fold_of[te] = f
        te_s = te[has[te]]
        row = {"fold": f, "n_train": int(len(tr)), "n_test": int(len(te)), "n_test_scored": int(len(te_s)),
               "n_ltjmm_subjects": int(len(subj)), "train_fast_fraction": float(fast_tr.mean()),
               "vader_ari_mean": float(sub["ari"][0]), "vader_stability_mean": float(np.mean(sub["stability"])),
               "n_final_runs_used": int(sub["n_runs_used"]),
               "train_rapid_cutoff_per_year": float(np.nanquantile(change[tr_out], 0.75)),
               "ltjmm": {"rhat_max_all": dg.get("rhat_max_all", dg.get("rhat_max_population")),
                         "rhat_ok": dg.get("rhat_ok"), "n_divergent": dg.get("n_divergent"),
                         "elapsed_minutes": dg.get("elapsed_minutes"), "cache_status": fd["status"]},
               "auc": {n: auc(rapid[te_s], probs[n][te_s]) for n in PROBS}}
        if rq1_labels is not None:
            row["ari_vs_rq1"] = ari_vs_rq1(rq1_labels, subj, sub["labels"])
            log(f"  fold {f}: ARI vs RQ1 labels {row['ari_vs_rq1']}")
        if dg.get("rhat_ok") is False:
            log(f"  WARNING: fold {f} LTJMM did not converge (R-hat too high)")
        log("  held-out AUCs: " + ", ".join(f"{n} {row['auc'][n]:.3f}" for n in PROBS))
        folds_out.append(row)

    log("5. Pooled out-of-fold scoring ...")
    s = has
    pooled = pooled_metrics(rapid[s], female[s], {n: probs[n][s] for n in PROBS}, seed=args.seed)
    for n in PROBS:
        vals = np.array([r["auc"][n] for r in folds_out], dtype=float)
        pooled[n]["auc_fold_mean"] = float(np.nanmean(vals))
        pooled[n]["auc_fold_sd"] = float(np.nanstd(vals, ddof=1)) if np.sum(~np.isnan(vals)) > 1 else None
    comparison = [{"metric": f"auc_overall_{fs}", "subtype_mediated": pooled[f"p_fast_{fs}"]["auc_overall"],
                   "direct": pooled[f"p_rapid_direct_{fs}"]["auc_overall"]} for fs in feats]
    summary = {
        "settings": {"config": cfg, "flags": vars(args), "inner_repeats": inner_repeats, "top_share": TOP_SHARE},
        "cohort_steps": data["steps"], "n_patients": int(len(ids)), "n_women": int(w.sum()),
        "outcome": outcome_info, "folds": folds_out, "pooled": pooled, "comparison": comparison,
    }
    extra = extra_metrics(rapid[s], female[s], {n: probs[n][s] for n in PROBS}, seed=args.seed,
                          n_boot=200 if args.quick else 2000)
    summary.update(extra)
    (out / "summary.json").write_text(json.dumps(rq1._jsonable(summary), indent=2, allow_nan=False))
    pd.DataFrame({C.ID: ids, "fold": fold_of, "female": female, "change_per_year": change, "rapid": rapid,
                  **probs}).to_csv(out / "oof_predictions.csv", index=False)

    log("\nPooled out-of-fold AUC for later rapid progression (verdict on women - men)")
    log(f"  {'probability':<26}{'overall':>9}{'women':>8}{'men':>8}  verdict")
    for n in PROBS:
        m = pooled[n]
        fmt = lambda x: "n/a" if x is None or np.isnan(x) else format(x, ".3f")  # noqa: E731
        log(f"  {n:<26}{fmt(m['auc_overall']):>9}{fmt(m['auc_women']):>8}{fmt(m['auc_men']):>8}"
            f"  {m['gap_women_minus_men']['verdict']}")
    log_extra(extra, log)
    log(f"Files written to {out}")
    return summary


if __name__ == "__main__":
    main()

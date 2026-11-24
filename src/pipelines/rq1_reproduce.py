"""RQ1: reproduce the fast/slow progression subtypes of Hahnel et al. 2024 on PPMI (lightweight version).

    python -m src.pipelines.rq1_reproduce [--quick] [--k K] [--search N] [--rf] [--ltjmm {hahnel,light}]
                                          [--refit-ltjmm] [--keep-on-part3] [--seed S] [--data-dir DIR] [--out DIR]

Data come from $PPMI_DATA_DIR (default ~/PPMI/data); results go to $PPMI_RESULTS_DIR/<name>
(default ~/PPMI/results/<name>); both folders must be OUTSIDE the repo (src/paths.py).
Run this in your own terminal, not through an AI tool (PPMI Data Use Agreement).

Steps, all on the full cohort as in the paper (each is printed with its elapsed time and appended to OUT/run.log):
  1. cohort and the 7 outcomes from PPMI                        (src/data/ppmi.py)
  2. LTJMM on the common disease timescale                     (src/ltjmm/ltjmm.py; cached in OUT/ltjmm.npz,
     reused only if the input data and the MCMC settings are unchanged)
  3. "outcome progression scores" at latent times -10, 0, +10 years -> VaDER inputs X, M
  4. VaDER hyperparameters per K: Hahnel's published final values (default) or --search N random trials
  5. K by prediction strength against random subtyping (or --k)
  6. final VaDER trained n_runs times (20) + complete-linkage consensus; the fastest cluster is "fast"
  7. subtype predicted from baseline, and from baseline + first follow-up, by nested-CV logistic
     regression (plus random forest with --rf), overall and by sex

Flags: --quick tiny crash-check settings (results in rq1_quick); --k force K; --search N random search of N
trials per K over Hahnel's grid (writes vader_trials.csv); --rf add random forests; --ltjmm light uses fewer
MCMC iterations (results in rq1_light); --refit-ltjmm ignore the LTJMM cache; --seed (default 1);
--cohort expanded: every de novo PD patient enrolled 2010-2026, visits to 2026, genetic-cohort enrollees
excluded (sets $PPMI_COHORT; results in e.g. rq1_light_expanded; see ppmi_config.COHORTS);
--keep-on-part3 the ON/OFF sensitivity analysis: a visit that only has an ON-medication Part III exam keeps
that exam's Part III and PIGD scores instead of counting them as missing (ppmi_config.DROP_ON_ONLY_PART3 = False;
results in <name>_onpart3, e.g. rq1_light_onpart3; the LTJMM is refitted because its input changes).

What "lightweight" drops compared with Hahnel et al.: the 360-setting x 20 VaDER hyperparameter search (we use
their published final values), XGBoost and the peephole LSTM (we use logistic regression, optionally a random
forest, and a standard LSTM), and 1000 permutations for prediction strength (we use 200).

Outputs in OUT/ (outside the repo):
  summary.json            counts and metrics only, including a comparison table with Hahnel et al.
  run.log                 the printed log
  cohort_audit.csv        counts per visit and sex
  prediction_strength.csv prediction strength per K (when K was not forced)
  vader_trials.csv        all random-search trials (with --search)
  ltjmm.npz               cached LTJMM posterior means (patient-level, never commit)
  subtypes.csv            one row per PATNO: PPMI-derived, never commit or share
  subtype_trajectories.csv mean score at the last latent time per subtype and outcome (aggregate only)
  stan_csv/               Stan's raw draws: PATIENT-LEVEL, stays inside the results folder, never share
  trajectories.png        mean progression scores per subtype (summary level)
"""
import argparse
import json
import os
import time

import numpy as np
import pandas as pd

from src.data import ppmi
from src.data import ppmi_config as C
from src.eval import baseline_prediction as bp
from src.eval.baseline_prediction import nested_cv_auc
from src.eval.bootstrap import gap_with_verdict
from src.eval.consensus import consensus_labels
from src.eval.labels import order_by_progression, progression_rate
from src.eval.metrics import auc
from src.eval.prediction_strength import select_k
from src.eval.stability import pairwise_ari, per_patient_stability
from src.ltjmm import ltjmm
from src.model import tuning, vader
from src.paths import data_dir, results_dir

HAHNEL_REFERENCE = {
    "n_patients": 409, "k": 2, "n_fast": 74, "n_slow": 335, "fast_fraction": 0.18,
    "male_pct_fast": 73.0, "male_pct_slow": 65.4, "auc_baseline": 0.68, "auc_followup": 0.79,
}

LIGHT = {
    "ltjmm": dict(ltjmm.HAHNEL_MCMC),
    "latent_times": (-10.0, 0.0, 10.0),
    "vader": dict(epochs=50, pretrain_epochs=10, early_stopping=(0.03, 8)),   # fit kwargs besides the params
    "vader_params": dict(tuning.HAHNEL_PPMI_PARAMS),
    "search": 0,
    "ks": (2, 3, 4, 5), "ps_repeats": 10, "ps_null": 200,
    "n_runs": 20, "consensus": "complete", "cv_repeats": 20,
}
QUICK = {
    **LIGHT,
    "ltjmm": dict(chains=2, iter_warmup=300, iter_sampling=300, thin=1),
    "vader": dict(epochs=10, pretrain_epochs=3, early_stopping=(0.03, 8)),
    "ks": (2, 3), "ps_repeats": 2, "ps_null": 20, "n_runs": 3, "cv_repeats": 2,
}


def make_config(quick=False, search=0, ltjmm_mode="hahnel"):
    cfg = {k: (dict(v) if isinstance(v, dict) else v) for k, v in (QUICK if quick else LIGHT).items()}
    if not quick and ltjmm_mode == "light":
        cfg["ltjmm"] = dict(ltjmm.LIGHT_MCMC)
    cfg["search"] = int(search)
    return cfg


def run_subtyping(X, M, cfg, k=None, seed=1, log=print):
    """Steps 4-6 on (X, M). Returns params, trials, the prediction-strength result, K, labels and stability."""
    fit_kw = dict(cfg["vader"])
    ks = [k] if k else list(cfg["ks"])
    params, trials = {}, []
    for kk in list(ks):
        if cfg.get("search", 0) > 0:
            best, tr = tuning.random_search(X, M, kk, n_trials=cfg["search"], seed=seed, **fit_kw)
            trials += [{"k": kk, **row} for row in tr]
            if best is None:
                log(f"  K={kk}: no usable random-search trial; dropping K={kk}")
                ks.remove(kk)
                continue
        else:
            best = dict(cfg["vader_params"])
        params[kk] = best
        log(f"  K={kk}: hyperparameters {best}")
    if not ks:
        raise RuntimeError("no K has usable VaDER hyperparameters")

    def fit_predict(Xa, Ma, kk, s):
        # fit errors (FloatingPointError, ValueError, RuntimeError) propagate on purpose: select_k catches
        # them and counts the split as failed; the final-runs loop below catches them itself
        model = vader.fit(Xa, Ma, n_clusters=kk, seed=s, **params[kk], **fit_kw)
        return lambda Xb, Mb: vader.predict(model, Xb, Mb)[0]

    ps, fallback = None, False
    if k is None:
        ps = select_k(X, M, fit_predict, ks=tuple(ks), n_repeats=cfg["ps_repeats"], n_null=cfg["ps_null"], seed=seed)
        for row in ps["table"]:
            log(f"  K={row['k']}: prediction strength {row['ps_mean']:.3f} (null {row['null_mean']:.3f}, "
                f"p={row['p_value']:.3f}, clusters used {row['clusters_used_mean']:.1f}, "
                f"failed splits {row['n_failed_splits']}/{row['n_splits_total']})")
        k = ps["best_k"]
        if k is None:
            k, fallback = 2, True
            log("  no K beat random subtyping; falling back to K = 2 (report this)")
    k = int(k)
    if k not in params:
        raise RuntimeError(f"no hyperparameters for K={k}")

    runs, attempt = [], 0
    while len(runs) < cfg["n_runs"] and attempt < 3 * cfg["n_runs"]:
        try:
            labels_r = fit_predict(X, M, k, seed + 10_000 + attempt)(X, M)
        except (FloatingPointError, ValueError, RuntimeError):
            attempt += 1                           # a failed fit still uses up an attempt
            continue
        attempt += 1
        if len(np.unique(labels_r)) == k:          # skip runs that left a cluster empty
            runs.append(labels_r)
    if len(runs) < cfg["n_runs"]:
        log(f"  only {len(runs)} of {cfg['n_runs']} final runs used all {k} clusters")
    if not runs:
        raise RuntimeError(f"no final VaDER run produced {k} clusters")
    rate = progression_rate(X, M)
    labels = order_by_progression(consensus_labels(runs, k, method=cfg["consensus"]), rate)
    return {"params": params, "trials": trials, "prediction_strength": ps, "fallback_to_k2": fallback,
            "k": k, "labels": labels, "runs": runs, "n_runs_used": len(runs), "n_run_attempts": attempt,
            "stability": per_patient_stability(labels, runs), "ari": pairwise_ari(runs), "rate": rate}


def predict_subtype(features, fast, female, cfg, seed=1, rf=False, rf_params=None, log=print):
    """Nested-CV prediction of the fast subtype from `features`. Returns {"logistic": {...}, "rf": {...}}."""
    w = female == 1
    n_complete = int((~np.isnan(np.asarray(features, dtype=float)).any(axis=1)).sum())
    out = {}
    for model in ("logistic", "rf") if rf else ("logistic",):
        kw = {"rf_params": rf_params} if model == "rf" else {}
        cv = nested_cv_auc(features, fast, model=model, outer_repeats=cfg["cv_repeats"],
                           inner_repeats=cfg["cv_repeats"], seed=seed, **kw)
        oof = cv["oof_prob"]
        out[model] = {
            "auc_mean": float(cv["auc_mean"]), "auc_sd": float(cv["auc_sd"]), "n_folds": int(cv["n_folds"]),
            "auc_pooled": auc(fast, oof),
            "auc_women": auc(fast[w], oof[w]), "auc_men": auc(fast[~w], oof[~w]),
            "gap_women_minus_men": gap_with_verdict(lambda i: auc(fast[i], oof[i]), female, seed=seed),
            "params": cv["params"], "n_complete": n_complete, "n_patients": int(len(fast)),
            "oof_prob": oof,
            "note": f"{n_complete} of {len(fast)} patients have no missing predictor; missing values are "
                    "imputed inside the CV folds. Labels come from the full-cohort fit, as in Hahnel et al. "
                    "auc_women/auc_men are pooled out-of-fold AUCs, so compare them with auc_pooled, "
                    "not with auc_mean (the mean over folds).",
        }
        log(f"    {model}: AUC {cv['auc_mean']:.3f} +/- {cv['auc_sd']:.3f} (n_complete {n_complete}/{len(fast)})")
    return out


def summarize(sub, female, fast, prediction, seed=1, X=None, outcomes=None, **context):
    """The summary dict. `prediction` = {"baseline": {"logistic": {...}}, "followup": {...}} (oof_prob is dropped).
    `X` (N, T, D) and `outcomes` add the "subtype_trajectories" block.
    `context` (settings, cohort_steps, ltjmm, n_undated_visits, n_item_nan, ...) is added at the top level."""
    female = np.asarray(female)
    fast = np.asarray(fast)
    w = female == 1
    stab = sub["stability"]
    k = sub["k"]
    pred = {fs: {m: {kk: v for kk, v in d.items() if kk != "oof_prob"} for m, d in models.items()}
            for fs, models in prediction.items()}
    male_pct_fast = float(100 * np.mean(~w[fast == 1])) if fast.sum() else None
    male_pct_slow = float(100 * np.mean(~w[fast == 0])) if (fast == 0).sum() else None
    n = int(len(female))

    def get(fs):
        return pred.get(fs, {}).get("logistic", {}).get("auc_mean")
    ref = HAHNEL_REFERENCE
    ours = {"n_patients": n, "k": k, "n_fast": int(fast.sum()), "n_slow": int((fast == 0).sum()),
            "fast_fraction": float(fast.mean()), "male_pct_fast": male_pct_fast, "male_pct_slow": male_pct_slow,
            "auc_baseline": get("baseline"), "auc_followup": get("followup")}
    traj = None
    if X is not None and outcomes is not None:
        traj = subtype_trajectories(X, fast, outcomes)
        ours["n_outcomes_fast_faster"] = traj["n_outcomes_fast_faster"]
    comparison = [{"metric": m, "ours": ours[m], "hahnel": ref[m],
                   **({"note": "Hahnel's best of three models; ours is logistic regression"}
                      if m == "auc_baseline" else {})}
                  for m in ref]
    if traj is not None:
        comparison.append({"metric": "n_outcomes_fast_faster", "ours": traj["n_outcomes_fast_faster"],
                           "hahnel": len(outcomes),
                           "note": "outcomes on which the fast subtype's mean score at the last latent time "
                                   "exceeds the slow subtype's; reproduction criterion: at least 5 of 7"})
    ps = sub["prediction_strength"]
    return {
        **context,
        "vader_hyperparameters": {str(kk): v for kk, v in sub["params"].items()},
        "n_patients": n, "n_women": int(w.sum()), "n_men": int((~w).sum()),
        "prediction_strength": None if ps is None else {**ps, "fallback_to_k2": sub["fallback_to_k2"]},
        "k": k,
        "final_runs": {"used": sub["n_runs_used"], "attempted": sub["n_run_attempts"]},
        "subtype_counts": {str(c): int((sub["labels"] == c).sum()) for c in range(k)},
        "fast_fraction": {"all": float(fast.mean()), "women": float(fast[w].mean()), "men": float(fast[~w].mean())},
        "fast_count": {"women": int(fast[w].sum()), "men": int(fast[~w].sum())},
        "male_pct": {"fast": male_pct_fast, "slow": male_pct_slow},
        "seed_stability": {
            "ari_mean": sub["ari"][0], "ari_sd": sub["ari"][1],
            "per_patient_mean": {"all": float(np.mean(stab)), "women": float(np.mean(stab[w])),
                                 "men": float(np.mean(stab[~w]))},
            "gap_women_minus_men": gap_with_verdict(lambda i: float(np.mean(stab[i])), female, seed=seed),
        },
        "subtype_trajectories": traj,
        "prediction": pred,
        "hahnel_2024_reference": HAHNEL_REFERENCE,
        "comparison": comparison,
    }


def subtype_trajectories(X, fast, outcomes):
    """Mean score at the last latent time per subtype and outcome, fast - slow, and how often fast > slow."""
    X, fast = np.asarray(X), np.asarray(fast)
    last = X[:, -1, :]
    fm, sm = np.nanmean(last[fast == 1], axis=0), np.nanmean(last[fast == 0], axis=0)
    diff = fm - sm
    return {"per_outcome": {o: {"fast_mean": float(fm[d]), "slow_mean": float(sm[d]), "fast_minus_slow": float(diff[d])}
                            for d, o in enumerate(outcomes)},
            "n_outcomes_fast_faster": int(np.sum(fm > sm)), "n_outcomes": len(outcomes)}


def plot_trajectories(X, labels, k, outcomes, latent_times, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    D = X.shape[2]
    fig, axes = plt.subplots(1, D, figsize=(2.6 * D, 2.8), sharex=True)
    axes = np.atleast_1d(axes)
    for d, ax in enumerate(axes):
        for c in range(k):
            ax.plot(latent_times, np.nanmean(X[labels == c, :, d], axis=0), marker="o",
                    label="fast" if c == k - 1 else ("slow" if k == 2 else f"subtype {c}"))
        ax.set_title(outcomes[d])
        ax.set_xticks([-10, 0, 10])
        ax.set_xticklabels(["-10", "0", "+10"])
        ax.set_xlabel("years on the common timescale")
    axes[0].set_ylabel("progression score")
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return [_jsonable(v) for v in o.tolist()]
    if isinstance(o, np.generic):
        o = o.item()  # convert first, so a numpy NaN is caught below (bug 12)
    if isinstance(o, float) and not np.isfinite(o):
        return None
    return o


def _k_at_least_2(text):
    k = int(text)
    if k < 2:
        raise argparse.ArgumentTypeError("K must be at least 2")
    return k


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true", help="tiny settings to check that everything runs")
    ap.add_argument("--k", type=_k_at_least_2, default=None, help="force the number of subtypes (skips prediction strength)")
    ap.add_argument("--search", type=int, default=0, metavar="N",
                    help="random-search N VaDER settings per K instead of Hahnel's published ones")
    ap.add_argument("--rf", action="store_true", help="also predict with a random forest")
    ap.add_argument("--ltjmm", choices=["hahnel", "light"], default="hahnel", help="MCMC settings")
    ap.add_argument("--refit-ltjmm", action="store_true", help="ignore the cached LTJMM fit")
    ap.add_argument("--keep-on-part3", action="store_true",
                    help="sensitivity: use the ON exam's Part III when a visit has no OFF exam")
    ap.add_argument("--cohort", choices=sorted(C.COHORTS), default=None,
                    help="hahnel (default) or expanded; sets $PPMI_COHORT for this run (see ppmi_config.COHORTS)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--data-dir", default=None, help="default: $PPMI_DATA_DIR, else ~/PPMI/data")
    ap.add_argument("--out", default=None,
                    help="default: $PPMI_RESULTS_DIR/<rq1|rq1_light|rq1_quick>[_onpart3]")
    return ap


def load_cached_ltjmm(cache, refit, long, patients, mcmc, seed=1):
    """(result or None, status). The cache is reused only if data and MCMC settings are unchanged (bug 10), and the seed matches."""
    if refit:
        return None, "refit: --refit-ltjmm"
    if not cache.exists():
        return None, "refit: no cached fit"
    try:
        res = ltjmm.LTJMMResult.load(cache)
    except Exception as e:                       # corrupt or old-format file
        return None, f"refit: cache unreadable ({type(e).__name__})"
    if not res.matches(long, patients):
        return None, "refit: cached fit was made from different data"
    d = res.diagnostics
    for key in ("chains", "iter_warmup", "iter_sampling", "thin"):
        if d.get(key) != mcmc[key]:
            return None, f"refit: cached {key}={d.get(key)} differs from requested {mcmc[key]}"
    if d.get("seed") != seed:
        return None, f"refit: seed differs (cached {d.get('seed')}, requested {seed})"
    return res, "loaded"


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.cohort is not None:
        os.environ["PPMI_COHORT"] = args.cohort
    if not args.keep_on_part3:
        return _main(args)
    previous = C.DROP_ON_ONLY_PART3
    C.DROP_ON_ONLY_PART3 = False          # read by ppmi.select_part3_exam when the data are loaded
    try:
        return _main(args)
    finally:
        C.DROP_ON_ONLY_PART3 = previous


def _main(args):
    cfg = make_config(args.quick, args.search, args.ltjmm)
    folder = data_dir(args.data_dir)
    name = "rq1_quick" if args.quick else ("rq1_light" if args.ltjmm == "light" else "rq1")
    if args.keep_on_part3:
        name += "_onpart3"
    if ppmi.active_cohort() != "hahnel":
        name += f"_{ppmi.active_cohort()}"
    out = results_dir(args.out, name)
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
    patients, visits = data["patients"], data["visits"]
    for label, n in data["steps"]:
        log(f"  {n:6d}  {label}")
    for key in ("n_part3_ties", "n_duplicate_rows"):
        if data.get(key) is not None:
            log(f"  {key}: {data[key]}")
    log(f"  undated visits dropped: {data['n_undated_visits']}")
    log(f"  items set to missing per outcome: {data['n_item_nan']}")
    data["audit"].to_csv(out / "cohort_audit.csv", index=False)

    log("2. LTJMM ...")
    cache = out / "ltjmm.npz"
    res, status = load_cached_ltjmm(cache, args.refit_ltjmm, data["long"], patients, cfg["ltjmm"], seed=args.seed)
    if res is None:
        log(f"  {status}; fitting (this can take hours with the Hahnel settings)")
        res = ltjmm.fit(data["long"], patients, seed=args.seed,
                         output_dir=str(out / "stan_csv"), **cfg["ltjmm"])
        res.save(cache)
    else:
        log(f"  loaded {cache}")
    dg = res.diagnostics
    log(f"  rhat_max_all {dg.get('rhat_max_all', dg['rhat_max_population']):.3f} "
        f"(population {dg['rhat_max_population']:.3f}), rhat_ok {dg['rhat_ok']}, "
        f"n_divergent {dg['n_divergent']}, elapsed_minutes {dg['elapsed_minutes']:.1f}")
    if not dg["rhat_ok"]:
        log("  WARNING: LTJMM did not converge (R-hat too high); treat everything below with caution")

    log("3. Progression scores at latent times ...")
    X, M, _ = ltjmm.latent_time_scores(res, cfg["latent_times"])
    subjects = res.subjects
    female = patients.loc[subjects, "female"].to_numpy(dtype=int)
    log(f"  X {X.shape}, {int(female.sum())} women")

    log("4-6. VaDER: hyperparameters, K, consensus ...")
    sub = run_subtyping(X, M, cfg, k=args.k, seed=args.seed, log=log)
    fast = (sub["labels"] == sub["k"] - 1).astype(int)
    if sub["trials"]:
        pd.DataFrame(sub["trials"]).to_csv(out / "vader_trials.csv", index=False)
    if sub["prediction_strength"] is not None:
        pd.DataFrame(sub["prediction_strength"]["table"]).to_csv(out / "prediction_strength.csv", index=False)
    log(f"  K = {sub['k']}, subtype sizes {np.bincount(sub['labels']).tolist()}")

    log("7. Subtype prediction ...")
    feats = {"baseline": (ppmi.baseline_features(visits, subjects), bp.HAHNEL_RF_BASELINE),
             "followup": (ppmi.followup_features(visits, subjects), bp.HAHNEL_RF_FOLLOWUP)}
    prediction = {}
    for fs, (F, rf_params) in feats.items():
        log(f"  {fs} features")
        prediction[fs] = predict_subtype(F, fast, female, cfg, seed=args.seed, rf=args.rf,
                                         rf_params=rf_params, log=log)

    log("8. Writing outputs ...")
    summary = summarize(
        sub, female, fast, prediction, seed=args.seed,
        X=X, outcomes=res.outcomes,
        settings={"config": cfg, "flags": vars(args), "drop_on_only_part3": C.DROP_ON_ONLY_PART3},
        cohort=data.get("cohort", "hahnel"), cohort_steps=data["steps"], n_undated_visits=data["n_undated_visits"], n_item_nan=data["n_item_nan"],
        ltjmm={**dg, "cache_status": status})
    (out / "summary.json").write_text(json.dumps(_jsonable(summary), indent=2, allow_nan=False))
    prob = {fs: prediction[fs]["logistic"]["oof_prob"] for fs in prediction}
    pd.DataFrame({C.ID: subjects, "subtype": sub["labels"], "fast": fast, "female": female,
                  "stability": sub["stability"], "p_fast_baseline_logistic": prob["baseline"],
                  "p_fast_followup_logistic": prob["followup"]}).to_csv(out / "subtypes.csv", index=False)
    pd.DataFrame([{"outcome": o, **v} for o, v in summary["subtype_trajectories"]["per_outcome"].items()]
                 ).to_csv(out / "subtype_trajectories.csv", index=False)
    plot_trajectories(X, sub["labels"], sub["k"], res.outcomes, cfg["latent_times"], out / "trajectories.png")

    log("\nComparison with Hahnel et al. 2024")
    log(f"  {'metric':<16}{'ours':>10}{'Hahnel':>10}")
    for row in summary["comparison"]:
        o = row["ours"]
        log(f"  {row['metric']:<16}{'n/a' if o is None else format(o, '.3g'):>10}{row['hahnel']:>10}")
    log("Files written:")
    for p in sorted(out.iterdir()):
        log(f"  {p}")
    return summary


if __name__ == "__main__":
    main()

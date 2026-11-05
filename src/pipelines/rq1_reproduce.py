"""RQ1: reproduce the fast/slow progression subtypes of Hahnel et al. 2024 on PPMI.

    python -m src.pipelines.rq1_reproduce --quick   # fast smoke test -> $PPMI_RESULTS_DIR/rq1_quick
    python -m src.pipelines.rq1_reproduce           # real run       -> $PPMI_RESULTS_DIR/rq1

Data come from $PPMI_DATA_DIR (default ~/PPMI/data); both folders must be OUTSIDE the repo
(src/paths.py). Run this in your own terminal, not through an AI tool (PPMI Data Use Agreement).

Steps, all on the full cohort as in the paper:
  1. cohort and the 7 outcomes from PPMI                     (src/data/ppmi.py)
  2. LTJMM on the common disease timescale                  (src/ltjmm/ltjmm.py; cached in OUT/ltjmm.npz)
  3. progression scores -> VaDER inputs X, M
  4. VaDER hyperparameter search for each K                 (src/model/tuning.py)
  5. K chosen by prediction strength vs random subtyping     (src/eval/prediction_strength.py)
  6. final model trained 20 times + consensus clustering; the faster cluster is labelled "fast"
  7. subtype predicted from baseline only (nested CV logistic regression), overall and by sex

Outputs in OUT/ (outside the repo):
  summary.json      counts and metrics only
  subtypes.csv      one row per PATNO: PPMI-derived, never commit or share
  trajectories.png  mean progression scores per subtype (summary level)

Reference values (Hahnel et al. 2024, PPMI): K = 2, 18% fast-progressing, baseline AUC about 0.68.
"""
import argparse
import json

import numpy as np
import pandas as pd

from src.data import ppmi
from src.data import ppmi_config as C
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

HAHNEL_REFERENCE = {"k": 2, "fast_fraction": 0.18, "baseline_auc": 0.68, "n_patients": 409}

FULL = {
    "ltjmm": ltjmm.HAHNEL_MCMC,
    "ks": (2, 3, 4, 5), "n_trials": 10, "ps_splits": 10, "n_runs": 20, "cv_repeats": 20,
    "epochs": 50, "pretrain_epochs": 20,      # Hahnel et al.: 50 training epochs
}
QUICK = {
    "ltjmm": dict(chains=2, iter_warmup=300, iter_sampling=300, thin=1),
    "ks": (2, 3), "n_trials": 4, "ps_splits": 2, "n_runs": 3, "cv_repeats": 2,
    "epochs": 10, "pretrain_epochs": 5,
}


def run_subtyping(X, M, cfg, k=None, seed=0, log=print):
    """Steps 4-6 on (X, M). Returns params, the prediction-strength table, K, labels and stability."""
    fit_kw = {"epochs": cfg["epochs"], "pretrain_epochs": cfg["pretrain_epochs"]}
    ks = (k,) if k else tuple(cfg["ks"])
    params = {}
    for kk in ks:
        params[kk], _ = tuning.random_search(X, M, kk, n_trials=cfg["n_trials"], seed=seed, **fit_kw)
        log(f"  K={kk}: best hyperparameters {params[kk]}")

    def fit_predict(Xa, Ma, kk, s):
        try:
            model = vader.fit(Xa, Ma, n_clusters=kk, seed=s, **params[kk], **fit_kw)
        except (FloatingPointError, ValueError):
            # a failed fit counts as "no clustering": everyone in one cluster, so this K cannot win
            return lambda Xb, Mb: np.zeros(len(Xb), dtype=int)
        return lambda Xb, Mb: vader.predict(model, Xb, Mb)[0]

    ps = None
    if k is None:
        ps = select_k(X, M, fit_predict, ks=ks, n_splits=cfg["ps_splits"], seed=seed)
        for row in ps["table"]:
            log(f"  K={row['k']}: prediction strength {row['ps_mean']:.3f} (null {row['null_mean']:.3f}, "
                f"p={row['p_value']:.3f}, clusters used {row['clusters_used_mean']:.1f})")
        k = ps["best_k"] or 2
        if ps["best_k"] is None:
            log("  no K beat random subtyping; falling back to K = 2 (report this)")

    runs, attempt = [], 0
    while len(runs) < cfg["n_runs"] and attempt < 3 * cfg["n_runs"]:
        labels_r = fit_predict(X, M, k, seed + 10_000 + attempt)(X, M)
        attempt += 1
        if len(np.unique(labels_r)) == k:          # skip runs that failed or left a cluster empty
            runs.append(labels_r)
    if len(runs) < cfg["n_runs"]:
        log(f"  only {len(runs)} of {cfg['n_runs']} final runs used all {k} clusters")
    if not runs:
        raise RuntimeError(f"no final VaDER run produced {k} clusters")
    rate = progression_rate(X, M)
    labels = order_by_progression(consensus_labels(runs, k), rate)
    return {"params": params, "prediction_strength": ps, "k": int(k), "labels": labels, "runs": runs,
            "n_runs_used": len(runs), "n_run_attempts": attempt,
            "stability": per_patient_stability(labels, runs), "ari": pairwise_ari(runs), "rate": rate}


def summarize(sub, female, base_cv, fast, steps, ltjmm_diag, seed=0):
    w = female == 1
    stab = sub["stability"]
    oof = base_cv["oof_prob"]
    return {
        "cohort_steps": steps,
        "n_patients": int(len(female)), "n_women": int(w.sum()), "n_men": int((~w).sum()),
        "ltjmm": ltjmm_diag,
        "vader_hyperparameters": {str(k): v for k, v in sub["params"].items()},
        "prediction_strength": sub["prediction_strength"],
        "k": sub["k"],
        "final_runs": {"used": sub["n_runs_used"], "attempted": sub["n_run_attempts"]},
        "subtype_counts": {str(c): int((sub["labels"] == c).sum()) for c in range(sub["k"])},
        "fast_fraction": {"all": float(fast.mean()), "women": float(fast[w].mean()), "men": float(fast[~w].mean())},
        "fast_count": {"women": int(fast[w].sum()), "men": int(fast[~w].sum())},
        "seed_stability": {
            "ari_mean": sub["ari"][0], "ari_sd": sub["ari"][1],
            "per_patient_mean": {"all": float(np.mean(stab)), "women": float(np.mean(stab[w])), "men": float(np.mean(stab[~w]))},
            "gap_women_minus_men": gap_with_verdict(lambda i: float(np.mean(stab[i])), female, seed=seed),
        },
        "baseline_prediction": {
            "auc_mean": base_cv["auc_mean"], "auc_sd": base_cv["auc_sd"], "n_folds": base_cv["n_folds"],
            "auc_women": auc(fast[w], oof[w]), "auc_men": auc(fast[~w], oof[~w]),
            "gap_women_minus_men": gap_with_verdict(lambda i: auc(fast[i], oof[i]), female, seed=seed),
            "note": "labels from the full-cohort fit, as in Hahnel et al. (reproduction metric, not the leakage-free prognosis test)",
        },
        "hahnel_2024_reference": HAHNEL_REFERENCE,
    }


def plot_trajectories(X, labels, k, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, X.shape[2], figsize=(2.6 * X.shape[2], 2.6), sharey=True)
    for d, ax in enumerate(np.atleast_1d(axes)):
        for c in range(k):
            ax.plot(np.nanmean(X[labels == c, :, d], axis=0), marker="o",
                    label="fast" if c == k - 1 else ("slow" if k == 2 else f"subtype {c}"))
        ax.set_title(C.OUTCOME_NAMES[d])
        ax.set_xlabel("annual visit")
    np.atleast_1d(axes)[0].set_ylabel("progression score")
    np.atleast_1d(axes)[0].legend()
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


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default=None, help="default: $PPMI_DATA_DIR, else ~/PPMI/data")
    ap.add_argument("--out", default=None,
                    help="default: $PPMI_RESULTS_DIR/rq1 (rq1_quick with --quick), else ~/PPMI/results/...")
    ap.add_argument("--quick", action="store_true", help="tiny settings to check that everything runs")
    ap.add_argument("--k", type=int, default=None, help="force the number of subtypes (skips prediction strength)")
    ap.add_argument("--reference", choices=["diagnosis", "baseline"], default="diagnosis",
                    help="t = 0 for progression scores (see src/ltjmm/ltjmm.py)")
    ap.add_argument("--refit-ltjmm", action="store_true", help="ignore the cached LTJMM fit")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    cfg = QUICK if args.quick else FULL
    folder = data_dir(args.data_dir)
    out = results_dir(args.out, "rq1_quick" if args.quick else "rq1")
    out.mkdir(parents=True, exist_ok=True)

    print(f"1. Loading PPMI from {folder} ...")
    data = ppmi.load(folder)
    patients, visits = data["patients"], data["visits"]
    for label, n in data["steps"]:
        print(f"  {n:6d}  {label}")

    print("2. LTJMM ...")
    cache = out / "ltjmm.npz"
    expected = np.array(sorted(data["long"][C.ID].unique()))
    if cache.exists() and not args.refit_ltjmm:
        res = ltjmm.LTJMMResult.load(cache)
        if not np.array_equal(np.sort(res.subjects), expected):
            raise SystemExit(f"{cache} was fit on different patients; rerun with --refit-ltjmm")
        print(f"  loaded {cache}")
    else:
        res = ltjmm.fit(data["long"], patients, seed=args.seed, **cfg["ltjmm"])
        res.save(cache)
    print(f"  max R-hat {res.diagnostics['rhat_max_population']:.3f}")

    print("3. Progression scores ...")
    subjects = res.subjects
    t, mask = ppmi.grid_arrays(visits, subjects)
    X, M, _ = ltjmm.progression_scores(res, t, mask, reference=args.reference)
    female = patients.loc[subjects, "female"].to_numpy(dtype=int)

    print("4-6. VaDER: hyperparameters, K, consensus ...")
    sub = run_subtyping(X, M, cfg, k=args.k, seed=args.seed)
    fast = (sub["labels"] == sub["k"] - 1).astype(int)

    print("7. Baseline-only subtype prediction ...")
    base_cv = nested_cv_auc(ppmi.baseline_features(visits, subjects), fast,
                            outer_repeats=cfg["cv_repeats"], inner_repeats=cfg["cv_repeats"], seed=args.seed)

    summary = summarize(sub, female, base_cv, fast, data["steps"], res.diagnostics, seed=args.seed)
    (out / "summary.json").write_text(json.dumps(_jsonable(summary), indent=2, allow_nan=False))
    pd.DataFrame({C.ID: subjects, "subtype": sub["labels"], "fast": fast, "female": female,
                  "stability": sub["stability"], "baseline_prob_fast": base_cv["oof_prob"]}
                 ).to_csv(out / "subtypes.csv", index=False)
    data["audit"].to_csv(out / "cohort_audit.csv", index=False)
    plot_trajectories(X, sub["labels"], sub["k"], out / "trajectories.png")

    ff = summary["fast_fraction"]
    print(f"\nK = {sub['k']} (Hahnel: 2)   fast = {ff['all']:.1%} (Hahnel: 18%)   "
          f"women {ff['women']:.1%}, men {ff['men']:.1%}")
    bp = summary["baseline_prediction"]
    print(f"baseline AUC {bp['auc_mean']:.3f} +/- {bp['auc_sd']:.3f} (Hahnel: ~0.68)   "
          f"women {bp['auc_women']:.3f}, men {bp['auc_men']:.3f}, gap verdict: {bp['gap_women_minus_men']['verdict']}")
    print(f"wrote {out}/summary.json, subtypes.csv (do not commit), trajectories.png")


if __name__ == "__main__":
    main()

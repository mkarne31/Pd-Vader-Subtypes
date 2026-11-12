"""Generative quality of VaDER: do synthetic patients look like real ones, per subtype and by sex?

    python -m src.pipelines.generative_quality [--rq1 DIR] [--out DIR] [--variant {plain,sexvader}]
                                               [--n-models 5] [--n-synthetic 1000] [--seed 1] [--quick]

Run it in a plain terminal (no AI tools): it reads the PATIENT-LEVEL outputs of a finished RQ1 run
(--rq1, default $PPMI_RESULTS_DIR/rq1: ltjmm.npz and subtypes.csv). No PPMI tables are read.

What it does (proposal, evaluation table, "Generative quality"):
  1. Rebuilds the VaDER input X from the cached LTJMM fit (as rq1_reproduce does) and takes the RQ1 consensus
     subtypes as the real groups.
  2. Trains VaDER --n-models times (Hahnel's published PPMI settings, K = the RQ1 K, different seeds). Each model's
     clusters are matched to the consensus subtypes (Hungarian matching on its own assignments of the cohort).
  3. For every subtype, and for women and men separately, draws synthetic patients from the matched cluster WITH
     observation noise (vader.sample, noise=True) and compares them with the real patients of that group:
       - per (time, feature): standardised mean difference and Kolmogorov-Smirnov statistic
       - correlation structure: mean |corr_real - corr_synthetic| over all column pairs
       - a real-vs-synthetic classifier (logistic regression, 5-fold CV, balanced): AUC 0.5 = indistinguishable,
         next to the real-vs-real AUC of random halves of the same group (a rough noise floor; each half has
         half the patients, so it is noisier than a floor at the full group size)
     "all_subtypes" compares each sex's real patients with a synthetic mixture that has the same subtype mix.
     The first latent time is 0 for every real patient by construction; those columns are dropped (counted in
     the summary).
     Each comparison is made twice: with observation noise (as the proposal says) and without (decoder mean).
     The real input is linear in latent time, so noisy synthetic patients are told apart almost by construction.
  4. By sex: does the generator fit women worse? Women minus men for the classifier AUC and the KS statistic, also
     against men subsampled to the women's group size ("men_matched"), since small groups look worse by chance.
--variant sexvader trains the sex-conditioned VaDER (cond=True) and draws women's synthetic patients with sex = 1
and men's with sex = 0.

Spread over models is training noise only (same patients every time); it is not a confidence interval.

Outputs in OUT (default $PPMI_RESULTS_DIR/generative_quality[_sexvader]): summary.json and run.log, aggregate
only (groups under 5 patients are hidden). Synthetic trajectories and model weights are NEVER written: samples
from a model trained on PPMI count as patient-level data.
"""
import argparse

import numpy as np

from src.eval import generative as G
from src.eval.labels import match_labels
from src.model import tuning, vader
from src.paths import results_dir
from src.pipelines import common
from src.pipelines import rq1_reproduce as rq1

METRICS = ("smd_abs_mean", "smd_abs_max", "ks_mean", "ks_max", "corr_diff_mean", "rank_real", "rank_synthetic",
           "auc_real_vs_synthetic", "auc_real_vs_real")
NOISE = {"with_noise": True, "without_noise": False}
N_MATCHED = 5          # random subsamples of men at the women's group size


def subtype_names(k):
    """Consensus labels are ordered slowest -> fastest (rq1_reproduce)."""
    return ["slow", "fast"] if k == 2 else [f"subtype_{c}" for c in range(k - 1)] + ["fastest"]


def cluster_map(subtype, pred, k):
    """{consensus subtype: model cluster} by Hungarian matching; None if the model left a cluster empty."""
    pred = np.asarray(pred, dtype=int)
    if len(np.unique(pred)) < k:
        return None
    mapped = match_labels(subtype, pred, n_clusters=k)
    return {int(mapped[pred == j][0]): j for j in range(k)}


def allocate(counts, n_total):
    """Split n_total draws over groups in proportion to `counts` (largest remainder); every non-empty group >= 1."""
    keys = [k for k, v in counts.items() if v > 0]
    w = np.array([counts[k] for k in keys], dtype=float)
    raw = n_total * w / w.sum()
    n = np.maximum(np.floor(raw).astype(int), 1)
    for i in np.argsort(-(raw - np.floor(raw)))[: max(0, n_total - n.sum())]:
        n[i] += 1
    return dict(zip(keys, n.tolist()))


def synthesize(model, cmap, subtype, female, n_total, cond, seed, noise=True):
    """Synthetic patients with the subtype mix (and, for SexVaDER, the sex mix) of a real group.

    subtype, female: the real group's labels. Without cond the sex mix is ignored (the model has no sex input)."""
    subtype, female = np.asarray(subtype, dtype=int), np.asarray(female, dtype=int)
    if cond:
        counts = {(int(c), int(s)): int(((subtype == c) & (female == s)).sum()) for c in np.unique(subtype)
                  for s in (0, 1)}
    else:
        counts = {(int(c), 0): int((subtype == c).sum()) for c in np.unique(subtype)}
    parts = []
    for (c, s), n in allocate(counts, n_total).items():
        parts.append(vader.sample(model, cmap[c], n, sex_value=float(s), noise=noise,
                                  seed=int(seed + 1000 * c + 100 * s)))
    return np.concatenate(parts)


def evaluate_model(model, X, subtype, female, k, keep, n_syn, cond, seed):
    """Metrics per noise setting, subtype (plus all_subtypes) and group (all, women, men, men_matched) for one
    trained model. Returns ({noise: {subtype: {group: metrics or None}}}, agreement) or (None, None)."""
    w = female == 1
    names = subtype_names(k)
    pred = vader.predict(model, X, np.ones_like(X), sex=female if cond else None)[0]
    cmap = cluster_map(subtype, pred, k)
    if cmap is None:
        return None, None
    agreement = float(np.mean(match_labels(subtype, pred, n_clusters=k) == subtype))
    out = {}
    for noise_name, noise in NOISE.items():
        rng = np.random.default_rng(seed)
        out[noise_name] = {}
        for name, in_sub in [(names[c], subtype == c) for c in range(k)] + [("all_subtypes", np.ones(len(X), bool))]:
            res = {}
            for g, sel in (("all", in_sub), ("women", in_sub & w), ("men", in_sub & ~w)):
                if sel.sum() < common.MIN_CELL:
                    res[g] = None
                    continue
                syn = synthesize(model, cmap, subtype[sel], female[sel], n_syn, cond, seed + len(res), noise)
                res[g] = G.compare(X[sel], syn, seed=seed, keep=keep)
            women, men = in_sub & w, np.where(in_sub & ~w)[0]
            n_w = int(women.sum())
            if n_w >= common.MIN_CELL and len(men) > n_w:
                syn = synthesize(model, cmap, subtype[men], female[men], n_syn, cond, seed + 7, noise)
                reps = []
                for r in range(N_MATCHED):
                    sub = rng.choice(men, n_w, replace=False)
                    reps.append(G.compare(X[sub], syn, seed=seed + r, keep=keep))
                res["men_matched"] = {m: float(np.nanmean([x[m] for x in reps])) for m in METRICS}
                res["men_matched"]["n_real"] = n_w
            else:
                res["men_matched"] = None
            out[noise_name][name] = res
    return out, agreement


def _mean_sd(values):
    v = np.array([x for x in values if x is not None and np.isfinite(x)], dtype=float)
    if len(v) == 0:
        return {"mean": None, "sd": None, "n_models": 0}
    return {"mean": float(v.mean()), "sd": float(v.std(ddof=1)) if len(v) > 1 else None, "n_models": int(len(v))}


def aggregate(per_model, group_sizes):
    """Mean and SD over models for every subtype x group x metric; women-minus-men contrasts."""
    results, contrast = {}, {}
    for name, sizes in group_sizes.items():
        results[name] = {}
        for g, n in sizes.items():
            runs = [m[name][g] for m in per_model if m[name].get(g) is not None]
            if not runs:
                results[name][g] = {"n_real": common.small(n), "hidden": f"fewer than {common.MIN_CELL} patients"
                                    if n < common.MIN_CELL else "not computed"}
                continue
            results[name][g] = {"n_real": int(n), **{m: _mean_sd([r[m] for r in runs]) for m in METRICS}}
        c = {}
        for other in ("men", "men_matched"):
            for metric in ("auc_real_vs_synthetic", "ks_mean", "corr_diff_mean"):
                diffs = [m[name]["women"][metric] - m[name][other][metric] for m in per_model
                         if m[name].get("women") is not None and m[name].get(other) is not None]
                c[f"{metric}_women_minus_{other}"] = _mean_sd(diffs)
        contrast[name] = c
    return results, contrast


def run(d, n_models=5, n_syn=1000, seed=1, cond=False, quick=False, log=print):
    X, subtype, female, k = d["X"], d["subtype"], d["female"], d["k"]
    M = np.ones_like(X)
    fit_kw = dict((rq1.QUICK if quick else rq1.LIGHT)["vader"])
    params = dict(tuning.HAHNEL_PPMI_PARAMS)
    keep = G.informative_columns(X)
    log(f"  X {X.shape}, K = {k}, {int(female.sum())} women; {int((~keep).sum())} of {keep.size} (time, feature) "
        "columns are constant in the real data and are dropped")
    names = subtype_names(k)
    w = female == 1
    group_sizes = {names[c]: {"all": int((subtype == c).sum()), "women": int(((subtype == c) & w).sum()),
                              "men": int(((subtype == c) & ~w).sum()),
                              "men_matched": int(((subtype == c) & w).sum())} for c in range(k)}
    group_sizes["all_subtypes"] = {"all": len(X), "women": int(w.sum()), "men": int((~w).sum()),
                                   "men_matched": int(w.sum())}
    per_model, agreements, failures = [], [], []
    for m in range(n_models):
        s = seed + 20_000 + m
        try:
            model = vader.fit(X, M, sex=female if cond else None, cond=cond, n_clusters=k, seed=s, **params, **fit_kw)
        except (FloatingPointError, ValueError, RuntimeError) as e:
            failures.append(f"seed {s}: {type(e).__name__}")
            log(f"  model {m}: fit failed ({type(e).__name__})")
            continue
        res, agree = evaluate_model(model, X, subtype, female, k, keep, n_syn, cond, s)
        if res is None:
            failures.append(f"seed {s}: left a cluster empty")
            log(f"  model {m}: left a cluster empty; skipped")
            continue
        per_model.append(res)
        agreements.append(agree)
        a, b = res["with_noise"]["all_subtypes"]["all"], res["without_noise"]["all_subtypes"]["all"]
        log(f"  model {m}: agreement with consensus {agree:.3f}; all patients: classifier AUC "
            f"{a['auc_real_vs_synthetic']:.3f} with noise / {b['auc_real_vs_synthetic']:.3f} without "
            f"(real vs real {a['auc_real_vs_real']:.3f}); rank real {a['rank_real']}, "
            f"synthetic {a['rank_synthetic']} / {b['rank_synthetic']}")
    if not per_model:
        raise RuntimeError("no VaDER model could be used")
    results, contrast = {}, {}
    for noise_name in NOISE:
        results[noise_name], contrast[noise_name] = aggregate([m[noise_name] for m in per_model], group_sizes)
    return {"variant": "sexvader" if cond else "plain", "k": k, "subtype_names": names,
            "n_patients": int(len(X)), "n_women": int(w.sum()), "n_men": int((~w).sum()),
            "columns": {"used": int(keep.sum()), "dropped_constant": int((~keep).sum()),
                        "note": "flattened (latent time, outcome) columns; the first latent time is 0 by construction"},
            "models": {"requested": n_models, "used": len(per_model), "failures": failures,
                       "agreement_with_consensus": _mean_sd(agreements)},
            "results": results, "women_minus_men": contrast,
            "notes": ["mean and sd are over models trained with different seeds on the same patients (training "
                      "noise only, not a confidence interval)",
                      "auc_real_vs_synthetic: 0.5 = synthetic indistinguishable from real; compare it with "
                      "auc_real_vs_real (random halves of the same real group)",
                      "men_matched: men subsampled to the women's group size, averaged over "
                      f"{N_MATCHED} subsamples, so small-group noise does not count against women",
                      "with_noise adds Gaussian observation noise (per-feature residual SD) as the proposal says; "
                      "without_noise uses the decoder mean. The real input is LTJMM predictions, linear in latent "
                      "time (rank_real = number of outcomes), so noisy synthetic patients are easy to tell apart "
                      "by construction; without_noise is the fairer test of the learned trajectories"]}


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rq1", default=None, help="finished RQ1 run folder (default: $PPMI_RESULTS_DIR/rq1)")
    ap.add_argument("--out", default=None, help="default: $PPMI_RESULTS_DIR/generative_quality[_sexvader]")
    ap.add_argument("--variant", choices=["plain", "sexvader"], default="plain")
    ap.add_argument("--n-models", type=int, default=5)
    ap.add_argument("--n-synthetic", type=int, default=1000, help="synthetic patients per comparison")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--quick", action="store_true", help="tiny settings to check that everything runs")
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.n_models < 1 or args.n_synthetic < 10:
        raise SystemExit("--n-models must be at least 1 and --n-synthetic at least 10")
    folder = common.rq1_dir(args.rq1)
    name = "generative_quality" + ("_sexvader" if args.variant == "sexvader" else "") + ("_quick" if args.quick else "")
    out = results_dir(args.out, name)
    out.mkdir(parents=True, exist_ok=True)
    log = common.make_logger(out, vars(args))
    log(f"1. Loading the RQ1 run in {folder} ...")
    d = common.load_rq1(folder)
    log(f"2. Training {args.n_models} {args.variant} VaDER models and comparing synthetic with real patients ...")
    summary = run(d, n_models=args.n_models, n_syn=args.n_synthetic, seed=args.seed,
                  cond=args.variant == "sexvader", quick=args.quick, log=log)
    summary = {"settings": {"flags": vars(args), "vader_params": dict(tuning.HAHNEL_PPMI_PARAMS),
                            "rq1_folder": folder.name, "ltjmm_rhat_max_all": d["ltjmm_diagnostics"].get("rhat_max_all")},
               **summary}
    common.write_json(out / "summary.json", summary)

    for noise_name in NOISE:
        log(f"\nClassifier AUC, real vs synthetic, {noise_name.replace('_', ' ')} "
            "(0.5 = indistinguishable; real-vs-real noise floor in brackets)")
        for name_, groups in summary["results"][noise_name].items():
            cells = []
            for g in ("all", "women", "men", "men_matched"):
                r = groups.get(g, {})
                a, f = r.get("auc_real_vs_synthetic", {}), r.get("auc_real_vs_real", {})
                if isinstance(a, dict) and a.get("mean") is not None:
                    cells.append(f"{g} {a['mean']:.3f} [{f['mean']:.3f}]" if f.get("mean") is not None
                                 else f"{g} {a['mean']:.3f}")
                else:
                    cells.append(f"{g} n/a")
            log(f"  {name_:<13} " + "; ".join(cells))
    log(f"wrote {out}/summary.json (aggregate only; no synthetic trajectories are saved)")
    return summary


if __name__ == "__main__":
    main()

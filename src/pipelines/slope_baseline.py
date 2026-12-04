"""Is VaDER's fast subtype more than a cut on one slope score? A non-deep baseline on VaDER's own input.

    python -m src.pipelines.slope_baseline [--rq1 DIR] [--rq2 DIR --data-dir DIR] [--seed 1] [--quick] [--out DIR]

Run it in a plain terminal (no AI tools): it reads PATIENT-LEVEL files (ltjmm.npz, subtypes.csv, RQ2's fold fits and
oof_predictions.csv, and with --data-dir the PPMI tables). It writes aggregate numbers only (summary.json, run.log).

Why. The LTJMM is linear in time, so latent_time_scores gives X[i, t, d] = slope[i, d] * (L_t - L_0) / sd_d: each
patient's time shift and every intercept (including the LTJMM's sex covariate) cancel, and VaDER's whole input is
the 7 per-outcome slopes laid out as a straight line over 3 latent times. With a 1-dimensional latent space and
K = 2, VaDER can at most order patients along one learned direction and cut. A linear VAE with a 1-D latent space
recovers the first principal component (probabilistic PCA), so PC1 of the same input is the non-deep counterpart.

Two 1-D scores, both from VaDER's input:
  rate  progression_rate(X, M): the mean scaled slope, the score VaDER's clusters are already named by
  pc1   first principal component of the input (unstandardised, as VaDER sees it), oriented so higher = faster
Two cuts:
  matched  the top share of patients equal to VaDER's fast fraction (tests the ORDER, borrows VaDER's size)
  gmm      a 2-component 1-D Gaussian mixture on the score, cut where the posterior of the upper component
           reaches 0.5 (fully data driven, no VaDER)

Part A, --rq1 (a finished RQ1 run folder; default $PPMI_RESULTS_DIR/rq1). No PPMI tables needed.
  1. Check that the input is a straight line (the first time point is 0 and the third is twice the second).
  2. PC1's share of the variance; correlation of pc1 and rate.
  3. Agreement with VaDER's consensus subtype: AUC of each score for VaDER fast (ranks only, nothing fitted);
     ARI and agreement of each cut; 5-fold cross-validated AUC of a logistic regression on the 7 slopes
     (how close VaDER's split is to a linear cut).
  4. Continuum or groups: BIC of 1-D GMMs with K = 1..4 on pc1, skewness, excess kurtosis and Sarle's bimodality
     coefficient (above 0.555 hints at two modes). BIC also prefers K >= 2 for skewed one-mode data, so read this
     as description, not a test.
  5. By sex: women minus men in mean pc1 (in SD units, patient bootstrap) and in the matched-cut fast share, and
     the share of pc1's variance explained by sex.

Part B, --rq2 DIR and --data-dir DIR (a finished rq2_prognosis run and the PPMI download it used; use the same
PPMI_COHORT). Leakage-free prognosis on RQ2's own folds and patients:
  for each fold, the cached fold<f>/ltjmm.npz (training patients only, asserted) gives the training patients'
  scores; the cut is fitted on training patients only (matched = the fold's VaDER training fast fraction from
  RQ2's summary.json); a logistic regression (RQ2's classifier) is trained to predict the training patients'
  "slope-fast" label from baseline (or baseline + year-1) features; held-out patients get P(slope-fast).
  Pooled out-of-fold AUC against RQ2's rapid label (overall, by sex with the verdict) and paired comparisons on
  the same patients with RQ2's VaDER-subtype probability (p_fast_*) and direct probability (p_rapid_direct_*):
  DeLong test and a 2,000-resample bootstrap interval stratified by sex.
  If slope-fast forecasts decline as well as the VaDER subtype, the deep model adds nothing for prognosis.

Outputs in OUT (default $PPMI_RESULTS_DIR/slope_baseline): summary.json and run.log, aggregate only.
"""
import argparse
import json

import numpy as np
import pandas as pd
from scipy.stats import kurtosis, skew
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import adjusted_rand_score
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.data import ppmi
from src.data import ppmi_config as C
from src.eval.bootstrap import bootstrap_gap
from src.eval.compare import delong_paired, paired_auc_gap
from src.eval.labels import progression_rate
from src.eval.metrics import auc
from src.ltjmm import ltjmm
from src.paths import data_dir, outside_repo, results_dir
from src.pipelines import common
from src.pipelines import rq2_prognosis as rq2

SCORES = ("pc1", "rate")
FEATURE_SETS = {"baseline": ppmi.baseline_features, "followup": ppmi.followup_features}
# (score, cut) pairs scored in part B
PROGNOSIS_RULES = (("pc1", "matched"), ("rate", "matched"), ("pc1", "gmm"))


# ---------------------------------------------------------------------------------------------------------------
# Scores and cuts (fitted on one set of patients, applied to the same or other patients)
# ---------------------------------------------------------------------------------------------------------------
def slopes_of(X):
    """The per-outcome scaled slopes: the last latent time of VaDER's input (the first is all zeros)."""
    return np.asarray(X, dtype=float)[:, -1, :]


def ramp_check(X):
    """How far the input is from a straight line through 0: max |X[:, 0]| and max |X[:, 2] - 2 X[:, 1]|.

    Only meaningful for 3 equally spaced latent times (the RQ1 default -10, 0, +10)."""
    X = np.asarray(X, dtype=float)
    out = {"max_abs_first_time": float(np.nanmax(np.abs(X[:, 0, :])))}
    if X.shape[1] == 3:
        out["max_abs_third_minus_twice_second"] = float(np.nanmax(np.abs(X[:, 2, :] - 2 * X[:, 1, :])))
        out["scale"] = float(np.nanmax(np.abs(X[:, 2, :])))
    return out


class SlopeScores:
    """PC1 of the slopes (fitted on training patients, sign: positively correlated with rate) and rate."""

    def fit(self, S, rate):
        self.pca = PCA(n_components=min(S.shape), random_state=0).fit(S)
        pc1 = self.pca.transform(S)[:, 0]
        self.sign = 1.0 if np.corrcoef(pc1, rate)[0, 1] >= 0 else -1.0
        self.explained = [float(v) for v in self.pca.explained_variance_ratio_]
        return self

    def transform(self, S, rate):
        return {"pc1": self.sign * self.pca.transform(S)[:, 0], "rate": np.asarray(rate, dtype=float)}


def matched_threshold(score, fast_fraction):
    """Threshold that puts the top `fast_fraction` of `score` in the fast group."""
    return float(np.quantile(np.asarray(score, dtype=float), 1 - fast_fraction))


def gmm_threshold(score, seed=0):
    """Cut of a 2-component 1-D GMM: the lowest value between the two means where the upper component's posterior
    reaches 0.5 (a single cut, so the fast group is always the upper tail). Returns (threshold, details)."""
    s = np.asarray(score, dtype=float).reshape(-1, 1)
    g = GaussianMixture(2, n_init=10, random_state=seed).fit(s)
    means = g.means_.ravel()
    lo, hi = int(np.argmin(means)), int(np.argmax(means))
    grid = np.linspace(means[lo], means[hi], 2001).reshape(-1, 1)
    post = g.predict_proba(grid)[:, hi]
    above = np.where(post >= 0.5)[0]
    thr = float(grid[above[0], 0]) if len(above) else float(means.mean())
    return thr, {"means": [float(means[lo]), float(means[hi])], "weights": [float(g.weights_[lo]),
                 float(g.weights_[hi])], "sds": [float(np.sqrt(g.covariances_.ravel()[lo])),
                                                 float(np.sqrt(g.covariances_.ravel()[hi]))]}


def cut(score, threshold):
    return (np.asarray(score, dtype=float) >= threshold).astype(int)


# ---------------------------------------------------------------------------------------------------------------
# Part A
# ---------------------------------------------------------------------------------------------------------------
def bimodality(x):
    """Skewness, excess kurtosis (both bias-corrected) and Sarle's bimodality coefficient."""
    x = np.asarray(x, dtype=float)
    n = len(x)
    g, k = float(skew(x, bias=False)), float(kurtosis(x, bias=False))
    bc = (g ** 2 + 1) / (k + 3 * (n - 1) ** 2 / ((n - 2) * (n - 3)))
    return {"skewness": g, "excess_kurtosis": k, "bimodality_coefficient": float(bc), "bc_threshold": 5 / 9}


def bic_1d(x, ks=(1, 2, 3, 4), seed=0):
    x = np.asarray(x, dtype=float).reshape(-1, 1)
    return [{"k": int(k), "bic": float(GaussianMixture(k, n_init=5, random_state=seed).fit(x).bic(x))} for k in ks]


def linear_separability(S, fast, seed=0):
    """5-fold CV AUC of a (lightly regularised) logistic regression for VaDER fast from the slopes."""
    fast = np.asarray(fast, dtype=int)
    n_splits = int(max(2, min(5, np.bincount(fast).min())))
    model = make_pipeline(StandardScaler(), LogisticRegression(C=10.0, max_iter=5000))
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    p = cross_val_predict(model, S, fast, cv=cv, method="predict_proba")[:, 1]
    return {"cv_auc": auc(fast, p), "n_splits": n_splits}


def agreement(labels, fast):
    return {"fast_fraction": float(np.mean(labels)), "ari_vs_vader": float(adjusted_rand_score(fast, labels)),
            "agreement_vs_vader": float(np.mean(labels == fast))}


def part_a(d, seed, n_boot, log=print):
    X, M, female = d["X"], d["M"], np.asarray(d["female"], dtype=int)
    fast = (np.asarray(d["subtype"]) == d["k"] - 1).astype(int)
    w = female == 1
    S, rate = slopes_of(X), progression_rate(X, M)
    sc = SlopeScores().fit(S, rate)
    scores = sc.transform(S, rate)
    out = {"n_patients": int(len(fast)), "n_women": int(w.sum()), "k": int(d["k"]),
           "vader_fast_fraction": {"all": float(fast.mean()), "women": float(fast[w].mean()),
                                   "men": float(fast[~w].mean())},
           "input_is_straight_line": ramp_check(X),
           "pca_explained_variance_ratio": sc.explained,
           "corr_pc1_rate": float(np.corrcoef(scores["pc1"], scores["rate"])[0, 1])}
    if d["k"] != 2:
        log(f"  note: K = {d['k']}; 'fast' = the fastest cluster vs all others")
    log(f"  input is a straight line: {out['input_is_straight_line']}")
    log(f"  PC1 explains {sc.explained[0]:.3f} of the variance; corr(pc1, rate) {out['corr_pc1_rate']:.3f}")

    out["scores"] = {}
    for name, s in scores.items():
        thr_m = matched_threshold(s, fast.mean())
        thr_g, g_info = gmm_threshold(s, seed)
        res = {"auc_for_vader_fast": auc(fast, s),
               "matched": agreement(cut(s, thr_m), fast),
               "gmm": {**agreement(cut(s, thr_g), fast), "mixture": g_info}}
        out["scores"][name] = res
        log(f"  {name}: AUC for VaDER fast {res['auc_for_vader_fast']:.3f}; matched cut ARI "
            f"{res['matched']['ari_vs_vader']:.3f} (agreement {res['matched']['agreement_vs_vader']:.3f}); "
            f"GMM cut fast {res['gmm']['fast_fraction']:.3f}, ARI {res['gmm']['ari_vs_vader']:.3f}")
    out["linear_separability"] = linear_separability(S, fast, seed)
    log(f"  logistic regression on the 7 slopes, CV AUC for VaDER fast {out['linear_separability']['cv_auc']:.3f}")

    pc1 = scores["pc1"]
    out["continuum"] = {"bic_pc1": bic_1d(pc1, seed=seed), **bimodality(pc1)}
    best = min(out["continuum"]["bic_pc1"], key=lambda r: r["bic"])["k"]
    log(f"  pc1: BIC prefers K = {best}; skewness {out['continuum']['skewness']:.2f}, bimodality coefficient "
        f"{out['continuum']['bimodality_coefficient']:.3f} (> 0.555 hints at two modes)")

    z = (pc1 - pc1.mean()) / pc1.std(ddof=1)
    fast_m = cut(pc1, matched_threshold(pc1, fast.mean()))
    d_sex = float(z[w].mean() - z[~w].mean())
    out["by_sex"] = {
        "pc1_mean_women_minus_men_sd": bootstrap_gap(lambda i: float(np.mean(z[i])), female, n_boot=n_boot, seed=seed),
        "pc1_variance_explained_by_sex": float(d_sex ** 2 * w.mean() * (1 - w.mean()) /
                                               (1 + d_sex ** 2 * w.mean() * (1 - w.mean()))),
        "matched_cut_fast_share_women_minus_men": bootstrap_gap(lambda i: float(np.mean(fast_m[i])), female,
                                                                 n_boot=n_boot, seed=seed),
        "vader_fast_share_women_minus_men": bootstrap_gap(lambda i: float(np.mean(fast[i])), female,
                                                          n_boot=n_boot, seed=seed)}
    g = out["by_sex"]["pc1_mean_women_minus_men_sd"]
    log(f"  by sex: mean pc1 women - men {g['estimate']:+.3f} SD [{g['lower']:+.3f}, {g['upper']:+.3f}]; "
        f"share of pc1 variance explained by sex {out['by_sex']['pc1_variance_explained_by_sex']:.3f}")
    return out


# ---------------------------------------------------------------------------------------------------------------
# Part B
# ---------------------------------------------------------------------------------------------------------------
def prob_name(score, rule, fs):
    return f"p_slopefast_{score}_{rule}_{fs}"


def part_b(rq2_dir, data_folder, seed, n_boot, inner_repeats, log=print):
    rq2_dir = outside_repo(rq2_dir, "RQ2 results folder")
    summ = json.loads((rq2_dir / "summary.json").read_text())
    flags = summ["settings"]["flags"]
    n_folds, fold_seed = int(flags["folds"]), int(flags["seed"])
    latent_times = tuple(summ["settings"]["config"].get("latent_times", common.LATENT_TIMES))
    train_fast = {int(r["fold"]): float(r["train_fast_fraction"]) for r in summ["folds"]}
    oof = pd.read_csv(rq2_dir / "oof_predictions.csv").drop_duplicates(C.ID).set_index(C.ID)

    log(f"  loading PPMI from {data_folder} (cohort {ppmi.active_cohort()})")
    data = ppmi.load(data_folder)
    patients, visits = data["patients"], data["visits"]
    ids = np.asarray(patients.index)
    female = patients["female"].to_numpy(dtype=int)
    if set(ids) != set(oof.index):
        raise SystemExit("the cohort built from --data-dir is not the RQ2 run's cohort (check PPMI_COHORT and the "
                         "download): patient sets differ")
    oof = oof.loc[ids]
    splits = list(StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=fold_seed).split(ids, female))
    fold_of = np.full(len(ids), -1)
    for f, (_, te) in enumerate(splits):
        fold_of[te] = f
    if not np.array_equal(fold_of, oof["fold"].to_numpy(dtype=int)):
        raise SystemExit("recomputed folds do not match the RQ2 run's fold column")

    probs = {prob_name(s, r, fs): np.full(len(ids), np.nan) for s, r in PROGNOSIS_RULES for fs in FEATURE_SETS}
    folds_out = []
    for f, (tr, te) in enumerate(splits):
        res = ltjmm.LTJMMResult.load(rq2_dir / f"fold{f}" / "ltjmm.npz")
        subj = np.asarray(res.subjects)
        assert not set(subj) & set(ids[te]), "a held-out patient is in the fold's LTJMM fit"
        assert set(subj) <= set(ids[tr])
        X, M, _ = ltjmm.latent_time_scores(res, latent_times)
        S, rate = slopes_of(X), progression_rate(X, M)
        scores = SlopeScores().fit(S, rate).transform(S, rate)
        row = {"fold": f, "n_train_ltjmm": int(len(subj)), "vader_train_fast_fraction": train_fast[f]}
        F_tr = {fs: fn(visits, subj) for fs, fn in FEATURE_SETS.items()}
        F_te = {fs: fn(visits, ids[te]) for fs, fn in FEATURE_SETS.items()}
        for s_name, rule in PROGNOSIS_RULES:
            s = scores[s_name]
            thr = matched_threshold(s, train_fast[f]) if rule == "matched" else gmm_threshold(s, seed)[0]
            y = cut(s, thr)
            row[f"train_fast_fraction_{s_name}_{rule}"] = float(y.mean())
            for fs in FEATURE_SETS:
                clf = rq2._fit_classifier(F_tr[fs], y, inner_repeats, seed)
                probs[prob_name(s_name, rule, fs)][te] = clf.predict_proba(F_te[fs])[:, 1]
        folds_out.append(row)
        log(f"  fold {f}: {len(subj)} training patients in LTJMM, VaDER fast {train_fast[f]:.3f}, "
            f"pc1 GMM-cut fast {row['train_fast_fraction_pc1_gmm']:.3f}")

    rapid = oof["rapid"].to_numpy(dtype=float)
    s = ~np.isnan(rapid)
    ref = {f"p_fast_{fs}": oof[f"p_fast_{fs}"].to_numpy(dtype=float) for fs in FEATURE_SETS}
    ref.update({f"p_rapid_direct_{fs}": oof[f"p_rapid_direct_{fs}"].to_numpy(dtype=float) for fs in FEATURE_SETS})
    allp = {**probs, **ref}
    pooled = rq2.pooled_metrics(rapid[s], female[s], {n: p[s] for n, p in allp.items()}, seed=seed)
    paired = {}
    for s_name, rule in PROGNOSIS_RULES:
        for fs in FEATURE_SETS:
            mine = probs[prob_name(s_name, rule, fs)][s]
            for other in (f"p_fast_{fs}", f"p_rapid_direct_{fs}"):
                key = f"{prob_name(s_name, rule, fs)}_minus_{other}"
                paired[key] = {"delong": delong_paired(rapid[s], mine, ref[other][s]),
                               "bootstrap": paired_auc_gap(rapid[s], mine, ref[other][s], strata=female[s],
                                                           n_boot=n_boot, seed=seed),
                               "corr_with_other": float(np.corrcoef(mine, ref[other][s])[0, 1])}
    log("  pooled out-of-fold AUC for later rapid progression:")
    for n, m in pooled.items():
        log(f"    {n:<40} {m['auc_overall']:.3f} (women {m['auc_women']:.3f}, men {m['auc_men']:.3f}; "
            f"{m['gap_women_minus_men']['verdict']})")
    for k, v in paired.items():
        b = v["bootstrap"]
        log(f"    {k}: {b['estimate']:+.3f} [{b['lower']:+.3f}, {b['upper']:+.3f}], DeLong p {v['delong']['p']:.3f}")
    return {"rq2_folder": rq2_dir.name, "n_folds": n_folds, "fold_seed": fold_seed,
            "n_scored": int(s.sum()), "n_rapid": int(np.nansum(rapid)), "folds": folds_out,
            "pooled": pooled, "paired": paired}


# ---------------------------------------------------------------------------------------------------------------
def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rq1", default=None, help="finished RQ1 run folder (default: $PPMI_RESULTS_DIR/rq1)")
    ap.add_argument("--rq2", default=None, help="finished rq2_prognosis folder; needs --data-dir (part B)")
    ap.add_argument("--data-dir", default=None, help="PPMI download used by the RQ2 run (part B)")
    ap.add_argument("--skip-rq1", action="store_true", help="part B only")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--quick", action="store_true", help="fewer bootstrap resamples and inner CV repeats")
    ap.add_argument("--out", default=None, help="default: $PPMI_RESULTS_DIR/slope_baseline")
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.rq2 and not args.data_dir:
        raise SystemExit("--rq2 needs --data-dir (the PPMI download the RQ2 run used)")
    if args.skip_rq1 and not args.rq2:
        raise SystemExit("--skip-rq1 leaves nothing to do without --rq2")
    out = results_dir(args.out, "slope_baseline" + ("_quick" if args.quick else ""))
    out.mkdir(parents=True, exist_ok=True)
    log = common.make_logger(out, vars(args))
    n_boot = 200 if args.quick else 2000
    summary = {"settings": {"flags": vars(args), "n_boot": n_boot}}
    if not args.skip_rq1:
        folder = common.rq1_dir(args.rq1)
        log(f"A. VaDER's subtype vs 1-D slope scores ({folder}) ...")
        summary["settings"]["rq1_folder"] = folder.name
        summary["part_a"] = part_a(common.load_rq1(folder), args.seed, n_boot, log=log)
        common.write_json(out / "summary.json", summary)
    if args.rq2:
        log(f"B. Leakage-free prognosis on the RQ2 folds ({args.rq2}) ...")
        summary["part_b"] = part_b(args.rq2, data_dir(args.data_dir), args.seed, n_boot,
                                   inner_repeats=2 if args.quick else 5, log=log)
    common.write_json(out / "summary.json", summary)
    log(f"wrote {out}/summary.json (aggregate only)")
    return summary


if __name__ == "__main__":
    main()

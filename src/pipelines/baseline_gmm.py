"""Baseline (a) of the proposal: a Gaussian mixture model on baseline-visit features (no deep model, no LTJMM).

    python -m src.pipelines.baseline_gmm [--k 2] [--folds 5] [--n-boot 200] [--seed 1] [--rq1 DIR]
                                         [--rq2-oof PATH] [--quick] [--data-dir DIR] [--out DIR]

Run it in a plain terminal (no AI tools: it reads PPMI data). Minutes, no Stan.

Features: the six baseline predictors of Hahnel et al. (UPDRS I-III, PIGD, MoCA, SCOPA-AUT; ppmi_config
BASELINE_PREDICTORS), median-imputed and standardised; full-covariance GMM, 10 initialisations. Clusters are
ordered by a severity score (mean of the standardised features, MoCA sign-flipped), so the last cluster is
"severe" (the GMM counterpart of VaDER's fast subtype and the rule-based diffuse malignant subtype).

  1. K: BIC for K = 2..5 (reported); the analyses use --k (default 2, as VaDER).
  2. Sex: share of women and men in the severe cluster, women minus men with a 2,000-resample interval
     (as RQ4 does for the rule-based and VaDER subtypes).
  3. Agreement with VaDER (needs --rq1, default $PPMI_RESULTS_DIR/rq1 if it exists): ARI and cross-table.
  4. Stability over patient bootstrap resamples (stratified by sex), by sex with the +/-0.10 verdict, the same
     measure as src/pipelines/stability_bootstrap.py for VaDER.
  5. Shallow vs deep on the SAME input (needs --rq1): a GMM on the LTJMM progression scores that VaDER sees.
     The LTJMM is linear in time, so the -10-year column is all zeros and the +10-year column is exactly twice
     the 0-year one: the whole input is the 7 per-outcome slopes (scaled). The GMM uses the +10-year column.
     If it reproduces the VaDER split, the deep model adds little to the subtypes themselves.
  6. Prognosis, leakage-free like RQ2: the same 5 sex-stratified folds as rq2_prognosis (same seed, same
     patients), GMM fitted on the training patients' baseline (or baseline + year-1) features, held-out patients
     get P(severe cluster); scored against the same rapid-progression label (top quartile of annualised UPDRS
     II + III change at 24-48 months). Next to it a direct logistic model on the same folds, and, with
     --rq2-oof, RQ2's out-of-fold VaDER-subtype probabilities on the same patients (paired DeLong tests).

Outputs in OUT (default $PPMI_RESULTS_DIR/baseline_gmm): summary.json (aggregate), run.log,
gmm_labels.csv and oof_gmm.csv (PATIENT-LEVEL: never commit or share).
"""
import argparse
import os

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import adjusted_rand_score
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.data import ppmi
from src.data import ppmi_config as C
from src.eval.bootstrap import gap_with_verdict
from src.eval.compare import delong_paired
from src.eval.crossfit import rapid_progression
from src.eval.labels import order_by_progression, progression_rate
from src.eval.stability import bootstrap_label_runs, bootstrap_stability
from src.paths import data_dir, outside_repo, results_dir
from src.pipelines import common
from src.pipelines import rq2_prognosis as rq2
from src.pipelines.rq4_rule_based import rate_gap

FEATURES = list(C.BASELINE_PREDICTORS)
SIGN = np.array([-1.0 if f == "moca" else 1.0 for f in FEATURES])      # higher = worse for every feature


class SeverityGMM:
    """Impute + standardise + GMM; clusters renumbered 0..K-1 from mildest to most severe on the training data.

    `signs` (per feature, +1 if higher is worse) defines the severity score. Fit on training patients only."""

    def __init__(self, k=2, seed=0, signs=None, n_init=10):
        self.k, self.seed, self.signs, self.n_init = k, seed, signs, n_init

    def fit(self, F):
        F = np.asarray(F, dtype=float)
        # keep_empty_features: a column with no values (e.g. a predictor never recorded at V04) stays as a constant
        # column, so the feature order and the severity signs still line up
        self.prep = Pipeline([("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
                              ("scale", StandardScaler())]).fit(F)
        Z = self.prep.transform(F)
        self.gmm = GaussianMixture(self.k, covariance_type="full", n_init=self.n_init, reg_covar=1e-4,
                                   random_state=self.seed).fit(Z)
        raw = self.gmm.predict(Z)
        sev = self.severity(F)
        means = np.array([sev[raw == c].mean() if np.any(raw == c) else -np.inf for c in range(self.k)])
        self.order = np.argsort(np.argsort(means, kind="stable"), kind="stable")   # raw cluster -> rank
        self.n_used = int(len(np.unique(raw)))
        return self

    def severity(self, F):
        Z = self.prep.transform(np.asarray(F, dtype=float))
        s = np.ones(Z.shape[1]) if self.signs is None else np.asarray(self.signs, dtype=float)
        return (Z * s).mean(axis=1)

    def predict(self, F):
        return self.order[self.gmm.predict(self.prep.transform(np.asarray(F, dtype=float)))]

    def predict_proba(self, F):
        """(N, K) probabilities with columns in severity order (last column = most severe)."""
        p = self.gmm.predict_proba(self.prep.transform(np.asarray(F, dtype=float)))
        out = np.empty_like(p)
        out[:, self.order] = p
        return out


def bic_table(F, ks, seed):
    rows = []
    for k in ks:
        m = SeverityGMM(k, seed).fit(F)
        rows.append({"k": int(k), "bic": float(m.gmm.bic(m.prep.transform(F))), "clusters_used": m.n_used})
    return rows


def crosstab(a, a_name, b, b_name):
    t = pd.crosstab(pd.Series(a, name=a_name), pd.Series(b, name=b_name))
    return {f"{a_name}_{i}": {f"{b_name}_{j}": common.small(t.loc[i, j]) for j in t.columns} for i in t.index}


def gmm_on_ltjmm_scores(d, seed):
    """GMM on the VaDER input (its last latent time; the others are 0 or proportional to it), K = the RQ1 K,
    ordered by progression rate like VaDER."""
    X, M = d["X"], d["M"]
    flat = X[:, -1, :]
    gmm = GaussianMixture(d["k"], covariance_type="full", n_init=10, reg_covar=1e-4, random_state=seed).fit(flat)
    lab = order_by_progression(gmm.predict(flat), progression_rate(X, M))
    w = d["female"] == 1
    fast = lab == d["k"] - 1
    return {"ari_vs_vader": float(adjusted_rand_score(d["subtype"], lab)),
            "fast_fraction": {"all": float(fast.mean()), "women": float(fast[w].mean()), "men": float(fast[~w].mean())},
            "vader_fast_fraction": {"all": float((d["subtype"] == d["k"] - 1).mean())},
            "crosstab": crosstab(lab, "gmm", d["subtype"], "vader")}


def crossfit(F_sets, ids, female, change, k, folds, seed, inner_repeats=5, log=print):
    """Out-of-fold P(severe GMM cluster) and P(rapid) from a direct logistic model, per feature set, on the RQ2 folds.

    The direct model's training labels use the top-quartile cut-off of the TRAINING patients' change only, so no
    held-out outcome enters training (the scoring label is the cohort-wide definition, as in RQ2)."""
    change = np.asarray(change, dtype=float)
    has = ~np.isnan(change)
    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    oof = {f"p_severe_gmm_{fs}": np.full(len(ids), np.nan) for fs in F_sets}
    oof.update({f"p_rapid_direct_{fs}": np.full(len(ids), np.nan) for fs in F_sets})
    fold_of = np.full(len(ids), -1)
    for f, (tr, te) in enumerate(skf.split(ids, female)):
        fold_of[te] = f
        tr_out = tr[has[tr]]
        in_train = np.zeros(len(ids), dtype=bool)
        in_train[tr] = True
        rapid = rapid_progression(change, train_mask=in_train)
        for fs, F in F_sets.items():
            m = SeverityGMM(k, seed + f, signs=fs_signs(fs)).fit(F[tr])
            oof[f"p_severe_gmm_{fs}"][te] = m.predict_proba(F[te])[:, -1]
            clf = rq2._fit_classifier(F[tr_out], rapid[tr_out], inner_repeats, seed)
            oof[f"p_rapid_direct_{fs}"][te] = clf.predict_proba(F[te])[:, 1]
        log(f"  fold {f}: {len(tr)} training, {len(te)} held out")
    return oof, fold_of


def fs_signs(fs):
    """Severity signs for a feature set: baseline values, or [baseline, year-1 change] pairs for followup."""
    return SIGN if fs == "baseline" else np.repeat(SIGN, 2)


def paired(rapid, a, b):
    return {"delong": delong_paired(rapid, a, b)}


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--k", type=int, default=2)
    ap.add_argument("--ks", type=int, nargs="+", default=[2, 3, 4, 5], help="K values for the BIC table")
    ap.add_argument("--folds", type=int, default=5, help="must match the RQ2 run to share its folds")
    ap.add_argument("--n-boot", type=int, default=200, help="bootstrap refits for stability")
    ap.add_argument("--seed", type=int, default=1, help="must match the RQ2 run to share its folds")
    ap.add_argument("--rq1", default=None, help="RQ1 run folder (default $PPMI_RESULTS_DIR/rq1 if it exists)")
    ap.add_argument("--rq2-oof", default=None, help="RQ2 oof_predictions.csv for paired comparisons")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--out", default=None)
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.k < 2:
        raise SystemExit("--k must be at least 2")
    folder = data_dir(args.data_dir)
    out = results_dir(args.out, "baseline_gmm" + ("_quick" if args.quick else ""))
    out.mkdir(parents=True, exist_ok=True)
    log = common.make_logger(out, vars(args))
    n_boot = 5 if args.quick else args.n_boot
    n_gap = 200 if args.quick else 2000

    log(f"1. Loading PPMI from {folder} ...")
    data = ppmi.load(folder)
    patients, visits = data["patients"], data["visits"]
    ids = np.asarray(patients.index)
    female = patients["female"].to_numpy(dtype=int)
    w = female == 1
    F = ppmi.baseline_features(visits, ids, FEATURES)
    F_fu = ppmi.followup_features(visits, ids, FEATURES)
    summary = {"n_patients": int(len(ids)), "n_women": int(w.sum()), "features": FEATURES, "k": args.k,
               "n_missing_baseline_values": {f: int(np.isnan(F[:, j]).sum()) for j, f in enumerate(FEATURES)}}

    log("2. GMM on baseline features (full cohort) ...")
    summary["bic"] = bic_table(F, args.ks, args.seed)
    for r in summary["bic"]:
        log(f"  K={r['k']}: BIC {r['bic']:.1f} (clusters used {r['clusters_used']})")
    model = SeverityGMM(args.k, args.seed, signs=SIGN).fit(F)
    labels = model.predict(F)
    severe = (labels == args.k - 1).astype(float)
    summary["cluster_sizes"] = {str(c): {"all": common.small((labels == c).sum()),
                                         "women": common.small(((labels == c) & w).sum()),
                                         "men": common.small(((labels == c) & ~w).sum())} for c in range(args.k)}
    summary["cluster_means_standardised"] = {
        str(c): {f: float(v) for f, v in zip(FEATURES, model.prep.transform(F)[labels == c].mean(axis=0))}
        for c in range(args.k) if (labels == c).sum() >= common.MIN_CELL}
    summary["sex"] = rate_gap(severe, female, n_gap, args.seed)
    g = summary["sex"]
    log(f"  severe cluster: {int(severe.sum())} patients; women {g['women_severe_%']} %, men {g['men_severe_%']} %, "
        f"women - men {g['estimate']:+.3f} [{g['lower']:+.3f}, {g['upper']:+.3f}]")

    log(f"3. Bootstrap stability ({n_boot} refits) ...")

    def fit_predict(Fa, _Ma, kk, s):
        m = SeverityGMM(kk, s, signs=SIGN, n_init=3 if args.quick else 10).fit(Fa)
        return lambda Fb, _Mb: m.predict(Fb)

    sev_score = model.severity(F)
    lab_runs, in_bag, notes = bootstrap_label_runs(F, np.ones_like(F), args.k, fit_predict, n_boot, sev_score,
                                                   strata=female, seed=args.seed)
    ref = order_by_progression(labels, sev_score)
    st = bootstrap_stability(ref, lab_runs, in_bag)
    summary["bootstrap_stability"] = {"n_runs_ok": st["n_runs"], "failures": notes[:10]}
    for key in ("all", "oob"):
        v = st[key]
        summary["bootstrap_stability"][key] = {
            "all": float(np.nanmean(v)), "women": float(np.nanmean(v[w])), "men": float(np.nanmean(v[~w])),
            "gap_women_minus_men": gap_with_verdict(lambda i, v=v: float(np.nanmean(v[i])), female, seed=args.seed,
                                                    n_boot=n_gap)}
    s_all = summary["bootstrap_stability"]["all"]
    log(f"  stability women {s_all['women']:.3f}, men {s_all['men']:.3f}, verdict {s_all['gap_women_minus_men']['verdict']}")

    rq1_folder = None
    default_rq1 = os.path.join(common.results_base(), "rq1")
    if args.rq1 or outside_repo(default_rq1, "RQ1 results folder").is_dir():
        rq1_folder = common.rq1_dir(args.rq1)
    if rq1_folder is not None:
        log(f"4-5. Agreement with VaDER ({rq1_folder}) ...")
        d = common.load_rq1(rq1_folder)
        vader = pd.Series(d["subtype"], index=d["subjects"]).reindex(ids).to_numpy(dtype=float)
        both = ~np.isnan(vader)
        summary["vs_vader"] = {
            "n_both": int(both.sum()),
            "ari": float(adjusted_rand_score(vader[both].astype(int), labels[both])),
            "crosstab": crosstab(labels[both], "gmm", vader[both].astype(int), "vader"),
            "vader_sex_same_patients": rate_gap((vader[both] == d["k"] - 1).astype(float), female[both], n_gap,
                                                args.seed)}
        summary["gmm_on_ltjmm_scores"] = gmm_on_ltjmm_scores(d, args.seed)
        log(f"  ARI GMM(baseline) vs VaDER {summary['vs_vader']['ari']:.3f}; GMM on the VaDER input vs VaDER "
            f"{summary['gmm_on_ltjmm_scores']['ari_vs_vader']:.3f}")
    else:
        log("4-5. No RQ1 run folder: skipping the VaDER comparisons")

    common.write_json(out / "summary.json", summary)          # steps 1-5 are kept even if step 6 fails
    log(f"6. Cross-fitted prognosis on the RQ2 folds ({args.folds} folds, seed {args.seed}) ...")
    change, _ = ppmi.later_decline(visits, ids)
    rapid = rapid_progression(change)                          # scoring label: the cohort-wide definition
    has = ~np.isnan(change)
    oof, fold_of = crossfit({"baseline": F, "followup": F_fu}, ids, female, change, args.k, args.folds,
                            args.seed, inner_repeats=2 if args.quick else 5, log=log)
    s = has
    summary["prognosis"] = {"n_scored": int(s.sum()), "n_rapid": int(np.nansum(rapid)),
                            "pooled": rq2.pooled_metrics(rapid[s], female[s], {n: p[s] for n, p in oof.items()},
                                                         seed=args.seed)}
    comparisons = {fs: {"gmm_minus_direct": paired(rapid[s], oof[f"p_severe_gmm_{fs}"][s],
                                                   oof[f"p_rapid_direct_{fs}"][s])}
                   for fs in ("baseline", "followup")}
    if args.rq2_oof:
        r2 = pd.read_csv(outside_repo(args.rq2_oof, "RQ2 predictions file")).drop_duplicates(C.ID).set_index(C.ID)
        for fs in ("baseline", "followup"):
            p_vader = r2[f"p_fast_{fs}"].reindex(ids).to_numpy(dtype=float)
            ok = s & ~np.isnan(p_vader)
            comparisons[fs]["gmm_minus_vader_subtype"] = {"n": int(ok.sum()), **paired(
                rapid[ok], oof[f"p_severe_gmm_{fs}"][ok], p_vader[ok])}
    summary["prognosis"]["paired"] = comparisons
    for n, m in summary["prognosis"]["pooled"].items():
        log(f"  {n:<26} AUC {m['auc_overall']:.3f} (women {m['auc_women']:.3f}, men {m['auc_men']:.3f}), "
            f"{m['gap_women_minus_men']['verdict']}")
    for fs, c in comparisons.items():
        for name, r in c.items():
            log(f"  {fs}: {name} {r['delong']['difference']:+.3f} (DeLong p {r['delong']['p']:.3f})")

    common.write_json(out / "summary.json", summary)
    pd.DataFrame({C.ID: ids, "female": female, "gmm_cluster": labels}).to_csv(out / "gmm_labels.csv", index=False)
    pd.DataFrame({C.ID: ids, "fold": fold_of, "female": female, "rapid": rapid, **oof}).to_csv(
        out / "oof_gmm.csv", index=False)
    log(f"wrote {out}/summary.json (aggregate), gmm_labels.csv and oof_gmm.csv (patient level: do not share)")
    return summary


if __name__ == "__main__":
    main()

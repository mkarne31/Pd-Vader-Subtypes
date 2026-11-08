"""Detectable-gap simulation: which women-minus-men AUC gaps can a cohort of this size detect?

No PPMI data. For each sex, classifier scores are drawn from a binormal model (non-fast ~ N(0, 1),
fast ~ N(d, 1)), which gives AUC = Phi(d / sqrt 2). Each simulated cohort then goes through the
same rule as the real analysis: a 95% percentile interval from a patient bootstrap stratified by
sex, judged against the pre-set +/-0.10 margin (src/eval/bootstrap.verdict).

This leaves out the extra noise of fitting the classifier inside cross-validation, so real
intervals are at least as wide as the simulated ones: the simulation is optimistic.
"""
import numpy as np
from scipy.stats import norm, rankdata

from src.eval.bootstrap import MARGIN, verdict


def separation(target_auc):
    """Binormal mean shift d that gives the target AUC."""
    return float(np.sqrt(2) * norm.ppf(target_auc))


def draw_group(rng, n, n_fast, target_auc):
    y = np.zeros(n, dtype=int)
    y[:n_fast] = 1
    s = rng.normal(size=n) + separation(target_auc) * y
    return s, y


def auc_rows(scores, labels):
    """AUC of each row (Mann-Whitney with average ranks for ties). NaN if a row lacks a class."""
    scores, labels = np.atleast_2d(scores), np.atleast_2d(labels)
    ranks = rankdata(scores, axis=1)
    n1 = labels.sum(axis=1)
    n0 = labels.shape[1] - n1
    with np.errstate(invalid="ignore", divide="ignore"):
        a = ((ranks * labels).sum(axis=1) - n1 * (n1 + 1) / 2) / (n1 * n0)
    return np.where((n1 > 0) & (n0 > 0), a, np.nan)


def boot_aucs(rng, s, y, n_boot):
    idx = rng.integers(0, len(s), size=(n_boot, len(s)))
    return auc_rows(s[idx], y[idx])


def one_cohort(rng, women, men, auc_men, gap, n_boot=1000, level=0.95, margin=MARGIN):
    """women / men = (n, n_fast). Returns the observed gap, its interval and the verdict."""
    sw, yw = draw_group(rng, *women, auc_men + gap)
    sm, ym = draw_group(rng, *men, auc_men)
    est = auc_rows(sw, yw)[0] - auc_rows(sm, ym)[0]
    gaps = boot_aucs(rng, sw, yw, n_boot) - boot_aucs(rng, sm, ym, n_boot)
    lo, hi = np.nanpercentile(gaps, [100 * (1 - level) / 2, 100 * (1 + level) / 2])
    return {"estimate": float(est), "lower": float(lo), "upper": float(hi),
            "verdict": verdict(lo, hi, margin)}


def simulate(gaps, women, men, auc_men=0.72, n_sims=400, n_boot=1000, margin=MARGIN, seed=0):
    """For each true gap: share of cohorts with each verdict, mean interval half-width, share whose
    interval excludes 0, and the mean observed gap."""
    rng = np.random.default_rng(seed)
    rows = []
    for g in gaps:
        res = [one_cohort(rng, women, men, auc_men, g, n_boot=n_boot, margin=margin) for _ in range(n_sims)]
        v = np.array([r["verdict"] for r in res])
        lo = np.array([r["lower"] for r in res])
        hi = np.array([r["upper"] for r in res])
        rows.append({"true_gap": float(g), "auc_men": auc_men, "auc_women": auc_men + g,
                     "n_women": women[0], "n_fast_women": women[1], "n_men": men[0], "n_fast_men": men[1],
                     "equal_%": 100 * float(np.mean(v == "equal")),
                     "different_%": 100 * float(np.mean(v == "different")),
                     "inconclusive_%": 100 * float(np.mean(v == "inconclusive")),
                     "excludes_0_%": 100 * float(np.mean((lo > 0) | (hi < 0))),
                     "mean_half_width": float(np.mean((hi - lo) / 2)),
                     "mean_estimate": float(np.mean([r["estimate"] for r in res]))})
    return rows


def scaled(group, factor):
    """(n, n_fast) scaled by `factor`, keeping the share of fast patients."""
    n, k = group
    return (int(round(n * factor)), int(round(k * factor)))

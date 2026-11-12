"""Comparing two probability scores on the same patients (RQ2: subtype-mediated vs direct prediction), and
calibration summaries.

  delong_paired       DeLong et al. (1988) test of AUC(p1) - AUC(p2) on the same patients (correlated ROC curves)
  paired_auc_gap      the same difference with a patient-bootstrap percentile interval (stratified, e.g. by sex)
  calibration_table   predicted vs observed risk in quantile bins (aggregate counts only)
  risk_by_class       outcome rate among patients with p >= threshold vs below (for scores of ANOTHER target,
                      such as P(fast subtype), where calibration against the outcome means nothing)
"""
import numpy as np
from scipy.stats import norm

from .metrics import auc, calibration


def _clean(y, *ps):
    y = np.asarray(y, dtype=float)
    ps = [np.asarray(p, dtype=float) for p in ps]
    ok = ~np.isnan(y)
    for p in ps:
        ok &= ~np.isnan(p)
    return (y[ok].astype(int), *[p[ok] for p in ps])


def _components(y, p):
    """DeLong structural components: V10 per positive and V01 per negative (Mann-Whitney kernel, ties = 1/2)."""
    a = p[y == 1][:, None]
    b = p[y == 0][None, :]
    psi = (a > b) + 0.5 * (a == b)
    return psi.mean(axis=1), psi.mean(axis=0)


def delong_paired(y, p1, p2):
    """AUC of p1 and p2, their difference, its DeLong standard error and two-sided p-value."""
    y, p1, p2 = _clean(y, p1, p2)
    n1, n0 = int((y == 1).sum()), int((y == 0).sum())
    if n1 < 2 or n0 < 2:
        return {"auc_1": float("nan"), "auc_2": float("nan"), "difference": float("nan"), "se": float("nan"),
                "z": float("nan"), "p": float("nan"), "n_pos": n1, "n_neg": n0}
    v10_1, v01_1 = _components(y, p1)
    v10_2, v01_2 = _components(y, p2)
    a1, a2 = float(v10_1.mean()), float(v10_2.mean())
    s10 = np.cov(np.vstack([v10_1, v10_2]))
    s01 = np.cov(np.vstack([v01_1, v01_2]))
    s = s10 / n1 + s01 / n0
    var = float(s[0, 0] + s[1, 1] - 2 * s[0, 1])
    diff = a1 - a2
    if var <= 0:
        z, p = (0.0, 1.0) if diff == 0 else (float("inf") * np.sign(diff), 0.0)
    else:
        z = diff / np.sqrt(var)
        p = float(2 * norm.sf(abs(z)))
    return {"auc_1": a1, "auc_2": a2, "difference": diff, "se": float(np.sqrt(max(var, 0.0))),
            "z": float(z), "p": p, "n_pos": n1, "n_neg": n0}


def paired_auc_gap(y, p1, p2, strata=None, n_boot=2000, level=0.95, seed=0):
    """AUC(p1) - AUC(p2) with a percentile interval from patient bootstrap resamples (within `strata`)."""
    y = np.asarray(y, dtype=float)
    p1, p2 = np.asarray(p1, dtype=float), np.asarray(p2, dtype=float)
    strata = np.zeros(len(y), dtype=int) if strata is None else np.asarray(strata)
    rng = np.random.default_rng(seed)
    groups = [np.where(strata == s)[0] for s in np.unique(strata)]
    est = auc(y, p1) - auc(y, p2)
    diffs = np.empty(n_boot)
    for b in range(n_boot):
        i = np.concatenate([rng.choice(g, len(g)) for g in groups])
        diffs[b] = auc(y[i], p1[i]) - auc(y[i], p2[i])
    lo, hi = np.nanpercentile(diffs, [100 * (1 - level) / 2, 100 * (1 + level) / 2])
    return {"estimate": float(est), "lower": float(lo), "upper": float(hi),
            "share_of_resamples_above_0": float(np.nanmean(diffs > 0)),
            "n_failed_resamples": int(np.isnan(diffs).sum())}


def calibration_table(y, p, n_bins=5):
    """Quantile bins of p: patients, mean predicted risk and observed rate per bin (aggregate)."""
    y, p = _clean(y, p)
    if len(y) == 0:
        return []
    edges = np.unique(np.quantile(p, np.linspace(0, 1, n_bins + 1)))
    bins = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, len(edges) - 2) if len(edges) > 1 \
        else np.zeros(len(p), dtype=int)
    rows = []
    for b in np.unique(bins):
        sel = bins == b
        rows.append({"bin": int(b), "n": int(sel.sum()), "mean_predicted": float(p[sel].mean()),
                     "observed_rate": float(y[sel].mean())})
    return rows


def calibration_summary(y, p, n_bins=5):
    """Brier score, calibration intercept and slope, mean predicted vs observed rate, and the bin table."""
    y_, p_ = _clean(y, p)
    out = calibration(y_, p_)
    out.update({"mean_predicted": float(p_.mean()) if len(p_) else float("nan"),
                "observed_rate": float(y_.mean()) if len(y_) else float("nan"),
                "n": int(len(y_)), "bins": calibration_table(y_, p_, n_bins)})
    return out


def risk_by_class(y, p, threshold=0.5):
    """Outcome rate among patients with p >= threshold vs p < threshold, and their ratio."""
    y, p = _clean(y, p)
    hi = p >= threshold
    r_hi = float(y[hi].mean()) if hi.any() else float("nan")
    r_lo = float(y[~hi].mean()) if (~hi).any() else float("nan")
    return {"threshold": threshold, "n_high": int(hi.sum()), "n_low": int((~hi).sum()),
            "rate_high": r_hi, "rate_low": r_lo,
            "risk_ratio": r_hi / r_lo if r_lo and np.isfinite(r_lo) and r_lo > 0 else float("nan")}

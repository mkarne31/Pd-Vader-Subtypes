"""Women-minus-men gaps with patient-bootstrap intervals, and the pre-set +/-0.10 margin rule
from the proposal: equal if the whole interval is inside the margin, different if it is entirely
outside, inconclusive otherwise."""
import numpy as np

MARGIN = 0.10


def bootstrap_gap(metric, group, n_boot=2000, level=0.95, seed=0):
    """metric(idx) -> value computed on the patients `idx`.

    group: (N,) array, 1 = women, 0 = men. Patients are resampled with replacement within each
    group, so group sizes stay fixed (bootstrap stratified by sex).
    Returns the estimate, the percentile interval, and the group sizes.
    """
    rng = np.random.default_rng(seed)
    g = np.asarray(group)
    women, men = np.where(g == 1)[0], np.where(g == 0)[0]
    estimate = metric(women) - metric(men)
    gaps = np.array([metric(rng.choice(women, len(women))) - metric(rng.choice(men, len(men)))
                     for _ in range(n_boot)])
    lo, hi = np.nanpercentile(gaps, [100 * (1 - level) / 2, 100 * (1 + level) / 2])
    return {"estimate": float(estimate), "lower": float(lo), "upper": float(hi),
            "n_women": int(len(women)), "n_men": int(len(men)),
            "n_failed_resamples": int(np.isnan(gaps).sum())}


def verdict(lower, upper, margin=MARGIN):
    """'equal', 'different' or 'inconclusive' for an interval of the women-minus-men gap."""
    if -margin <= lower and upper <= margin:
        return "equal"
    if lower > margin or upper < -margin:
        return "different"
    return "inconclusive"


def gap_with_verdict(metric, group, margin=MARGIN, **kwargs):
    out = bootstrap_gap(metric, group, **kwargs)
    out["margin"] = margin
    out["verdict"] = verdict(out["lower"], out["upper"], margin)
    return out

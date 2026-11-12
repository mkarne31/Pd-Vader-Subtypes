"""Stability = how often a patient lands in the same subtype across reruns (different random
seeds or patient bootstrap resamples), after matching labels across runs."""
import itertools

import numpy as np
from sklearn.metrics import adjusted_rand_score

from .labels import match_labels


def per_patient_stability(reference, label_runs):
    """For each patient, the share of runs that give the same subtype as `reference`.

    Every run must assign every patient (refit on a resample, then predict on all patients).
    Runs may use NaN or -1 for patients they did not assign; those runs are skipped for that patient.
    """
    ref = np.asarray(reference, dtype=int)
    K = int(ref.max()) + 1
    agree, counted = np.zeros(len(ref)), np.zeros(len(ref))
    for lab in label_runs:
        lab = np.asarray(lab, dtype=float)
        ok = np.isfinite(lab) & (lab >= 0)
        if not ok.any():
            continue
        lab_ok = lab[ok].astype(int)
        matched = match_labels(ref[ok], lab_ok, n_clusters=max(K, int(lab_ok.max()) + 1))
        agree[ok] += matched == ref[ok]
        counted[ok] += 1
    with np.errstate(invalid="ignore"):
        return agree / counted


def pairwise_ari(label_runs):
    """Mean and SD of the adjusted Rand index over all pairs of runs (label numbering does not matter)."""
    aris = [adjusted_rand_score(a, b) for a, b in itertools.combinations(label_runs, 2)]
    return float(np.mean(aris)), float(np.std(aris))


def stratified_resample(strata, rng):
    """Bootstrap indices drawn with replacement within each stratum (group sizes stay fixed)."""
    strata = np.asarray(strata)
    return np.concatenate([rng.choice(np.where(strata == s)[0], int((strata == s).sum()))
                           for s in np.unique(strata)])


def bootstrap_label_runs(X, M, k, fit_predict, n_boot, rate, strata=None, seed=0):
    """Refit on patient bootstrap resamples and label EVERY patient with each refit.

    fit_predict(Xa, Ma, k, seed) -> predict(Xb, Mb) -> labels (as in rq1_reproduce.run_subtyping).
    Each run's labels are renumbered 0..k-1 from slowest to fastest by `rate` (the per-patient progression
    rate over ALL patients), so the last label is always the fast subtype, as the proposal defines it.
    A fit that raises, or that uses fewer than k clusters on all patients, is a failed run: its row is -1.

    Returns labels (n_boot, N) int with -1 for failed runs, in_bag (n_boot, N) bool, and the failure notes.
    """
    from .labels import order_by_progression

    rng = np.random.default_rng(seed)
    n = len(X)
    strata = np.zeros(n, dtype=int) if strata is None else np.asarray(strata)
    labels = np.full((n_boot, n), -1, dtype=int)
    in_bag = np.zeros((n_boot, n), dtype=bool)
    notes = []
    for b in range(n_boot):
        idx = stratified_resample(strata, rng)
        in_bag[b, np.unique(idx)] = True
        try:
            lab = np.asarray(fit_predict(X[idx], M[idx], k, int(seed + 7919 * (b + 1)))(X, M), dtype=int)
        except (FloatingPointError, ValueError, RuntimeError) as e:
            notes.append(f"run {b}: fit failed ({type(e).__name__})")
            continue
        if len(np.unique(lab)) < k:
            notes.append(f"run {b}: used {len(np.unique(lab))} of {k} clusters")
            continue
        labels[b] = order_by_progression(lab, rate)
    return labels, in_bag, notes


def bootstrap_stability(reference, labels, in_bag):
    """Per-patient agreement with `reference` over the successful bootstrap runs (rows without -1).

    all: share of runs that give the patient the reference subtype.
    oob: the same over runs in which the patient was NOT in the resample (the refit never saw them),
         NaN for a patient who was in every resample.
    Labels must already be ordered the same way as `reference` (bootstrap_label_runs does this).
    """
    reference = np.asarray(reference, dtype=int)
    ok = (labels >= 0).all(axis=1)
    lab, bag = labels[ok], in_bag[ok]
    agree = lab == reference[None, :]
    n_oob = (~bag).sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        oob = np.where(n_oob > 0, (agree & ~bag).sum(axis=0) / n_oob, np.nan)
    return {"all": agree.mean(axis=0) if len(lab) else np.full(len(reference), np.nan),
            "oob": oob, "n_runs": int(ok.sum()), "n_oob": n_oob}

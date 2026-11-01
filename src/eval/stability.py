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

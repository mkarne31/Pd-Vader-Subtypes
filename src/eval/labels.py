"""Cluster labels change meaning between runs (cluster 0 in one run may be cluster 1 in the next).
These helpers match labels across runs and name subtypes by how fast they progress."""
import warnings

import numpy as np
from scipy.optimize import linear_sum_assignment


def match_labels(reference, labels, n_clusters=None):
    """Relabel `labels` so they agree as much as possible with `reference` (Hungarian matching)."""
    reference = np.asarray(reference, dtype=int)
    labels = np.asarray(labels, dtype=int)
    K = n_clusters or int(max(reference.max(), labels.max()) + 1)
    overlap = np.zeros((K, K))
    np.add.at(overlap, (labels, reference), 1)
    rows, cols = linear_sum_assignment(-overlap)
    mapping = np.arange(K)
    mapping[rows] = cols
    return mapping[labels]


def progression_rate(X, M):
    """Per-patient slope (per visit) of the mean score across observed features.

    Scores must point the same way (higher = worse), which holds for LTJMM progression scores.
    Patients with fewer than two observed visits get NaN.
    """
    Xo = np.where(np.asarray(M) > 0, np.nan_to_num(np.asarray(X, dtype=float)), np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        y = np.nanmean(Xo, axis=2)                       # (N, T)
    t = np.arange(Xo.shape[1], dtype=float)
    rates = np.full(len(Xo), np.nan)
    for i, yi in enumerate(y):
        ok = ~np.isnan(yi)
        if ok.sum() >= 2:
            rates[i] = np.polyfit(t[ok], yi[ok], 1)[0]
    return rates


def order_by_progression(labels, rate):
    """Relabel clusters 0..K-1 from slowest to fastest mean progression (the last label is fastest).

    With K = 2 this gives 0 = slow and 1 = fast.
    """
    labels = np.asarray(labels, dtype=int)
    K = int(labels.max()) + 1
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        means = np.array([np.nanmean(rate[labels == k]) if np.any(labels == k) else -np.inf
                          for k in range(K)])
    means = np.where(np.isnan(means), -np.inf, means)
    order = np.argsort(means, kind="stable")
    mapping = np.empty(K, dtype=int)
    mapping[order] = np.arange(K)
    return mapping[labels]

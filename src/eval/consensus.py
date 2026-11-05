"""Consensus clustering over repeated runs (Hahnel et al. trained the final model 20 times).

The paper does not say which consensus method was used. We use the common approach of
Monti et al. 2003: average-linkage hierarchical clustering on 1 - co-assignment frequency.
"""
import numpy as np
from scipy.cluster.hierarchy import cut_tree, linkage
from scipy.spatial.distance import squareform


def coassignment(label_runs):
    """Fraction of runs in which each pair of patients shares a cluster -> (N, N)."""
    L = np.asarray(label_runs)
    C = np.zeros((L.shape[1], L.shape[1]))
    for lab in L:
        C += lab[:, None] == lab[None, :]
    return C / len(L)


def consensus_labels(label_runs, n_clusters):
    """Final labels 0..K-1 from repeated runs. Label numbers are arbitrary; order them afterwards.

    Always returns exactly n_clusters groups (if there are at least that many patients). fcluster's
    "maxclust" can return fewer when distances tie, which crashed the AUC step (bug 9); cutting the
    tree at a fixed number of groups does not have that problem.
    """
    D = 1.0 - coassignment(label_runs)
    np.fill_diagonal(D, 0.0)
    Z = linkage(squareform(D, checks=False), method="average")
    labels = cut_tree(Z, n_clusters=n_clusters).ravel()
    # renumber 0..K-1 in order of first appearance
    _, labels = np.unique(labels, return_inverse=True)
    return labels

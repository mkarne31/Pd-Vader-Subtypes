"""Generative quality: how close are synthetic trajectories to real ones? (proposal, evaluation table,
"Generative quality": per-visit distributions, correlation structure, real-vs-synthetic classifier AUC.)

All functions take arrays of trajectories (N, T, D) or already flattened (N, T*D) and return numbers only.

  informative_columns   (time, feature) columns that vary in the REAL data. Hahnel's VaDER input is the change
                        from the earliest latent time, so the first time point is exactly 0 for every real patient;
                        a generator with observation noise is trivially told apart there, so such columns are dropped
                        (and counted) before any comparison.
  column_stats          per column: standardised mean difference (synthetic - real, in real SDs) and the
                        two-sample Kolmogorov-Smirnov statistic.
  correlation_difference  mean |corr_real - corr_synthetic| over the off-diagonal column pairs.
  classifier_auc        two-sample classifier test: logistic regression, stratified CV, classes balanced by
                        subsampling the larger group; pooled out-of-fold AUC. 0.5 = indistinguishable.
  effective_rank        rank of the centred data (real LTJMM-based input is rank D because it is linear in time).
  compare               all of the above for one real group and one synthetic group, plus a real-vs-real
                        reference (classifier AUC between random halves of the real group: the noise floor at
                        this sample size).
"""
import warnings

import numpy as np
from scipy.stats import ks_2samp
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def flatten(X):
    """(N, T, D) -> (N, T*D); 2-D input is returned as a float array."""
    X = np.asarray(X, dtype=float)
    return X.reshape(len(X), -1) if X.ndim == 3 else X


def informative_columns(real, tol=1e-8):
    """Boolean mask of the flattened columns whose SD across real patients exceeds `tol`."""
    R = flatten(real)
    return np.nanstd(R, axis=0) > tol


def column_stats(real, syn):
    """Per flattened column: standardised mean difference (synthetic minus real, in real SDs) and KS statistic."""
    R, S = flatten(real), flatten(syn)
    sd = np.nanstd(R, axis=0, ddof=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        smd = (np.nanmean(S, axis=0) - np.nanmean(R, axis=0)) / sd
    ks = np.array([ks_2samp(R[:, j][~np.isnan(R[:, j])], S[:, j][~np.isnan(S[:, j])]).statistic
                   for j in range(R.shape[1])])
    return smd, ks


def _corr(A):
    with warnings.catch_warnings(), np.errstate(invalid="ignore", divide="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.corrcoef(A, rowvar=False)


def correlation_difference(real, syn):
    """Mean absolute difference between the real and synthetic correlation matrices (off-diagonal pairs)."""
    R, S = flatten(real), flatten(syn)
    if R.shape[1] < 2 or len(R) < 3 or len(S) < 3:
        return float("nan")
    iu = np.triu_indices(R.shape[1], k=1)
    d = np.abs(_corr(R)[iu] - _corr(S)[iu])
    return float(np.nanmean(d)) if np.isfinite(d).any() else float("nan")


def classifier_auc(a, b, n_splits=5, seed=0):
    """Pooled out-of-fold AUC of a logistic regression telling group `a` from group `b`.

    The larger group is randomly subsampled to the size of the smaller, so the AUC is not driven by class
    imbalance. Returns NaN if either group has fewer than 2 patients.
    """
    A, B = flatten(a), flatten(b)
    rng = np.random.default_rng(seed)
    n = min(len(A), len(B))
    if n < 2:
        return float("nan")
    A = A[rng.choice(len(A), n, replace=False)]
    B = B[rng.choice(len(B), n, replace=False)]
    Z = np.vstack([A, B])
    y = np.r_[np.zeros(n), np.ones(n)]
    folds = StratifiedKFold(n_splits=int(min(n_splits, n)), shuffle=True, random_state=seed)
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    p = cross_val_predict(clf, Z, y, cv=folds, method="predict_proba")[:, 1]
    return float(roc_auc_score(y, p))


def real_vs_real_auc(real, seed=0, n_splits=5):
    """Classifier AUC between two random halves of the real group: what 'indistinguishable' looks like (close to
    0.5). Each half has n/2 patients, while real-vs-synthetic compares n real patients with synthetic ones, so this
    floor is noisier than the real-vs-synthetic AUC would be at the same true similarity: a rough reference,
    not an exact null at the same sample size."""
    R = flatten(real)
    idx = np.random.default_rng(seed).permutation(len(R))
    h = len(R) // 2
    return classifier_auc(R[idx[:h]], R[idx[h:2 * h]], n_splits=n_splits, seed=seed)


def effective_rank(A, rel_tol=1e-6):
    """Number of singular values of the column-centred data above rel_tol x the largest one.

    Hahnel's VaDER input is linear in latent time (the +10-year value is exactly twice the 0-year value), so real
    data have rank D, not T*D; synthetic data with observation noise are full rank, which a classifier detects."""
    A = flatten(A)
    A = A[~np.isnan(A).any(axis=1)]
    if len(A) < 2:
        return 0
    s = np.linalg.svd(A - A.mean(axis=0), compute_uv=False)
    return int((s > rel_tol * s.max()).sum()) if s.max() > 0 else 0


def compare(real, syn, seed=0, keep=None):
    """All metrics for one real group against one synthetic group.

    keep: boolean mask of flattened columns to use (default: informative_columns(real)). Pass the mask of the
    whole cohort when comparing subgroups, so every subgroup uses the same columns.
    """
    R, S = flatten(real), flatten(syn)
    keep = informative_columns(R) if keep is None else np.asarray(keep, dtype=bool)
    R, S = R[:, keep], S[:, keep]
    smd, ks = column_stats(R, S)
    return {"n_real": int(len(R)), "n_synthetic": int(len(S)), "n_columns_used": int(keep.sum()),
            "n_columns_dropped": int((~keep).sum()),
            "smd_abs_mean": float(np.nanmean(np.abs(smd))), "smd_abs_max": float(np.nanmax(np.abs(smd))),
            "ks_mean": float(np.nanmean(ks)), "ks_max": float(np.nanmax(ks)),
            "corr_diff_mean": correlation_difference(R, S),
            "rank_real": effective_rank(R), "rank_synthetic": effective_rank(S),
            "auc_real_vs_synthetic": classifier_auc(R, S, seed=seed),
            "auc_real_vs_real": real_vs_real_auc(R, seed=seed)}

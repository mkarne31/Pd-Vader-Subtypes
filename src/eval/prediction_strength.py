"""Choosing the number of subtypes K by prediction strength (Tibshirani & Walther 2005), as in
the original VaDER paper and Hahnel et al. 2024.

Splitting follows the VaDER package: repeated 2-fold cross-validation. In each repeat the patients
are randomly permuted into two folds A and B. Models are fit on A and on B, and the comparison is
done in BOTH directions: (i) cluster B with B's model and judge with A's model, (ii) cluster A with
A's model and judge with B's model. Each repeat therefore gives 2 prediction-strength values.
For one direction: how often does the judging model put the same pairs of test patients together
as the test model does? Prediction strength (PS) is the minimum of that share over the test
model's clusters.

Null ("random subtyping of the same data", Hahnel et al.): the judge's assignments are randomly
permuted, which keeps the cluster sizes but destroys any structure. We choose the smallest K whose
mean PS beats the null with p < alpha (one-sided permutation p-value).

A split "fails" when either model cannot be fit (fit_predict raises), or when EITHER model (the
test model or the judge) uses fewer than K clusters on the test fold. Both roles are treated the same:
a collapsed judge puts everyone together and would score a perfect PS of 1.0, and a collapsed test
model is not really K subtypes. Failed splits are dropped (NaN) instead of scored. A K is only eligible
if at least half of its 2 * n_repeats splits succeed (the same rule for every cause of failure).
fit_predict should let fit errors propagate; they are then counted here as failed splits.
"""
import numpy as np


def prediction_strength(test_labels, train_model_labels, min_size=2):
    """PS of a clustering of test patients, judged by a model trained on other patients."""
    test_labels = np.asarray(test_labels)
    train_model_labels = np.asarray(train_model_labels)
    shares = []
    for k in np.unique(test_labels):
        idx = np.where(test_labels == k)[0]
        n = len(idx)
        if n < min_size:
            continue
        a = train_model_labels[idx]
        same_pairs = (a[:, None] == a[None, :]).sum() - n
        shares.append(same_pairs / (n * (n - 1)))
    return float(min(shares)) if shares else float("nan")


def select_k(X, M, fit_predict, ks=(2, 3, 4, 5), n_repeats=10, n_null=200, alpha=0.05, seed=0):
    """fit_predict(X, M, k, seed) must return a function predict(X, M) -> labels.

    Repeated 2-fold CV evaluated in both directions: 2 * n_repeats prediction-strength values per K.
    Returns {"best_k": int or None, "table": [per-K dicts]}.
    """
    rng = np.random.default_rng(seed)
    n = len(X)
    folds = []
    for _ in range(n_repeats):
        idx = rng.permutation(n)
        folds.append((idx[: n // 2], idx[n // 2:]))
    n_total = 2 * n_repeats

    table = []
    for k in ks:
        obs, used = [], []
        null = np.full((n_total, n_null), np.nan)
        n_failed = 0
        for r, (a, b) in enumerate(folds):
            seed_r = int(seed + 1000 * k + r)
            try:
                pred = {"a": fit_predict(X[a], M[a], k, seed_r),
                        "b": fit_predict(X[b], M[b], k, seed_r + 500)}
            except Exception:                    # a failed fit: both directions of this repeat fail
                pred = None
            # direction (i): cluster B with B's model, judge with A's; (ii): the reverse
            for d, (test_idx, test_key, judge_key) in enumerate(((b, "b", "a"), (a, "a", "b"))):
                s = 2 * r + d
                try:
                    test_labels = np.asarray(pred[test_key](X[test_idx], M[test_idx]))
                    judged = np.asarray(pred[judge_key](X[test_idx], M[test_idx]))
                except Exception:
                    test_labels = judged = None
                if (judged is None or len(np.unique(judged)) < k
                        or len(np.unique(test_labels)) < k):
                    # failed fit, collapsed judge (would score a perfect 1.0, bug 7) or collapsed test model
                    n_failed += 1
                    obs.append(np.nan)
                    continue
                obs.append(prediction_strength(test_labels, judged))
                used.append(len(np.unique(test_labels)))
                for j in range(n_null):
                    null[s, j] = prediction_strength(test_labels, rng.permutation(judged))
        obs = np.array(obs)
        n_ok = n_total - n_failed
        if n_ok == 0:
            ps_mean, ps_sd, null_mean, p = np.nan, np.nan, np.nan, 1.0
        else:
            null_means = np.nanmean(null, axis=0)
            ps_mean, ps_sd = np.nanmean(obs), np.nanstd(obs)
            null_mean = np.nanmean(null_means)
            # all test clusters singletons -> every PS is NaN -> nothing to test
            p = 1.0 if np.isnan(ps_mean) else (1 + np.sum(null_means >= ps_mean)) / (1 + n_null)
        table.append({"k": int(k), "ps_mean": float(ps_mean), "ps_sd": float(ps_sd),
                      "null_mean": float(null_mean), "p_value": float(p),
                      "clusters_used_mean": float(np.mean(used)) if used else 0.0,
                      "n_failed_splits": int(n_failed), "n_splits_total": int(n_total)})
    # a K where most splits failed (including collapsed models) cannot be chosen
    significant = [r["k"] for r in table
                   if r["p_value"] < alpha and r["n_failed_splits"] <= n_total / 2]
    return {"best_k": min(significant) if significant else None, "table": table}

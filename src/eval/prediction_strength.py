"""Choosing the number of subtypes K by prediction strength (Tibshirani & Walther 2005), as in
the original VaDER paper and Hahnel et al. 2024.

For each K and each random half-split (A, B): fit a model on A and a model on B. Cluster B with
B's model, then ask how often A's model puts the same pairs of B-patients together. Prediction
strength (PS) is the minimum of that share over B's clusters.

Null ("random subtyping of the same data", Hahnel et al.): A's assignments of B are randomly
permuted, which keeps the cluster sizes but destroys any structure. We choose the smallest K whose
mean PS beats the null with p < alpha (one-sided permutation p-value).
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


def select_k(X, M, fit_predict, ks=(2, 3, 4, 5), n_splits=10, n_null=200, alpha=0.05, seed=0):
    """fit_predict(X, M, k, seed) must return a function predict(X, M) -> labels.

    Returns {"best_k": int or None, "table": [per-K dicts]}.
    """
    rng = np.random.default_rng(seed)
    n = len(X)
    splits = []
    for _ in range(n_splits):
        idx = rng.permutation(n)
        splits.append((idx[: n // 2], idx[n // 2:]))

    table = []
    for k in ks:
        obs, used, null = [], [], np.zeros((n_splits, n_null))
        for s, (a, b) in enumerate(splits):
            seed_s = int(seed + 1000 * k + s)
            pred_a = fit_predict(X[a], M[a], k, seed_s)
            pred_b = fit_predict(X[b], M[b], k, seed_s + 500)
            test_labels = pred_b(X[b], M[b])
            judged = pred_a(X[b], M[b])
            obs.append(prediction_strength(test_labels, judged))
            used.append(len(np.unique(test_labels)))
            for j in range(n_null):
                null[s, j] = prediction_strength(test_labels, rng.permutation(judged))
        obs = np.array(obs)
        null_means = np.nanmean(null, axis=0)
        p = (1 + np.sum(null_means >= np.nanmean(obs))) / (1 + n_null)
        table.append({"k": int(k), "ps_mean": float(np.nanmean(obs)), "ps_sd": float(np.nanstd(obs)),
                      "null_mean": float(np.nanmean(null_means)), "p_value": float(p),
                      "clusters_used_mean": float(np.mean(used))})
    # a K whose models leave clusters empty is not really K subtypes, so it cannot be chosen
    significant = [r["k"] for r in table if r["p_value"] < alpha and r["clusters_used_mean"] == r["k"]]
    return {"best_k": min(significant) if significant else None, "table": table}

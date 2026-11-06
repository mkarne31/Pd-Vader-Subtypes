"""Random hyperparameter search for VaDER over the grid used by Hahnel et al. 2024.

Hahnel et al. sampled 360 settings from this grid; we sample fewer (an intentional simplification,
listed in the proposal). Each setting is scored by the loss on a random 20% of patients held out
from training (our choice: the paper does not say how settings were scored). Settings that diverge
or put every patient into fewer than K clusters are discarded.
"""
import numpy as np

from . import vader

HAHNEL_GRID = {
    "lr": [1e-4, 1e-3, 1e-2, 1e-1],
    "batch": [16, 32, 64],
    "hidden": [1, 2, 4, 8, 16, 32, 64],        # LSTM size (their n_hidden[0])
    "latent_dim": [1, 2, 4, 8, 16, 32, 64],    # latent size (their n_hidden[1])
}

# Final PPMI model of Hahnel et al. 2024 (Supplementary Table 9): n_hidden = [64, 1], lr 1e-4, batch 16.
HAHNEL_PPMI_PARAMS = dict(hidden=64, latent_dim=1, lr=1e-4, batch=16)


def random_search(X, M, n_clusters, n_trials=10, grid=None, val_frac=0.2, seed=0, sex=None, fixed=None,
                  **fit_kwargs):
    """Return (best_params, trials). `fit_kwargs` are passed to vader.fit (e.g. epochs).

    `fixed` params are held constant in every trial (and appear in best_params). Returns (None, trials)
    when no trial is usable, and (None, []) when n_trials == 0.
    """
    grid = grid or HAHNEL_GRID
    fixed = dict(fixed or {})
    grid = {k: v for k, v in grid.items() if k not in fixed}
    if n_trials <= 0:
        return None, []
    rng = np.random.default_rng(seed)
    n = len(X)
    idx = rng.permutation(n)
    n_val = max(1, int(round(val_frac * n)))
    va, tr = idx[:n_val], idx[n_val:]
    s_tr = None if sex is None else np.asarray(sex)[tr]
    s_va = None if sex is None else np.asarray(sex)[va]

    trials = []
    for t in range(n_trials):
        params = {k: v[rng.integers(len(v))] for k, v in grid.items()}
        params = {**params, **fixed}
        row = {**params, "val_loss": float("inf"), "note": "", "n_epochs_trained": 0}
        try:
            model = vader.fit(X[tr], M[tr], sex=s_tr, n_clusters=n_clusters, seed=seed + t, **params, **fit_kwargs)
            used = len(np.unique(vader.predict(model, X[tr], M[tr], sex=s_tr)[0]))
            row["n_epochs_trained"] = int(getattr(model, "n_epochs_trained", 0))
            score = vader.loss(model, X[va], M[va], sex=s_va)["total"]
            if used < n_clusters:
                row["note"] = f"collapsed to {used} cluster(s)"
            elif not np.isfinite(score):
                row["note"] = "non-finite loss"
            else:
                row["val_loss"] = float(score)
        except (FloatingPointError, ValueError) as e:
            row["note"] = f"failed: {e}"
        trials.append(row)
    usable = [r for r in trials if np.isfinite(r["val_loss"])]
    if not usable:
        return None, trials
    best = min(usable, key=lambda r: r["val_loss"])
    return {k: best[k] for k in {**grid, **fixed}}, trials

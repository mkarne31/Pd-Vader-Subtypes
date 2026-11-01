"""AUC and calibration that return NaN instead of crashing on degenerate subsets (useful inside bootstraps)."""
import numpy as np
from sklearn.metrics import roc_auc_score


def auc(y, p):
    y, p = np.asarray(y), np.asarray(p, dtype=float)
    ok = ~np.isnan(p) & ~np.isnan(y.astype(float))
    y, p = y[ok], p[ok]
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, p))


def calibration(y, p, eps=1e-6, n_iter=50):
    """Brier score plus calibration intercept and slope (logistic regression of y on logit(p)).

    A well-calibrated model has intercept 0 and slope 1.
    """
    y = np.asarray(y, dtype=float)
    p = np.clip(np.asarray(p, dtype=float), eps, 1 - eps)
    ok = ~np.isnan(y) & ~np.isnan(p)
    y, p = y[ok], p[ok]
    brier = float(np.mean((p - y) ** 2))
    if len(np.unique(y)) < 2:
        return {"brier": brier, "intercept": float("nan"), "slope": float("nan")}
    A = np.column_stack([np.ones_like(p), np.log(p / (1 - p))])
    w = np.zeros(2)
    for _ in range(n_iter):                     # Newton-Raphson for a 2-parameter logistic fit
        mu = 1 / (1 + np.exp(-A @ w))
        H = A.T @ (A * (mu * (1 - mu))[:, None]) + 1e-9 * np.eye(2)
        step = np.linalg.solve(H, A.T @ (y - mu))
        w += step
        if np.abs(step).max() < 1e-8:
            break
    return {"brier": brier, "intercept": float(w[0]), "slope": float(w[1])}

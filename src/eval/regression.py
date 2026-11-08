"""Small regression helpers (no statsmodels): ordinary least squares and logistic regression with
Wald standard errors, linear combinations of coefficients, and Benjamini-Hochberg FDR."""
import numpy as np
from scipy import stats


def ols(y, X):
    """y (n,), X (n, p) with an intercept column. Returns coef, covariance, residual df."""
    y, X = np.asarray(y, float), np.asarray(X, float)
    n, p = X.shape
    XtX_inv = np.linalg.pinv(X.T @ X)
    coef = XtX_inv @ X.T @ y
    resid = y - X @ coef
    df = n - p
    sigma2 = resid @ resid / df if df > 0 else np.nan
    return {"coef": coef, "cov": sigma2 * XtX_inv, "df": df, "kind": "ols"}


def logit(y, X, n_iter=100, tol=1e-8):
    """Logistic regression by Newton-Raphson. 'converged' is False on (quasi-)separation."""
    y, X = np.asarray(y, float), np.asarray(X, float)
    w = np.zeros(X.shape[1])
    converged = False
    for _ in range(n_iter):
        mu = 1 / (1 + np.exp(-np.clip(X @ w, -30, 30)))
        H = X.T @ (X * (mu * (1 - mu))[:, None])
        step = np.linalg.solve(H + 1e-10 * np.eye(len(w)), X.T @ (y - mu))
        w += step
        if np.abs(step).max() < tol:
            converged = True
            break
    mu = 1 / (1 + np.exp(-np.clip(X @ w, -30, 30)))
    H = X.T @ (X * (mu * (1 - mu))[:, None])
    cov = np.linalg.pinv(H)
    if not converged or np.abs(w).max() > 15:
        converged = False
    return {"coef": w, "cov": cov, "df": np.inf, "kind": "logit", "converged": converged}


def contrast(fit, c, level=0.95):
    """Estimate, SE, interval and two-sided p for the linear combination c @ coef."""
    c = np.asarray(c, float)
    est = float(c @ fit["coef"])
    se = float(np.sqrt(c @ fit["cov"] @ c))
    dist = stats.t(fit["df"]) if np.isfinite(fit["df"]) else stats.norm
    q = dist.ppf((1 + level) / 2)
    p = float(2 * dist.sf(abs(est / se))) if se > 0 else np.nan
    return {"estimate": est, "se": se, "lower": est - q * se, "upper": est + q * se, "p": p}


def bh_fdr(p):
    """Benjamini-Hochberg adjusted p-values; NaN stays NaN."""
    p = np.asarray(p, float)
    out = np.full_like(p, np.nan)
    ok = ~np.isnan(p)
    m = ok.sum()
    if m == 0:
        return out
    order = np.argsort(p[ok])
    ranked = p[ok][order] * m / np.arange(1, m + 1)
    adj = np.minimum.accumulate(ranked[::-1])[::-1]
    res = np.empty(m)
    res[order] = np.minimum(adj, 1)
    out[ok] = res
    return out

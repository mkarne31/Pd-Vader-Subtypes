"""Predicting the subtype from baseline visits only, as in Hahnel et al. 2024. Two models:

- "logistic": L2-penalised logistic regression (class_weight balanced, liblinear), C = 1/lambda for
  lambda in {0.001, 0.01, 0.1, 1, 10, 100, 1000}, tuned by an inner RepeatedStratifiedKFold
  (5 folds x 20 repeats, roc_auc) and evaluated by an outer RepeatedStratifiedKFold (5 x 20).
- "rf": random forest (class_weight balanced) with the settings Hahnel et al. report for PPMI in
  their supplement (HAHNEL_RF_BASELINE / HAHNEL_RF_FOLLOWUP). No inner search here; they came
  from a randomized search in the paper.

Hahnel et al. report an AUC of about 0.68 on PPMI. Our additions: median imputation (and, for
logistic regression, standardisation) fit inside each training fold. Hahnel dropped incomplete rows
and did not scale. No information leaks.

Note: the subtype labels come from the full-cohort fit, exactly as in the paper. That makes this a
reproduction metric. The leakage-free prognosis test is in crossfit.py.
"""
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, RepeatedStratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .metrics import auc

DEFAULT_CS = np.logspace(-3, 2, 12)                      # used by crossfit.py
HAHNEL_CS = [1.0 / lam for lam in (1e-3, 1e-2, 1e-1, 1, 10, 100, 1000)]
HAHNEL_RF_BASELINE = dict(bootstrap=True, max_depth=40, min_samples_leaf=4, min_samples_split=10,
                          n_estimators=800)
HAHNEL_RF_FOLLOWUP = dict(bootstrap=True, max_depth=20, min_samples_leaf=4, min_samples_split=10,
                          n_estimators=1800)


def make_classifier(Cs=DEFAULT_CS, n_splits=5, n_repeats=20, seed=0, solver="lbfgs"):
    pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
        ("lr", LogisticRegression(class_weight="balanced", solver=solver, max_iter=2000)),
    ])
    inner = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=seed)
    return GridSearchCV(pipe, {"lr__C": list(Cs)}, scoring="roc_auc", cv=inner)


def make_rf(rf_params=None, seed=0):
    params = dict(HAHNEL_RF_BASELINE if rf_params is None else rf_params)
    return Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("rf", RandomForestClassifier(class_weight="balanced", random_state=seed, **params)),
    ])


def nested_cv_auc(features, labels, model="logistic", n_splits=5, outer_repeats=20, inner_repeats=20,
                  Cs=None, rf_params=None, seed=0):
    """Mean and SD of the outer-fold AUCs, plus each patient's mean out-of-fold P(label=1).

    Returns dict(auc_mean, auc_sd, n_folds, oof_prob, model, params). params is the chosen C of each
    outer fold (list) for "logistic", or the random-forest settings used for "rf".
    """
    if model not in ("logistic", "rf"):
        raise ValueError("model must be 'logistic' or 'rf'")
    Cs = HAHNEL_CS if Cs is None else Cs
    rf_used = dict(HAHNEL_RF_BASELINE if rf_params is None else rf_params)
    Xb = np.asarray(features, dtype=float)
    y = np.asarray(labels, dtype=int)
    outer = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=outer_repeats, random_state=seed + 1)
    oof = np.full((outer_repeats, len(y)), np.nan)
    fold_aucs, chosen = [], []
    for i, (tr, te) in enumerate(outer.split(Xb, y)):
        if model == "logistic":
            clf = make_classifier(Cs, n_splits, inner_repeats, seed, solver="liblinear").fit(Xb[tr], y[tr])
            chosen.append(float(clf.best_params_["lr__C"]))
        else:
            clf = make_rf(rf_used, seed).fit(Xb[tr], y[tr])
        p = clf.predict_proba(Xb[te])[:, 1]
        oof[i // n_splits, te] = p
        fold_aucs.append(auc(y[te], p))
    return {"auc_mean": float(np.nanmean(fold_aucs)), "auc_sd": float(np.nanstd(fold_aucs)),
            "n_folds": len(fold_aucs), "oof_prob": np.nanmean(oof, axis=0), "model": model,
            "params": chosen if model == "logistic" else rf_used}

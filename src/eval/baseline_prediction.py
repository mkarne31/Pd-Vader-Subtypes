"""Predicting the subtype from baseline visits only, as in Hahnel et al. 2024: L2-penalised
logistic regression with class weights, tuned by an inner repeated 5-fold CV and evaluated by an
outer repeated 5-fold CV (they used 20 repeats for both). Hahnel et al. report an AUC of about 0.68
on PPMI. Imputation and scaling are fit inside each training fold, so no information leaks.

Note: the subtype labels come from the full-cohort fit, exactly as in the paper. That makes this a
reproduction metric. The leakage-free prognosis test is in crossfit.py.
"""
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, RepeatedStratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .metrics import auc

DEFAULT_CS = np.logspace(-3, 2, 12)


def make_classifier(Cs=DEFAULT_CS, n_splits=5, n_repeats=20, seed=0):
    pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
        ("lr", LogisticRegression(class_weight="balanced", max_iter=2000)),
    ])
    inner = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=seed)
    return GridSearchCV(pipe, {"lr__C": list(Cs)}, scoring="roc_auc", cv=inner)


def nested_cv_auc(features, labels, n_splits=5, outer_repeats=20, inner_repeats=20, Cs=DEFAULT_CS, seed=0):
    """Returns the mean and SD of the outer-fold AUCs, plus each patient's mean out-of-fold P(label=1)."""
    Xb = np.asarray(features, dtype=float)
    y = np.asarray(labels, dtype=int)
    outer = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=outer_repeats, random_state=seed + 1)
    oof = np.full((outer_repeats, len(y)), np.nan)
    fold_aucs = []
    for i, (tr, te) in enumerate(outer.split(Xb, y)):
        clf = make_classifier(Cs, n_splits, inner_repeats, seed).fit(Xb[tr], y[tr])
        p = clf.predict_proba(Xb[te])[:, 1]
        oof[i // n_splits, te] = p
        fold_aucs.append(auc(y[te], p))
    return {"auc_mean": float(np.nanmean(fold_aucs)), "auc_sd": float(np.nanstd(fold_aucs)),
            "n_folds": len(fold_aucs), "oof_prob": np.nanmean(oof, axis=0)}

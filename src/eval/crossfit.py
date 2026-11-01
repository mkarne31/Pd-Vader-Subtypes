"""Leakage-free prognosis test (feedback point 1, RQ2).

Patients are split into folds (stratified by sex). For each fold:
  1. `fit_subtypes(train_ids)` builds subtypes from the TRAINING patients only (it must fit LTJMM,
     scaling and VaDER on those patients alone) and returns their labels, 1 = fast.
  2. A baseline-only classifier is trained on the training patients.
  3. Held-out patients get P(fast) from their early-visit features only. They never pass through
     LTJMM or VaDER, so their later visits are not used anywhere before scoring.
The out-of-fold probabilities are then scored against the held-out patients' real later decline.
"""
import numpy as np
from sklearn.model_selection import StratifiedKFold

from .baseline_prediction import DEFAULT_CS, make_classifier


def crossfit_probabilities(patient_ids, sex, early_features, fit_subtypes, n_splits=5,
                           inner_repeats=5, Cs=DEFAULT_CS, seed=0):
    """Out-of-fold P(fast) for every patient. early_features: (N, F), visits before the cutoff only."""
    ids = np.asarray(patient_ids)
    Xe = np.asarray(early_features, dtype=float)
    prob = np.full(len(ids), np.nan)
    folds = np.full(len(ids), -1)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for f, (tr, te) in enumerate(skf.split(Xe, np.asarray(sex))):
        y_tr = np.asarray(fit_subtypes(ids[tr]), dtype=int)
        if len(np.unique(y_tr)) < 2:
            raise ValueError(f"fold {f}: training subtypes contain only one class")
        clf = make_classifier(Cs, n_splits=5, n_repeats=inner_repeats, seed=seed).fit(Xe[tr], y_tr)
        prob[te] = clf.predict_proba(Xe[te])[:, 1]
        folds[te] = f
    return {"prob": prob, "fold": folds}


def rapid_progression(change, train_mask=None, quantile=0.75):
    """1 = change in the top quartile. The cut-off is computed on `train_mask` patients if given."""
    change = np.asarray(change, dtype=float)
    ref = change if train_mask is None else change[np.asarray(train_mask, dtype=bool)]
    cut = np.nanquantile(ref, quantile)
    out = (change >= cut).astype(float)
    out[np.isnan(change)] = np.nan
    return out

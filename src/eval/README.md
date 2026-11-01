# Evaluation (Evaluation lead)
- `labels.py`: match cluster labels across runs; name the faster subtype "fast".
- `consensus.py`: consensus clustering over repeated runs.
- `prediction_strength.py`: choose K by prediction strength against random subtyping.
- `stability.py`: per-patient stability (share of reruns with the same subtype), pairwise ARI.
- `bootstrap.py`: women-minus-men gaps with patient-bootstrap intervals and the +/-0.10 margin verdict.
- `metrics.py`: AUC and calibration.
- `baseline_prediction.py`: subtype from baseline only, nested repeated CV (Hahnel et al.; reproduction metric).
- `crossfit.py`: leakage-free prognosis test (fit everything on training folds, score held-out patients from early visits).

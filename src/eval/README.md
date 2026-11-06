# Evaluation
- `labels.py`: match cluster labels across runs; name the faster subtype "fast".
- `consensus.py`: consensus over repeated runs by complete-linkage clustering of 1 - co-assignment (as in the VaDER
  package). Always returns exactly K groups.
- `prediction_strength.py`: choose K by prediction strength against random subtyping. Repeated 2-fold CV, judged in both
  directions; defaults are 10 repeats and 200 permutations (Hahnel et al.: 20 and 1000).
- `stability.py`: per-patient stability (share of reruns with the same subtype), pairwise ARI.
- `bootstrap.py`: women-minus-men gaps with patient-bootstrap intervals and the +/-0.10 margin verdict.
- `metrics.py`: AUC and calibration.
- `baseline_prediction.py`: subtype from baseline (or baseline + follow-up) features, nested repeated CV. Logistic
  regression with Hahnel et al.'s lambda grid; optional random forest with their published PPMI settings. No XGBoost.
  Reproduction metric only.
- `crossfit.py`: leakage-free prognosis test (fit everything on training folds, score held-out patients from early visits).

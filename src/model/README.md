# Model (Modeling lead)
- `vader.py`: PyTorch VaDER (`cond=True` gives SexVaDER, a stretch goal). Matches the original code in imputation
  (per visit and feature, observed-mean start), gradient clipping and GMM initialisation; differences are listed at the top.
  `predict()` reads whole trajectories, so never use it for prognosis.
- `tuning.py`: random search over Hahnel et al.'s grid (learning rate, batch size, hidden units).
- `demo_fake_data.py`: sanity check on fake data. Run `python demo_fake_data.py` from this folder.

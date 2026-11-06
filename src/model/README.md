# Model
- `vader.py`: PyTorch VaDER (`cond=True` gives SexVaDER, a stretch goal). Defaults follow Hahnel et al.: 10 pretraining
  + 50 epochs, no KL warm-up, early stopping (ratio 0.03 over 8 epochs). Differences from the original (standard LSTM,
  z fed at every decoder step) are listed at the top of the file. `predict()` reads whole trajectories, so never use it
  for prognosis.
- `tuning.py`: `HAHNEL_PPMI_PARAMS` is their published final PPMI setting (Supplementary Table 9: lr 1e-4, batch 16,
  hidden 64, latent_dim 1). `random_search` is an optional small search over `HAHNEL_GRID` (used with `--search N`); it
  returns `None` when no setting works.
- `demo_fake_data.py`: sanity check on fake data. Run `python demo_fake_data.py` from this folder.

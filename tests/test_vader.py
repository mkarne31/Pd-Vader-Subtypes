import numpy as np

from src.model import tuning, vader


def small_data(n=40, T=4, D=3, seed=0):
    rng = np.random.default_rng(seed)
    grp = rng.random(n) < 0.5
    t = np.arange(T)
    X = rng.normal(0, 0.3, (n, T, D)) + np.where(grp, 1.0, 0.2)[:, None, None] * t[None, :, None]
    M = (rng.random((n, T, D)) > 0.2).astype(float)
    X[M == 0] = np.nan
    return X, M, grp.astype(int)


def test_initial_imputation_uses_observed_means_with_fallbacks():
    X = np.array([[[1.0, 5.0], [np.nan, 7.0]],
                  [[3.0, np.nan], [np.nan, 9.0]]])
    M = (~np.isnan(X)).astype(float)
    A = vader.initial_imputation(X, M)
    assert A.shape == (2, 2)
    assert A[0, 0] == 2.0            # mean of 1 and 3 at visit 0
    assert A[1, 0] == 2.0            # nothing observed at visit 1 -> feature mean
    assert A[0, 1] == 5.0 and A[1, 1] == 8.0


def test_fit_predict_sample_and_loss():
    X, M, _ = small_data()
    model = vader.fit(X, M, n_clusters=2, hidden=8, pretrain_epochs=3, epochs=3, seed=1)
    assert model.impute.shape == (4, 3)
    labels, probs = vader.predict(model, X, M)
    assert labels.shape == (40,) and np.allclose(probs.sum(1), 1, atol=1e-5)
    assert vader.latent(model, X, M).shape == (40, 2)
    assert np.isfinite(vader.loss(model, X, M)["total"])
    a = vader.sample(model, cluster=0, n=5, seed=3)
    b = vader.sample(model, cluster=0, n=5, seed=3)
    assert a.shape == (5, 4, 3) and np.allclose(a, b)
    assert not np.allclose(a, vader.sample(model, cluster=0, n=5, seed=3, noise=False))


def test_fit_is_reproducible_with_seed():
    X, M, _ = small_data()
    l1 = vader.predict(vader.fit(X, M, hidden=8, pretrain_epochs=2, epochs=2, seed=5), X, M)[1]
    l2 = vader.predict(vader.fit(X, M, hidden=8, pretrain_epochs=2, epochs=2, seed=5), X, M)[1]
    assert np.allclose(l1, l2)


def test_conditional_model_runs():
    X, M, sex = small_data()
    model = vader.fit(X, M, sex=sex, cond=True, hidden=8, pretrain_epochs=2, epochs=2)
    assert vader.predict(model, X, M, sex=sex)[0].shape == (40,)


def test_random_search_returns_grid_values():
    X, M, _ = small_data()
    best, trials = tuning.random_search(X, M, 2, n_trials=2, pretrain_epochs=1, epochs=1)
    assert len(trials) == 2
    for k, v in best.items():
        assert v in tuning.HAHNEL_GRID[k]


def test_latent_dim_one_end_to_end():
    rng = np.random.default_rng(0)
    X = rng.normal(0, 1, (80, 3, 7))
    M = np.ones_like(X)
    model = vader.fit(X, M, n_clusters=2, latent_dim=1, hidden=64, pretrain_epochs=2, epochs=2, batch=16)
    assert vader.latent(model, X, M).shape == (80, 1)
    labels, probs = vader.predict(model, X, M)
    assert labels.shape == (80,) and np.allclose(probs.sum(1), 1, atol=1e-5)
    assert np.isfinite(vader.loss(model, X, M)["total"])
    assert vader.sample(model, 1, 4, seed=0).shape == (4, 3, 7)


def test_early_stopping_stops_and_none_trains_all(monkeypatch):
    X, M, _ = small_data()
    kw = dict(hidden=4, pretrain_epochs=1, epochs=40, seed=0)
    # trivially flat loss: every epoch's loss is the same, so r = 0 < ratio after `window` epochs
    monkeypatch.setattr(vader.VaDER, "recon_loss", staticmethod(lambda xhat, x, m: xhat.sum() * 0 + 1.0))
    m1 = vader.fit(X, M, early_stopping=(0.03, 3), **kw)
    assert m1.n_epochs_trained < 40 and len(m1.loss_history) == m1.n_epochs_trained
    m2 = vader.fit(X, M, early_stopping=None, **kw)
    assert m2.n_epochs_trained == 40


def test_random_search_all_fail_returns_none(monkeypatch):
    X, M, _ = small_data()

    def boom(*a, **k):
        raise FloatingPointError("x")
    monkeypatch.setattr(vader, "fit", boom)
    best, trials = tuning.random_search(X, M, 2, n_trials=3)
    assert best is None and len(trials) == 3


def test_random_search_fixed_and_zero_trials():
    X, M, _ = small_data()
    assert tuning.random_search(X, M, 2, n_trials=0) == (None, [])
    best, trials = tuning.random_search(X, M, 2, n_trials=2, fixed=dict(hidden=4, latent_dim=1),
                                        pretrain_epochs=1, epochs=2)
    assert all(t["hidden"] == 4 and t["latent_dim"] == 1 and "n_epochs_trained" in t for t in trials)
    if best is not None:
        assert best["hidden"] == 4 and best["latent_dim"] == 1

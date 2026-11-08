"""Detectable-gap simulation tests (synthetic only)."""
import numpy as np
from sklearn.metrics import roc_auc_score

from src.eval import power as P


def test_separation_gives_target_auc():
    rng = np.random.default_rng(0)
    s, y = P.draw_group(rng, 20000, 8000, 0.72)
    assert abs(roc_auc_score(y, s) - 0.72) < 0.01


def test_auc_rows_matches_sklearn_with_ties():
    rng = np.random.default_rng(1)
    s = rng.integers(0, 5, size=(6, 40)).astype(float)
    y = rng.integers(0, 2, size=(6, 40))
    expected = [roc_auc_score(yy, ss) for ss, yy in zip(s, y)]
    assert np.allclose(P.auc_rows(s, y), expected)
    assert np.isnan(P.auc_rows(np.ones((1, 5)), np.zeros((1, 5), int))[0])


def test_extremes():
    big = P.simulate([0.0], (3000, 1000), (3000, 1000), n_sims=20, n_boot=200, seed=0)[0]
    assert big["equal_%"] > 90                         # huge groups, no gap -> "equal"
    huge_gap = P.simulate([-0.30], (3000, 1000), (3000, 1000), n_sims=20, n_boot=200, seed=0)[0]
    assert huge_gap["different_%"] > 90                # huge groups, big gap -> "different"


def test_scaled_keeps_share():
    assert P.scaled((135, 48), 2) == (270, 96)

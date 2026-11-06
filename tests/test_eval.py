import numpy as np
from sklearn.metrics import adjusted_rand_score
from sklearn.mixture import GaussianMixture

from src.eval.baseline_prediction import nested_cv_auc
from src.eval.bootstrap import bootstrap_gap, gap_with_verdict, verdict
from src.eval.consensus import consensus_labels
from src.eval.crossfit import crossfit_probabilities, rapid_progression
from src.eval.labels import match_labels, order_by_progression, progression_rate
from src.eval.metrics import auc, calibration
from src.eval.prediction_strength import prediction_strength, select_k
from src.eval.stability import pairwise_ari, per_patient_stability


def test_match_labels_undoes_a_permutation():
    ref = np.array([0, 0, 1, 1, 2, 2])
    assert np.array_equal(match_labels(ref, np.array([2, 2, 0, 0, 1, 1])), ref)


def test_fast_cluster_gets_the_last_label():
    T = 4
    X = np.zeros((4, T, 2))
    X[2:] = np.arange(T)[None, :, None] * 2.0          # patients 2, 3 progress fast
    M = np.ones_like(X)
    labels = order_by_progression(np.array([1, 1, 0, 0]), progression_rate(X, M))
    assert np.array_equal(labels, [0, 0, 1, 1])


def test_progression_rate_needs_two_visits():
    X = np.array([[[0.0], [1.0], [2.0]], [[5.0], [np.nan], [np.nan]]])
    M = (~np.isnan(X)).astype(float)
    r = progression_rate(X, M)
    assert np.isclose(r[0], 1.0) and np.isnan(r[1])


def test_consensus_recovers_shared_partition():
    base = np.array([0, 0, 0, 1, 1, 1])
    runs = [base, 1 - base, base]
    assert adjusted_rand_score(consensus_labels(runs, 2), base) == 1.0


def test_prediction_strength_perfect_and_random():
    test = np.array([0, 0, 0, 1, 1, 1])
    assert prediction_strength(test, test) == 1.0
    assert prediction_strength(test, np.array([0, 1, 0, 1, 0, 1])) < 0.5


def test_select_k_finds_two_groups():
    rng = np.random.default_rng(0)
    pts = np.vstack([rng.normal(0, 0.3, (60, 2)), rng.normal(4, 0.3, (60, 2))])
    X, M = pts[:, None, :], np.ones((120, 1, 2))

    def fit_predict(Xa, Ma, k, seed):
        g = GaussianMixture(k, random_state=seed).fit(Xa[:, 0, :])
        return lambda Xb, Mb: g.predict(Xb[:, 0, :])

    res = select_k(X, M, fit_predict, ks=(2, 3), n_repeats=2, n_null=100)
    assert res["best_k"] == 2


def test_stability_ignores_label_numbers():
    ref = np.array([0, 0, 1, 1])
    runs = [np.array([1, 1, 0, 0]), np.array([0, 0, 1, 1]), np.array([0, 1, 1, 1])]
    s = per_patient_stability(ref, runs)
    assert np.allclose(s, [1, 2 / 3, 1, 1])
    assert pairwise_ari(runs[:2])[0] == 1.0


def test_verdict_rules():
    assert verdict(-0.05, 0.08) == "equal"
    assert verdict(0.12, 0.30) == "different"
    assert verdict(-0.30, -0.11) == "different"
    assert verdict(-0.02, 0.15) == "inconclusive"


def test_bootstrap_gap_on_known_difference():
    group = np.array([1] * 50 + [0] * 50)
    values = np.where(group == 1, 0.9, 0.5)
    out = gap_with_verdict(lambda i: values[i].mean(), group, n_boot=200)
    assert np.isclose(out["estimate"], 0.4) and out["verdict"] == "different"
    assert bootstrap_gap(lambda i: 1.0, group, n_boot=50)["upper"] == 0.0


def test_auc_and_calibration():
    rng = np.random.default_rng(1)
    p = rng.uniform(0.05, 0.95, 4000)
    y = (rng.random(4000) < p).astype(int)
    cal = calibration(y, p)
    assert abs(cal["slope"] - 1) < 0.15 and abs(cal["intercept"]) < 0.15
    assert np.isnan(auc(np.ones(5), np.linspace(0, 1, 5)))
    assert auc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == 1.0


def test_nested_cv_auc_on_separable_data():
    rng = np.random.default_rng(2)
    y = np.array([0] * 40 + [1] * 20)
    Xb = rng.normal(0, 1, (60, 3)) + y[:, None] * 2.5
    Xb[0, 0] = np.nan                                   # imputed inside the folds
    res = nested_cv_auc(Xb, y, outer_repeats=1, inner_repeats=1, Cs=[0.1, 1.0])
    assert res["auc_mean"] > 0.9 and res["oof_prob"].shape == (60,)


def test_crossfit_uses_only_training_patients():
    rng = np.random.default_rng(3)
    n = 80
    ids = np.arange(1000, 1000 + n)
    sex = rng.integers(0, 2, n)
    early = rng.normal(0, 1, (n, 2))
    truth = (early[:, 0] > 0.3).astype(int)
    seen = []

    def fit_subtypes(train_ids):
        seen.append(set(train_ids))
        return truth[train_ids - 1000]

    out = crossfit_probabilities(ids, sex, early, fit_subtypes, n_splits=4, inner_repeats=1, Cs=[1.0])
    assert not np.isnan(out["prob"]).any()
    for f, train in enumerate(seen):                  # held-out patients never reach fit_subtypes
        assert not (train & set(ids[out["fold"] == f]))
    assert auc(truth, out["prob"]) > 0.85


def test_rapid_progression_top_quartile():
    change = np.array([1, 2, 3, 4, 5, 6, 7, 8, np.nan])
    r = rapid_progression(change)
    assert np.nansum(r) == 2 and np.isnan(r[-1])


def test_select_k_ignores_collapsed_judge():
    """Bug 7: a judging model that puts everyone in one cluster must not score PS = 1.0."""
    X = np.zeros((40, 3, 2)); M = np.ones_like(X)

    def collapsed(Xa, Ma, k, seed):
        return lambda Xb, Mb: np.zeros(len(Xb), int)

    out = select_k(X, M, collapsed, ks=(2,), n_repeats=2, n_null=10)
    row = out["table"][0]
    assert row["n_failed_splits"] == 4
    assert np.isnan(row["ps_mean"])
    assert out["best_k"] is None


def test_select_k_collapsed_test_model_is_a_failed_split():
    """Test and judge are treated alike: a model with fewer than k clusters fails the split."""
    X = np.zeros((40, 3, 2)); M = np.ones_like(X)
    calls = {"n": 0}

    def fit_predict(Xa, Ma, k, seed):
        calls["n"] += 1
        collapsed = calls["n"] % 2 == 1          # the "a" model collapses, the "b" model is fine
        return lambda Xb, Mb: (np.zeros(len(Xb), int) if collapsed else np.arange(len(Xb)) % k)

    row = select_k(X, M, fit_predict, ks=(2,), n_repeats=2, n_null=10)["table"][0]
    assert row["n_failed_splits"] == 4           # every split involves the collapsed model


def test_select_k_nan_ps_gives_p_one():
    X = np.zeros((8, 1, 1)); M = np.ones_like(X)

    def fit_predict(Xa, Ma, k, seed):
        return lambda Xb, Mb: np.arange(len(Xb))   # all singleton clusters, but >= k of them

    row = select_k(X, M, fit_predict, ks=(2,), n_repeats=1, n_null=10)["table"][0]
    assert np.isnan(row["ps_mean"]) and row["p_value"] == 1.0


def test_consensus_returns_exactly_k_groups_on_ties():
    """Bug 9: identical runs with 2 groups, asked for 3, must still give 3 groups."""
    runs = [np.array([0, 0, 0, 1, 1, 1])] * 5
    labels = consensus_labels(runs, 3)
    assert sorted(np.unique(labels)) == [0, 1, 2]


def test_summary_json_has_no_nan():
    """Bug 12: NaN (numpy or Python) must become null so summary.json is valid JSON."""
    import json
    from src.pipelines.rq1_reproduce import _jsonable
    s = json.dumps(_jsonable({"a": np.float64("nan"), "b": float("nan"), "c": np.array([1.0, np.nan]),
                              "d": np.int64(3)}), allow_nan=False)
    assert json.loads(s) == {"a": None, "b": None, "c": [1.0, None], "d": 3}


def test_select_k_evaluates_both_directions():
    rng = np.random.default_rng(0)
    pts = np.vstack([rng.normal(0, 0.3, (20, 2)), rng.normal(4, 0.3, (20, 2))])
    X, M = pts[:, None, :], np.ones((40, 1, 2))
    calls = {"fit": 0, "predict": 0}

    def fit_predict(Xa, Ma, k, seed):
        calls["fit"] += 1
        g = GaussianMixture(k, random_state=seed).fit(Xa[:, 0, :])

        def predict(Xb, Mb):
            calls["predict"] += 1
            return g.predict(Xb[:, 0, :])
        return predict

    out = select_k(X, M, fit_predict, ks=(2,), n_repeats=3, n_null=5)
    row = out["table"][0]
    assert row["n_splits_total"] == 6 and row["n_failed_splits"] == 0
    assert calls["fit"] == 6                       # models on A and on B in each repeat
    assert calls["predict"] == 12                  # 2 directions x (test model + judge) x 3 repeats


def test_consensus_linkage_methods_give_k_groups():
    rng = np.random.default_rng(4)
    runs = [rng.integers(0, 3, 30) for _ in range(6)]
    for method in ("complete", "average"):
        assert len(np.unique(consensus_labels(runs, 4, method=method))) == 4


def test_nested_cv_auc_random_forest():
    rng = np.random.default_rng(5)
    y = np.array([0] * 30 + [1] * 20)
    Xb = rng.normal(0, 1, (50, 3)) + y[:, None] * 2.0
    Xb[0, 0] = np.nan
    res = nested_cv_auc(Xb, y, model="rf", outer_repeats=1, rf_params={"n_estimators": 20})
    assert res["model"] == "rf" and res["params"]["n_estimators"] == 20
    assert res["oof_prob"].shape == (50,) and res["n_folds"] == 5 and res["auc_mean"] > 0.8


def test_nested_cv_auc_logistic_reports_chosen_c():
    rng = np.random.default_rng(6)
    y = np.array([0] * 30 + [1] * 20)
    Xb = rng.normal(0, 1, (50, 3)) + y[:, None] * 2.0
    res = nested_cv_auc(Xb, y, outer_repeats=1, inner_repeats=1)
    assert res["model"] == "logistic" and len(res["params"]) == 5
    assert res["oof_prob"].shape == (50,)

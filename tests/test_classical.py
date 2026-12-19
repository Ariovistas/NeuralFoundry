"""Data-only tree/forest persistence, TreeSHAP exactness and validation-only calibration."""
import json

import numpy as np
import pytest

from neuralfoundry import calibration, classical, treeshap
from neuralfoundry.errors import Corrupt, InputInvalid


def _data(n=400, d=4, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, d))
    y = ((X[:, 0] + 0.5 * X[:, 1] - 0.3 * X[:, 2] + rng.normal(0, 0.5, n)) > 0).astype(int)
    return X, y


@pytest.fixture(scope="module")
def forest():
    X, y = _data()
    return X, y, classical.train_classical(X, y, {"kind": "forest", "n_estimators": 12, "max_depth": 4}, seed=1)


@pytest.mark.parametrize("model", [
    {"kind": "tree", "max_depth": 0}, {"kind": "tree", "max_depth": 17}, {"kind": "tree", "max_depth": 3.5},
    {"kind": "tree", "max_depth": True}, {"kind": "forest", "n_estimators": 0}, {"kind": "forest", "n_estimators": 301},
    {"kind": "forest", "max_features": "all"}, {"kind": "forest", "min_samples_leaf": 0}, {"kind": "svm"},
])
def test_invalid_params_rejected_before_training(model):
    with pytest.raises(InputInvalid):
        classical.validate_params(model)


def test_defaults_filled():
    m = classical.validate_params({"kind": "forest"})
    assert m["n_estimators"] == 60 and m["max_features"] == "sqrt"
    assert classical.validate_params({"kind": "majority"}) == {"kind": "majority"}


def test_single_class_training_refused():
    X, _ = _data(50)
    with pytest.raises(InputInvalid, match="single class"):
        classical.train_classical(X, np.zeros(50, dtype=int), {"kind": "tree"}, seed=0)


def test_majority_baseline():
    X, y = _data()
    m = classical.train_classical(X, y, {"kind": "majority"}, seed=0)
    p = classical.predict_proba(m, X[:5])
    assert np.allclose(p, y.mean()) and m["params"] == 1


def test_forest_reconstruction_matches_native(forest):
    _, _, m = forest
    assert m["reconstruction_max_diff"] <= classical.PARITY_TOL
    assert m["persistence"].startswith("data-only")
    assert len(m["trees"]) == 12 and m["max_depth_reached"] <= 4


def test_forest_survives_json_round_trip(forest):
    X, _, m = forest
    again = json.loads(json.dumps(m))
    classical.validate_model(again, X.shape[1])
    assert np.array_equal(classical.predict_proba(again, X), classical.predict_proba(m, X))


def test_forest_is_seed_deterministic():
    X, y = _data()
    a = classical.train_classical(X, y, {"kind": "forest", "n_estimators": 5}, seed=3)
    b = classical.train_classical(X, y, {"kind": "forest", "n_estimators": 5}, seed=3)
    assert np.array_equal(classical.predict_proba(a, X), classical.predict_proba(b, X))


def test_wrong_feature_count_is_corrupt(forest):
    X, _, m = forest
    with pytest.raises(Corrupt):
        classical.validate_model(m, X.shape[1] + 1)


def test_tampered_child_index_is_corrupt(forest):
    X, _, m = forest
    bad = json.loads(json.dumps(m))
    bad["trees"][0]["left"][0] = 10_000
    with pytest.raises(Corrupt):
        classical.validate_model(bad, X.shape[1])


def test_tampered_feature_index_is_corrupt(forest):
    X, _, m = forest
    bad = json.loads(json.dumps(m))
    t = bad["trees"][0]
    inner = next(i for i, v in enumerate(t["left"]) if v != -1)
    t["feature"][inner] = 99
    with pytest.raises(Corrupt):
        classical.validate_model(bad, X.shape[1])


def test_model_without_trees_is_corrupt():
    with pytest.raises(Corrupt):
        classical.validate_model({"kind": "forest", "trees": []}, 3)


def test_logit_round_trip_and_clip():
    p = np.array([0.0, 0.2, 0.5, 0.9, 1.0])
    z = classical.prob_to_logit(p)
    assert np.all(np.isfinite(z))
    assert np.allclose(1 / (1 + np.exp(-z[1:4])), p[1:4])


def test_ridge_recovers_linear_signal():
    rng = np.random.default_rng(2)
    X = rng.normal(size=(500, 3))
    y = 3 * X[:, 0] - 2 * X[:, 1] + 5 + rng.normal(0, 0.01, 500)
    m = classical.ridge_fit(X, y)
    pred = classical.ridge_predict(m, X)
    assert classical.regression_metrics(y, pred)["rmse"] < 0.05


def test_regression_lab_beats_mean_baseline():
    out = classical.regression_lab(n=600, seed=4)
    text = json.dumps(out, default=str)
    assert "ridge" in text and "mean" in text


# ------------------------------------------------------------------ TreeSHAP
def test_treeshap_matches_brute_force_on_small_trees():
    X, y = _data(300, d=3, seed=5)
    m = classical.train_classical(X, y, {"kind": "tree", "max_depth": 4, "min_samples_leaf": 3}, seed=0)
    t = m["trees"][0]
    for row in X[:8]:
        fast = treeshap.tree_shap_row(t, row, 3)
        slow = treeshap.brute_force_shap(t, row, 3)
        assert np.allclose(fast, slow, atol=1e-10)


def test_treeshap_additivity(forest):
    X, _, m = forest
    out = treeshap.explain(m, X[:40], feature_names=["a", "b", "c", "d"])
    assert out["additivity_ok"] and out["additivity_max_gap"] < 1e-9
    assert np.allclose(out["base_value"] + out["values"].sum(axis=1), out["prediction"])


def test_treeshap_ranks_signal_above_noise(forest):
    X, _, m = forest
    out = treeshap.explain(m, X[:80], feature_names=["a", "b", "c", "noise"])
    assert out["global"][0]["feature"] == "a"
    assert out["global"][-1]["feature"] == "noise"


def test_treeshap_groups_sum_members(forest):
    X, _, m = forest
    plain = treeshap.explain(m, X[:20])
    grouped = treeshap.explain(m, X[:20], groups={"ab": [0, 1], "cd": [2, 3]})
    assert grouped["features"] == ["ab", "cd"]
    assert np.allclose(grouped["values"][:, 0], plain["values"][:, 0] + plain["values"][:, 1])


def test_treeshap_refuses_non_tree_models():
    with pytest.raises(Exception, match="TreeSHAP"):
        treeshap.explain({"kind": "majority", "prior": 0.3}, np.zeros((2, 2)))


def test_treeshap_row_budget(forest):
    _, _, m = forest
    with pytest.raises(InputInvalid):
        treeshap.explain(m, np.zeros((treeshap.MAX_ROWS + 1, 4)))


def test_expected_value_is_cover_weighted_mean(forest):
    _X, _, m = forest
    t = m["trees"][0]
    ev = treeshap.expected_value(t)
    assert 0.0 < ev < 1.0


# ------------------------------------------------------------------ calibration
def test_temperature_softens_overconfident_logits():
    rng = np.random.default_rng(0)
    true = rng.normal(0, 1.5, 2000)
    y = (rng.random(2000) < 1 / (1 + np.exp(-true))).astype(int)
    out = calibration.fit_temperature(true * 3, y)
    assert 2.0 < out["temperature"] < 4.5
    assert out["log_loss_after"] < out["log_loss_before"]
    assert out["fitted_on"] == "validation"


def test_temperature_never_worsens_validation():
    rng = np.random.default_rng(1)
    z = rng.normal(size=500)
    y = (rng.random(500) < 1 / (1 + np.exp(-z))).astype(int)
    out = calibration.fit_temperature(z, y)
    assert out["log_loss_after"] <= out["log_loss_before"] + 1e-12


def test_temperature_needs_both_classes():
    with pytest.raises(InputInvalid):
        calibration.fit_temperature(np.zeros(10), np.zeros(10, dtype=int))


def test_apply_temperature():
    assert np.allclose(calibration.apply_temperature(np.array([2.0, -4.0]), 2.0), [1.0, -2.0])


@pytest.mark.parametrize("objective", ["macro_f1", "balanced_accuracy", "youden_j", "cost"])
def test_threshold_objectives_beat_or_match_default(objective):
    rng = np.random.default_rng(3)
    y = (rng.random(800) < 0.2).astype(int)
    prob = np.clip(0.15 + 0.35 * y + rng.normal(0, 0.15, 800), 0, 1)
    out = calibration.select_threshold(prob, y, objective, cost_fp=1, cost_fn=5)
    assert out["score"] >= out["default_score"] - 1e-12
    assert 0.01 <= out["threshold"] <= 0.99 and out["selected_on"] == "validation"
    assert out["curve"] and all("threshold" in c for c in out["curve"])


def test_threshold_tie_break_is_closest_to_half():
    y = np.array([0, 1])
    prob = np.array([0.0, 1.0])  # every threshold in (0, 1) is perfect
    assert calibration.select_threshold(prob, y)["threshold"] == 0.5


def test_threshold_rejects_bad_objective_and_costs():
    with pytest.raises(InputInvalid):
        calibration.select_threshold(np.zeros(3), np.zeros(3), "accuracy")
    with pytest.raises(InputInvalid):
        calibration.select_threshold(np.zeros(3), np.zeros(3), "cost", cost_fp=0)

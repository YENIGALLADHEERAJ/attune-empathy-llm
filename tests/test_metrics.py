import pytest

from emo.metrics import bootstrap_macro_f1_ci, emotion_scores, mean_std


def test_macro_f1_perfect_is_1():
    s = emotion_scores(["joy", "anger", "joy"], ["joy", "anger", "joy"])
    assert s["macro_f1"] == 1.0
    assert s["accuracy"] == 1.0
    assert s["n_unparsed"] == 0


def test_none_prediction_counts_wrong():
    s = emotion_scores(["joy", "joy"], ["joy", None])
    assert s["accuracy"] == 0.5
    assert s["n_unparsed"] == 1


def test_all_none_does_not_crash():
    s = emotion_scores(["joy", "anger"], [None, None])
    assert s["macro_f1"] == 0.0


def test_mean_std_known_values():
    mean, std = mean_std([1.0, 2.0, 3.0])
    assert mean == pytest.approx(2.0)
    assert std == pytest.approx(1.0)


def test_bootstrap_ci_contains_point_estimate_and_is_deterministic():
    y_true = ["joy", "anger", "joy", "sadness"] * 25
    y_pred = ["joy", "anger", "sadness", "sadness"] * 25
    point = emotion_scores(y_true, y_pred)["macro_f1"]
    low, high = bootstrap_macro_f1_ci(y_true, y_pred, n_boot=200, seed=1)
    assert low <= point <= high
    assert (low, high) == bootstrap_macro_f1_ci(y_true, y_pred, n_boot=200, seed=1)


def test_bootstrap_ci_perfect_predictions_is_degenerate():
    y = ["joy", "anger"] * 20
    assert bootstrap_macro_f1_ci(y, y, n_boot=50, seed=0) == (1.0, 1.0)


def test_mean_std_single_value():
    assert mean_std([0.5]) == (0.5, 0.0)

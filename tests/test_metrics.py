import pytest

from emo.metrics import emotion_scores, mean_std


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


def test_mean_std_single_value():
    assert mean_std([0.5]) == (0.5, 0.0)

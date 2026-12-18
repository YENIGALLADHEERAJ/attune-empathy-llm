import pytest

from emo.judge import compare
from emo.stats import win_rate_ci


def items(*replies):
    return [{"id": str(i), "user": "u", "reply": r} for i, r in enumerate(replies)]


def longer_wins(user, x, y):
    return "x" if len(x) >= len(y) else "y"


def test_order_swap_disagreement_is_tie():
    always_x = lambda user, x, y: "x"  # pure position bias
    assert compare(items("aaa", "b"), items("c", "dddd"), always_x) == ["tie", "tie"]


def test_consistent_judge_gives_wins():
    out = compare(items("long reply", "x"), items("short", "much longer reply"), longer_wins)
    assert out == ["a", "b"]


def test_mismatched_ids_raise():
    with pytest.raises(ValueError):
        compare(items("a"), [{"id": "other", "user": "u", "reply": "b"}], longer_wins)


def test_win_rate_ci_all_wins():
    rate, low, high = win_rate_ci(["a"] * 20)
    assert rate == 1.0 and high == pytest.approx(1.0)
    assert 0.8 < low < 1.0


def test_win_rate_excludes_ties():
    rate, _, _ = win_rate_ci(["a", "tie", "b", "tie"])
    assert rate == 0.5


def test_win_rate_all_ties_is_nan():
    rate, low, high = win_rate_ci(["tie", "tie"])
    assert rate != rate and low != low and high != high

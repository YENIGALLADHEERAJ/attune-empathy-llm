import pytest

from emo.data import (
    ed_example,
    empathetic_rows,
    goemotions_rows,
    go_example,
    load_empathetic,
    load_goemotions,
    subsample,
)
from emo.labels import ED_TO_GO, EMOTIONS


def test_goemotions_single_label_only():
    names = ["admiration", "amusement", "anger"]
    split = [
        {"text": "a", "labels": [0]},
        {"text": "b", "labels": [0, 1]},
        {"text": "c", "labels": []},
        {"text": "d", "labels": [2]},
    ]
    assert goemotions_rows(split, names) == [
        {"text": "a", "label": "admiration"},
        {"text": "d", "label": "anger"},
    ]


def test_empathetic_rows_takes_first_user_then_next_assistant():
    split = [
        {
            "conv_id": "c1",
            "emotion": "sad",
            "conversations": [
                {"role": "user", "content": "I lost my dog."},
                {"role": "assistant", "content": "I'm so sorry."},
                {"role": "user", "content": "Thanks."},
            ],
        },
        {"conv_id": "c2", "emotion": "sad", "conversations": [{"role": "user", "content": "hi"}]},
    ]
    assert empathetic_rows(split) == [
        {"conv_id": "c1", "emotion": "sad", "user": "I lost my dog.", "reply": "I'm so sorry."}
    ]


def test_ed_to_go_values_in_emotions_or_none():
    assert all(v is None or v in EMOTIONS for v in ED_TO_GO.values())


def test_ed_example_skips_unmapped_emotion():
    row = {"conv_id": "c", "emotion": "nostalgic", "user": "u", "reply": "r"}
    assert ed_example(row) is None


def test_ed_example_maps_label_and_keeps_reply():
    row = {"conv_id": "c", "emotion": "lonely", "user": "u", "reply": "r"}
    ex = ed_example(row)
    assert ex["label"] == "sadness"
    assert ex["messages"][-1]["content"] == "emotion: sadness\nr"


def test_go_example_is_classify_only():
    ex = go_example({"text": "t", "label": "joy"})
    assert ex["messages"][-1]["content"] == "emotion: joy"


def test_subsample_is_deterministic_and_bounded():
    rows = list(range(100))
    assert subsample(rows, 10, seed=1) == subsample(rows, 10, seed=1)
    assert len(subsample(rows, 1000)) == 100


@pytest.mark.data
def test_no_conv_id_in_two_splits():
    splits = load_empathetic()
    ids = {s: {r["conv_id"] for r in rows} for s, rows in splits.items()}
    assert not ids["train"] & ids["validation"]
    assert not ids["train"] & ids["test"]
    assert not ids["validation"] & ids["test"]


@pytest.mark.data
def test_goemotions_real_labels_valid_and_single():
    splits = load_goemotions()
    assert all(r["label"] in EMOTIONS for rows in splits.values() for r in rows)
    assert len(splits["train"]) > 30000

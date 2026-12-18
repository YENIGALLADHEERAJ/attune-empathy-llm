"""Load GoEmotions and EmpatheticDialogues into flat rows, and turn rows into training examples."""
from __future__ import annotations

import random
from typing import Any

from emo.labels import ED_TO_GO
from emo.prompts import format_example

SEED = 42
GO_DATASET = "google-research-datasets/go_emotions"
GO_CONFIG = "simplified"
ED_DATASET = "Estwld/empathetic_dialogues_llm"
SPLITS = ("train", "validation", "test")


def goemotions_rows(split: Any, names: list[str]) -> list[dict[str, str]]:
    """Keep only rows with exactly one label (multi-label rows are dropped, never truncated)."""
    return [
        {"text": r["text"], "label": names[r["labels"][0]]}
        for r in split
        if len(r["labels"]) == 1
    ]


def empathetic_rows(split: Any) -> list[dict[str, str]]:
    """First user message and the assistant reply that follows it, one row per conversation."""
    rows = []
    for r in split:
        turns = r["conversations"]
        first_user = next((i for i, t in enumerate(turns) if t["role"] == "user"), None)
        if first_user is None:
            continue
        reply = next((t["content"] for t in turns[first_user + 1:] if t["role"] == "assistant"), None)
        if not reply:
            continue
        rows.append(
            {
                "conv_id": r["conv_id"],
                "emotion": r["emotion"],
                "user": turns[first_user]["content"],
                "reply": reply,
            }
        )
    return rows


def load_goemotions() -> dict[str, list[dict[str, str]]]:
    from datasets import load_dataset

    ds = load_dataset(GO_DATASET, GO_CONFIG)
    names = ds["train"].features["labels"].feature.names
    return {s: goemotions_rows(ds[s], names) for s in SPLITS}


def load_empathetic() -> dict[str, list[dict[str, str]]]:
    from datasets import load_dataset

    ds = load_dataset(ED_DATASET)
    source_name = {"train": "train", "validation": "valid", "test": "test"}  # the copy calls it "valid"
    return {s: empathetic_rows(ds[source_name[s]]) for s in SPLITS}


def subsample(rows: list[Any], n: int, seed: int = SEED) -> list[Any]:
    """Deterministic sample without replacement; returns everything if n >= len(rows)."""
    return random.Random(seed).sample(rows, min(n, len(rows)))


def go_example(row: dict[str, str]) -> dict[str, Any]:
    """Classify-only example (no reply)."""
    ex = format_example(row["text"], row["label"], None)
    return {**ex, "source": "goemotions", "label": row["label"]}


def ed_example(row: dict[str, str]) -> dict[str, Any] | None:
    """Joint example; None when the EmpatheticDialogues emotion has no GoEmotions label."""
    label = ED_TO_GO.get(row["emotion"])
    if label is None:
        return None
    ex = format_example(row["user"], label, row["reply"])
    return {**ex, "source": "empathetic", "label": label, "conv_id": row["conv_id"]}

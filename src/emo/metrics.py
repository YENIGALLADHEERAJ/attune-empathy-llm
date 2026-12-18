"""Emotion metrics. A prediction of None (unparseable model output) always counts as wrong."""
from __future__ import annotations

import statistics

import numpy as np
from sklearn.metrics import accuracy_score, f1_score

UNPARSED = "__unparsed__"


def emotion_scores(y_true: list[str], y_pred: list[str | None]) -> dict[str, float | int]:
    """Macro-F1 over the labels present in y_true, plus accuracy and the unparsed count."""
    pred = [UNPARSED if p is None else p for p in y_pred]
    labels = sorted(set(y_true))
    return {
        "macro_f1": float(f1_score(y_true, pred, labels=labels, average="macro", zero_division=0)),
        "accuracy": float(accuracy_score(y_true, pred)),
        "n_unparsed": sum(p is None for p in y_pred),
        "n": len(y_true),
    }


def bootstrap_macro_f1_ci(
    y_true: list[str], y_pred: list[str | None], n_boot: int = 1000, seed: int = 0, alpha: float = 0.05
) -> tuple[float, float]:
    """Percentile bootstrap CI for macro-F1, resampling test examples.

    This captures test-set sampling noise only, not variation between training runs.
    """
    rng = np.random.default_rng(seed)
    n = len(y_true)
    scores = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        scores.append(emotion_scores([y_true[i] for i in idx], [y_pred[i] for i in idx])["macro_f1"])
    low, high = np.quantile(scores, [alpha / 2, 1 - alpha / 2])
    return float(low), float(high)


def mean_std(values: list[float]) -> tuple[float, float]:
    """Mean and sample standard deviation (ddof=1); std is 0.0 for a single value."""
    if len(values) < 2:
        return float(values[0]), 0.0
    return statistics.fmean(values), statistics.stdev(values)

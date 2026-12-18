"""Turn measured results into the rows shown on the website and in the README. Only measured numbers go in."""
from __future__ import annotations

from emo.metrics import mean_std


def _fmt(values: list[float]) -> str:
    mean, std = mean_std(values)
    return f"{mean:.3f} ± {std:.3f} ({len(values)} seeds)" if len(values) > 1 else f"{mean:.3f} (1 run)"


def build_rows(
    clf_f1: list[float] | None,
    zeroshot_f1: float | None,
    tuned_f1: list[float] | None,
    win: tuple[float, float, float] | None,
    ties: int | None = None,
    tuned_ci: tuple[float, float] | None = None,
    roberta_f1: list[float] | None = None,
) -> list[list[str]]:
    """Each argument is optional: a missing result simply has no row (nothing is invented).

    A single tuned run has no seed variance; when `tuned_ci` is given it is shown as a test-set bootstrap interval.
    """
    rows: list[list[str]] = []
    if tuned_f1:
        label = "Attune emotion macro-F1 (GoEmotions test)"
        if len(tuned_f1) == 1 and tuned_ci is not None:
            rows.append([label, f"{tuned_f1[0]:.3f} (95% CI {tuned_ci[0]:.3f}-{tuned_ci[1]:.3f}, 1 run, test-set bootstrap)"])
        else:
            rows.append([label, _fmt(tuned_f1)])
    if clf_f1:
        rows.append(["DistilBERT baseline", _fmt(clf_f1)])
    if roberta_f1:
        rows.append(["RoBERTa-base baseline", _fmt(roberta_f1)])
    if zeroshot_f1 is not None:
        rows.append(["Untuned Qwen, zero-shot", f"{zeroshot_f1:.3f}"])
    if win is not None and win[0] == win[0]:  # not NaN
        suffix = f", {ties} ties" if ties is not None else ""
        rows.append(["Reply win rate vs untuned (LLM judge)", f"{win[0]:.0%} (95% CI {win[1]:.0%}-{win[2]:.0%}{suffix})"])
    return rows

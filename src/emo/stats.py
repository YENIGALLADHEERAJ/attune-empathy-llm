"""Win-rate statistics for the pairwise reply comparison."""
from __future__ import annotations

import math


def win_rate_ci(outcomes: list[str], alpha: float = 0.05) -> tuple[float, float, float]:
    """Win rate of "a" among decisive outcomes ("a" or "b"), with a Wilson interval.

    Ties are excluded (report their count separately). Returns (rate, low, high).
    """
    decisive = [o for o in outcomes if o in ("a", "b")]
    n = len(decisive)
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    wins = decisive.count("a")
    z = _z(1 - alpha / 2)
    p = wins / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return p, max(0.0, centre - half), min(1.0, centre + half)


def _z(q: float) -> float:
    """Normal quantile via bisection on erf, enough precision for a 95% interval."""
    lo, hi = 0.0, 8.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if 0.5 * (1 + math.erf(mid / math.sqrt(2))) < q:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2

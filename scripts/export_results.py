"""Collect measured results from runs/ into web/results.json (shown on the website). Prints the rows too."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from emo.report import build_rows  # noqa: E402

RUNS = ROOT / "runs"


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def main() -> list[list[str]]:
    clf = load(RUNS / "clf_summary.json")
    roberta = load(RUNS / "roberta_summary.json")
    zero = load(RUNS / "zeroshot" / "metrics.json")
    judge = load(RUNS / "judge.json")
    tuned = [load(p) for p in sorted(RUNS.glob("qlora_r16_seed[0-9]/eval_emotion.json"))]
    tuned_f1 = [t["goemotions_classify"]["macro_f1"] for t in tuned if t]
    tuned_ci = tuned[0]["goemotions_classify"]["macro_f1_ci95"] if len(tuned_f1) == 1 else None
    rows = build_rows(
        [s["macro_f1"] for s in clf["per_seed"]] if clf else None,
        zero["macro_f1"] if zero else None,
        tuned_f1 or None,
        (judge["win_rate_tuned"], *judge["ci95"]) if judge else None,
        ties=judge["ties"] if judge else None,
        tuned_ci=tuned_ci,
        roberta_f1=[s["macro_f1"] for s in roberta["per_seed"]] if roberta else None,
    )
    (ROOT / "web" / "results.json").write_text(json.dumps({"rows": rows}, indent=2, ensure_ascii=False), encoding="utf-8")
    for r in rows:
        print(f"{r[0]}: {r[1]}")
    return rows


if __name__ == "__main__":
    main()

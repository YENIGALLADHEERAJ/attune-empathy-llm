"""Judge tuned vs base replies (order-swapped), write runs/judge.json and a blind 50-pair file for manual review."""
from __future__ import annotations

import csv
import json
import random
from pathlib import Path

from emo import runlog
from emo.judge import compare, local_judge
from emo.modeling import load_model
from emo.stats import win_rate_ci

N_MANUAL = 50


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_manual_review(tuned: list[dict], base: list[dict], out_csv: Path, key_path: Path, seed: int = 0) -> None:
    """50 random pairs with the two replies in random order. The key stays out of the CSV so the rating is blind."""
    rng = random.Random(seed)
    idx = rng.sample(range(len(tuned)), min(N_MANUAL, len(tuned)))
    key, rows = {}, []
    for i in idx:
        tuned_first = rng.random() < 0.5
        r1, r2 = (tuned[i]["reply"], base[i]["reply"]) if tuned_first else (base[i]["reply"], tuned[i]["reply"])
        key[tuned[i]["id"]] = "tuned_first" if tuned_first else "base_first"
        rows.append({"id": tuned[i]["id"], "user": tuned[i]["user"], "reply_1": r1, "reply_2": r2, "your_pick (1 or 2)": ""})
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    key_path.write_text(json.dumps(key, indent=2), encoding="utf-8")


def main() -> dict:
    tuned = read_jsonl(runlog.RUNS / "replies_tuned.jsonl")
    base = read_jsonl(runlog.RUNS / "replies_base.jsonl")
    model, tok = load_model(None)  # judge = the untuned local model (no API key); see README known limits
    outcomes = compare(tuned, base, local_judge(model, tok))
    rate, low, high = win_rate_ci(outcomes)
    result = {
        "n": len(outcomes), "tuned_wins": outcomes.count("a"), "base_wins": outcomes.count("b"),
        "ties": outcomes.count("tie"), "win_rate_tuned": rate, "ci95": [low, high],
        "judge": "untuned Qwen2.5-3B-Instruct, order-swapped, disagreement = tie",
    }
    (runlog.RUNS / "judge.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    write_manual_review(tuned, base, runlog.ROOT / "docs" / "manual_review.csv", runlog.RUNS / "manual_review_key.json")
    return result


if __name__ == "__main__":
    print(json.dumps(main(), indent=2))

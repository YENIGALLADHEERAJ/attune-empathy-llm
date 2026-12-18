"""Baseline: the untuned Qwen2.5-3B-Instruct prompted to output `emotion: <label>`, scored on GoEmotions test."""
from __future__ import annotations

import json
from pathlib import Path

from emo import runlog
from emo.metrics import emotion_scores
from emo.modeling import MODEL_ID, generate_batch, load_model
from emo.prompts import build_messages, parse_output

TEST = runlog.ROOT / "data" / "processed" / "test.jsonl"


def load_go_test() -> list[dict]:
    rows = [json.loads(line) for line in Path(TEST).read_text(encoding="utf-8").splitlines()]
    return [r for r in rows if r["source"] == "goemotions"]


def run() -> dict:
    rows = load_go_test()
    run_dir = runlog.start_run("zeroshot", {"model": MODEL_ID, "task": "classify", "n": len(rows)}, seed=0)
    model, tok = load_model()
    prompts = [build_messages(r["messages"][1]["content"], joint=False) for r in rows]
    outs = generate_batch(model, tok, prompts, max_new_tokens=12, batch_size=16)
    preds = [parse_output(o)[0] for o in outs]
    metrics = emotion_scores([r["label"] for r in rows], preds)
    runlog.write_metrics(run_dir, metrics)
    return metrics


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))

"""Generate replies for the same fixed set of EmpatheticDialogues test prompts, from the base or the tuned model."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from emo import runlog
from emo.data import SEED, subsample
from emo.modeling import generate_batch, load_model
from emo.prompts import build_messages, parse_output, strip_label_line

TEST = runlog.ROOT / "data" / "processed" / "test.jsonl"


def prompts_for_eval(n: int) -> list[dict]:
    rows = [json.loads(line) for line in Path(TEST).read_text(encoding="utf-8").splitlines()]
    ed = [r for r in rows if r["source"] == "empathetic"]
    chosen = subsample(ed, n, SEED)
    return [{"id": r["conv_id"], "user": r["messages"][1]["content"]} for r in chosen]


def run(model_name: str, run_dir: str | None, n: int = 200) -> str:
    """model_name is "base" or "tuned" (tuned needs run_dir). Returns the path of the jsonl written."""
    if model_name not in ("base", "tuned"):
        raise ValueError("model_name must be 'base' or 'tuned'")
    items = prompts_for_eval(n)
    model, tok = load_model(str(Path(run_dir) / "adapter") if model_name == "tuned" else None)
    outs = generate_batch(
        model, tok, [build_messages(i["user"], joint=True) for i in items], max_new_tokens=160, batch_size=8
    )
    path = runlog.RUNS / f"replies_{model_name}.jsonl"
    with path.open("w", encoding="utf-8") as f:
        for item, raw in zip(items, outs):
            # the base model may not follow the emotion-line format; keep its text as the reply either way
            reply = strip_label_line(parse_output(raw)[1]) or raw.strip()
            f.write(json.dumps({**item, "reply": reply}, ensure_ascii=False) + "\n")
    return str(path)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["base", "tuned"], required=True)
    ap.add_argument("--run-dir")
    ap.add_argument("--n", type=int, default=200)
    a = ap.parse_args()
    print(run(a.model, a.run_dir, a.n))

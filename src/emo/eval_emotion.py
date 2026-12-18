"""Score the fine-tuned adapter on emotion: GoEmotions test (classify prompt) and EmpatheticDialogues test (joint prompt)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from emo import runlog
from emo.metrics import bootstrap_macro_f1_ci, emotion_scores
from emo.modeling import generate_batch, load_model
from emo.prompts import build_messages, parse_output

TEST = runlog.ROOT / "data" / "processed" / "test.jsonl"
ED_EVAL_N = 500  # secondary metric on a fixed prefix; keeps evaluation to a few minutes


def run(run_dir: str) -> dict:
    rows = [json.loads(line) for line in Path(TEST).read_text(encoding="utf-8").splitlines()]
    go = [r for r in rows if r["source"] == "goemotions"]
    ed = [r for r in rows if r["source"] == "empathetic"][:ED_EVAL_N]
    model, tok = load_model(str(Path(run_dir) / "adapter"))
    out = {}
    for name, subset, joint, tokens in (("goemotions_classify", go, False, 12), ("empathetic_joint", ed, True, 12)):
        prompts = [build_messages(r["messages"][1]["content"], joint=joint) for r in subset]
        preds = [parse_output(o)[0] for o in generate_batch(model, tok, prompts, max_new_tokens=tokens, batch_size=16)]
        truth = [r["label"] for r in subset]
        low, high = bootstrap_macro_f1_ci(truth, preds)
        out[name] = {**emotion_scores(truth, preds), "macro_f1_ci95": [low, high]}
    (Path(run_dir) / "eval_emotion.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    print(json.dumps(run(ap.parse_args().run_dir), indent=2))

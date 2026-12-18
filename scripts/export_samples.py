"""Record real replies from the tuned model into web/samples.json (what the GitHub Pages site shows)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from emo.infer import respond  # noqa: E402
from emo.modeling import generate_batch, load_model  # noqa: E402

PROMPTS = [
    "I finally told my sister the truth, and I can't stop shaking.",
    "I got the job. I keep rereading the email because I can't believe it.",
    "My dog of 14 years passed away this morning and the house is so quiet.",
    "My manager took credit for my work again, in front of everyone.",
    "I have a big presentation tomorrow and my mind keeps spiralling.",
    "Today was just an ordinary day.",
]


def main(adapter_dir: str) -> None:
    model, tok = load_model(adapter_dir)
    gen = lambda messages: generate_batch(model, tok, [messages], max_new_tokens=160)[0]  # noqa: E731
    out = [{"text": p, **{k: v for k, v in respond(p, gen).items() if k in ("emotion", "reply")}} for p in PROMPTS]
    path = Path(__file__).resolve().parents[1] / "web" / "samples.json"
    path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {len(out)} samples to {path}")


if __name__ == "__main__":
    main(sys.argv[1])

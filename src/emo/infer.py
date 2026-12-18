"""Single entry point for the demo: guards, model call, output parsing."""
from __future__ import annotations

from typing import Any, Callable

from emo.prompts import build_messages, parse_output
from emo.safety import SAFE_MESSAGE, is_crisis

MAX_CHARS = 1000
EMPTY_REPLY = "Tell me a little about how you're feeling, and I'll listen."
FALLBACK_REPLY = "I'm here and listening. Could you tell me a bit more?"

Generate = Callable[[list[dict[str, str]]], str]


def respond(text: str | None, generate: Generate | None = None) -> dict[str, Any]:
    """Return {"emotion", "reply", "blocked", "truncated"}; `generate` is injectable for tests."""
    text = (text or "").strip()
    if not text:
        return {"emotion": None, "reply": EMPTY_REPLY, "blocked": False, "truncated": False}
    if is_crisis(text):
        return {"emotion": None, "reply": SAFE_MESSAGE, "blocked": True, "truncated": False}
    truncated = len(text) > MAX_CHARS
    text = text[:MAX_CHARS]
    raw = (generate or _default_generate())(build_messages(text, joint=True))
    emotion, reply = parse_output(raw)
    return {"emotion": emotion, "reply": reply or FALLBACK_REPLY, "blocked": False, "truncated": truncated}


_cached: Generate | None = None


def is_ready() -> bool:
    """True once the model has been loaded (the first request or the preload loads it)."""
    return _cached is not None


def preload() -> None:
    """Load the model now, so the first visitor does not wait for it."""
    _default_generate()


def _default_generate() -> Generate:
    """Load the fine-tuned model once (adapter dir from EMO_ADAPTER, else the base model)."""
    global _cached
    if _cached is None:
        import os

        from emo.modeling import generate_batch, load_model

        model, tok = load_model(os.environ.get("EMO_ADAPTER"))
        _cached = lambda messages: generate_batch(model, tok, [messages], max_new_tokens=160)[0]  # noqa: E731
    return _cached

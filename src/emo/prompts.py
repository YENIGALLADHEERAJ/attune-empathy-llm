"""Chat formatting and output parsing for the emotion + empathetic-reply model."""
from __future__ import annotations

import re

from emo.labels import EMOTIONS

SYSTEM_JOINT = (
    "You are a warm, attentive listener. First name the emotion the user is feeling, "
    "then reply with empathy. Answer in this format:\nemotion: <label>\n<reply>\n"
    "Labels: " + ", ".join(EMOTIONS) + "."
)
SYSTEM_CLASSIFY = (
    "Name the emotion in the user's message. Answer only in this format:\nemotion: <label>\n"
    "Labels: " + ", ".join(EMOTIONS) + "."
)

_LABEL_RE = re.compile(r"^\s*emotion:\s*([A-Za-z]+)\s*(?:\n|$)", re.IGNORECASE)


def build_messages(user: str, joint: bool) -> list[dict[str, str]]:
    """System + user messages used at inference time."""
    return [
        {"role": "system", "content": SYSTEM_JOINT if joint else SYSTEM_CLASSIFY},
        {"role": "user", "content": user},
    ]


def format_example(user: str, emotion: str, reply: str | None) -> dict[str, list[dict[str, str]]]:
    """Training example. `reply is None` means the classify-only target."""
    target = f"emotion: {emotion}" if reply is None else f"emotion: {emotion}\n{reply}"
    messages = build_messages(user, joint=reply is not None)
    messages.append({"role": "assistant", "content": target})
    return {"messages": messages}


_ANY_LABEL_LINE = re.compile(r"^\s*emotion:[^\n]*(?:\n|$)", re.IGNORECASE)


def strip_label_line(text: str) -> str:
    """Drop a leading `emotion: ...` line whatever its value, so format leakage never counts as reply text."""
    return _ANY_LABEL_LINE.sub("", text, count=1).strip()


def parse_output(text: str) -> tuple[str | None, str]:
    """Split model output into (emotion, reply). Unknown or missing label -> (None, full text)."""
    match = _LABEL_RE.match(text)
    if not match:
        return None, text.strip()
    label = match.group(1).lower()
    if label not in EMOTIONS:
        return None, text.strip()
    return label, text[match.end():].strip()

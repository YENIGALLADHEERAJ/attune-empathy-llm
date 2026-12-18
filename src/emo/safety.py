"""Rule-based crisis-wording check. Matching messages never reach the model."""
from __future__ import annotations

import re

_CRISIS = re.compile(
    r"\b("
    r"kill(ing)? myself|suicid\w*|end(ing)? my (own )?life|take my (own )?life|"
    r"want(ed)? to die|wanna die|don'?t want to (live|be alive|exist)|better off dead|"
    r"hurt(ing)? myself|harm(ing)? myself|self[- ]?harm|cut(ting)? myself"
    r")\b",
    re.IGNORECASE,
)

SAFE_MESSAGE = (
    "I'm really sorry you're carrying this much right now, and I'm glad you said it out loud. "
    "I'm an AI model and can't give you the support a person can. If you might act on these "
    "thoughts, please contact your local emergency number now, or reach a crisis line: in the US "
    "you can call or text 988, and findahelpline.com lists free lines in other countries. "
    "If you can, tell someone you trust that you're not okay."
)


def is_crisis(text: str) -> bool:
    return bool(_CRISIS.search(text))

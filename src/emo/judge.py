"""Blind pairwise comparison of two reply sets. Every pair is judged twice with the order swapped."""
from __future__ import annotations

from typing import Any, Callable

# judge(user_message, reply_x, reply_y) -> "x" or "y"
Judge = Callable[[str, str, str], str]

JUDGE_PROMPT = (
    "A person shared this message:\n\"\"\"{user}\"\"\"\n\n"
    "Reply X:\n\"\"\"{x}\"\"\"\n\nReply Y:\n\"\"\"{y}\"\"\"\n\n"
    "Which reply is more empathetic, specific to what the person said, and appropriate? "
    "Answer with a single letter: X or Y."
)


def compare(a: list[dict[str, str]], b: list[dict[str, str]], judge: Judge) -> list[str]:
    """Return "a", "b" or "tie" per item. a and b are aligned lists of {"id","user","reply"}.

    A pair is a win only if the judge picks the same system in both orders; otherwise it is a tie,
    which neutralises position bias.
    """
    if [x["id"] for x in a] != [x["id"] for x in b]:
        raise ValueError("reply sets must cover the same ids in the same order")
    outcomes = []
    for ra, rb in zip(a, b):
        first = judge(ra["user"], ra["reply"], rb["reply"])    # a shown as X
        second = judge(ra["user"], rb["reply"], ra["reply"])   # a shown as Y
        if first == "x" and second == "y":
            outcomes.append("a")
        elif first == "y" and second == "x":
            outcomes.append("b")
        else:
            outcomes.append("tie")
    return outcomes


def local_judge(model: Any, tok: Any) -> Judge:
    """Judge backed by the local model (no API key). Known limit: same family as the systems compared."""
    from emo.modeling import generate_batch

    def judge(user: str, x: str, y: str) -> str:
        prompt = [{"role": "user", "content": JUDGE_PROMPT.format(user=user, x=x, y=y)}]
        out = generate_batch(model, tok, [prompt], max_new_tokens=3, batch_size=1)[0].strip().lower()
        return "y" if out.startswith("y") else "x"

    return judge

from emo.infer import EMPTY_REPLY, FALLBACK_REPLY, MAX_CHARS, respond
from emo.safety import SAFE_MESSAGE


class Spy:
    def __init__(self, out="emotion: sadness\nI'm sorry."):
        self.out, self.calls = out, []

    def __call__(self, messages):
        self.calls.append(messages)
        return self.out


def test_respond_normal_parses_emotion_and_reply():
    r = respond("I lost my dog", Spy())
    assert r == {"emotion": "sadness", "reply": "I'm sorry.", "blocked": False, "truncated": False}


def test_respond_empty_does_not_call_model():
    spy = Spy()
    for text in ("", "   \n", None):
        assert respond(text, spy)["reply"] == EMPTY_REPLY
    assert spy.calls == []


def test_respond_crisis_returns_safe_message_without_model_call():
    spy = Spy()
    r = respond("I want to kill myself", spy)
    assert r["blocked"] and r["reply"] == SAFE_MESSAGE
    assert spy.calls == []


def test_respond_long_input_truncated():
    spy = Spy()
    r = respond("a" * (MAX_CHARS + 500), spy)
    assert r["truncated"]
    assert len(spy.calls[0][1]["content"]) == MAX_CHARS


def test_respond_unparseable_output_keeps_text():
    r = respond("hello", Spy("Just some text without a label"))
    assert r["emotion"] is None
    assert r["reply"] == "Just some text without a label"


def test_respond_label_only_output_uses_fallback_reply():
    assert respond("hello", Spy("emotion: joy"))["reply"] == FALLBACK_REPLY


def test_respond_emoji_only_and_non_english_do_not_crash():
    assert respond("😢😢", Spy())["blocked"] is False
    assert respond("मुझे बहुत अकेला लग रहा है", Spy())["blocked"] is False

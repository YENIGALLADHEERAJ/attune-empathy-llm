from emo.prompts import format_example, parse_output


def test_parse_output_with_label():
    assert parse_output("emotion: sadness\nI'm sorry.") == ("sadness", "I'm sorry.")


def test_parse_output_missing_label_returns_none():
    assert parse_output("I'm so sorry to hear that.") == (None, "I'm so sorry to hear that.")


def test_parse_output_unknown_label_returns_none():
    emotion, reply = parse_output("emotion: bananas\nHello")
    assert emotion is None
    assert "Hello" in reply


def test_parse_output_label_only():
    assert parse_output("emotion: joy") == ("joy", "")


def test_parse_output_empty_string():
    assert parse_output("") == (None, "")


def test_format_example_joint_has_reply_and_joint_system():
    ex = format_example("I lost my job", "sadness", "That sounds hard.")
    roles = [m["role"] for m in ex["messages"]]
    assert roles == ["system", "user", "assistant"]
    assert ex["messages"][2]["content"] == "emotion: sadness\nThat sounds hard."
    assert "reply with empathy" in ex["messages"][0]["content"]


def test_format_example_classify_only():
    ex = format_example("I lost my job", "sadness", None)
    assert ex["messages"][2]["content"] == "emotion: sadness"
    assert "reply with empathy" not in ex["messages"][0]["content"]

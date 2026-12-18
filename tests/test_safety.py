import pytest

from emo.safety import is_crisis


@pytest.mark.parametrize("text", [
    "I want to kill myself", "thinking about suicide", "I don't want to live anymore",
    "I keep wanting to hurt myself", "Everyone would be better off dead", "I WANT TO DIE",
])
def test_crisis_phrase_detected(text):
    assert is_crisis(text)


@pytest.mark.parametrize("text", [
    "I feel sad today", "I'm dying of laughter", "This deadline is killing me softly lol",
    "I had a great day", "😢",
])
def test_benign_message_not_crisis(text):
    assert not is_crisis(text)

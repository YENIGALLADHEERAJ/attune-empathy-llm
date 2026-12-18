"""Label sets shared by data building, training and evaluation."""

# GoEmotions: 27 emotions + neutral (order of the dataset's ClassLabel names).
EMOTIONS: list[str] = [
    "admiration", "amusement", "anger", "annoyance", "approval", "caring", "confusion",
    "curiosity", "desire", "disappointment", "disapproval", "disgust", "embarrassment",
    "excitement", "fear", "gratitude", "grief", "joy", "love", "nervousness", "optimism",
    "pride", "realization", "relief", "remorse", "sadness", "surprise", "neutral",
]

# EmpatheticDialogues has 32 emotions; map each to the closest GoEmotions label, or None
# when no label fits (those conversations are skipped for the joint target).
ED_TO_GO: dict[str, str | None] = {
    "surprised": "surprise",
    "excited": "excitement",
    "angry": "anger",
    "proud": "pride",
    "sad": "sadness",
    "annoyed": "annoyance",
    "grateful": "gratitude",
    "lonely": "sadness",
    "afraid": "fear",
    "terrified": "fear",
    "guilty": "remorse",
    "impressed": "admiration",
    "disgusted": "disgust",
    "hopeful": "optimism",
    "confident": None,
    "furious": "anger",
    "anxious": "nervousness",
    "anticipating": None,
    "joyful": "joy",
    "nostalgic": None,
    "disappointed": "disappointment",
    "prepared": None,
    "jealous": None,
    "content": None,
    "devastated": "grief",
    "embarrassed": "embarrassment",
    "caring": "caring",
    "sentimental": None,
    "trusting": None,
    "ashamed": "embarrassment",
    "apprehensive": "nervousness",
    "faithful": None,
}

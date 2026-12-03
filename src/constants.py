"""Shared constants, category metadata, and UI presets."""

LABELS = [
    "toxic",
    "severe_toxic",
    "obscene",
    "threat",
    "insult",
    "identity_hate",
]

CATEGORY_META = {
    "toxic": {
        "title": "Toxic",
        "icon": "☣️",
        "description": (
            "Rude, disrespectful, or unreasonable language likely to push people away."
        ),
    },
    "severe_toxic": {
        "title": "Severe Toxic",
        "icon": "🔥",
        "description": (
            "Extreme hostility, aggressive abuse, or sustained verbal attacks."
        ),
    },
    "obscene": {
        "title": "Obscene",
        "icon": "🤬",
        "description": "Profanity, vulgar expressions, or sexually explicit slurs.",
    },
    "threat": {
        "title": "Threat",
        "icon": "⚠️",
        "description": (
            "Statements expressing intent to harm, intimidate, or inflict violence."
        ),
    },
    "insult": {
        "title": "Insult",
        "icon": "💢",
        "description": (
            "Direct personal attacks, name-calling, or demeaning remarks."
        ),
    },
    "identity_hate": {
        "title": "Identity Hate",
        "icon": "🎯",
        "description": (
            "Attacks or slurs targeting protected groups, race, religion, gender, or orientation."
        ),
    },
}

PRESET_EXAMPLES = {
    "💬 Constructive": (
        "Thank you for taking the time to explain this clearly. "
        "I had not considered that perspective, and your breakdown really helped."
    ),
    "😠 Toxic / Insult": (
        "You are completely clueless and honestly pathetic for posting this nonsense."
    ),
    "⚠️ Threat": (
        "If you keep talking like that I am going to find you and make you regret it."
    ),
    "🚫 Obscene": (
        "Shut the hell up you stupid idiot, nobody wants your garbage opinions here."
    ),
    "🌐 Spam / URL Noise": (
        "Check out http://spam-example.com from 192.168.1.45 — total waste of time, idiot!"
    ),
}

SENSITIVITY_PRESETS = {
    "Strict": 0.30,
    "Balanced": 0.50,
    "Lenient": 0.70,
}

"""Phrases a written issue must not contain."""

from __future__ import annotations

BANNED: tuple[str, ...] = (
    "landscape",
    "game-changer",
    "game changer",
    "revolutioniz",
    "groundbreaking",
    "cutting-edge",
    "underscores",
    "highlights the",
    "it remains to be seen",
    "in the world of",
    "paradigm shift",
    "a testament to",
    "delve",
    "unlock",
    "seamless",
    "robust solution",
    "why it matters",
)


_DASHES = "\u2010\u2011\u2012\u2013\u2014\u2212"


def _fold(text: str) -> str:
    """Lower case, with every kind of hyphen and any run of white space read as one space."""
    for dash in _DASHES:
        text = text.replace(dash, "-")
    return " ".join(text.lower().replace("-", " ").split())


def violations(text: str) -> list[str]:
    """The banned phrases found in `text`, in the order of `BANNED`.

    Case, hyphen style and line breaks inside a phrase do not matter.
    """
    folded = _fold(text)
    return [phrase for phrase in BANNED if _fold(phrase) in folded]

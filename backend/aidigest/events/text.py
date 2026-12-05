"""Small text helpers for comparing titles, summaries and entity names."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Collection
from datetime import UTC, date, datetime

_TOKEN = re.compile(r"[^\W_]{3,}")

_STOP = frozenset(
    """
    the and for are but not you all any can had her was one our out has have
    his how its who did get may she too use been from this that with will
    were what when your they them then than into over also just more some
    such only about after again being does each other their there these
    those which while would could should
    new now says via
    """.split()
)

_TRAILING_NOISE = frozenset({"inc", "corp", "labs", "ai", "team"})


def _fold(s: str) -> str:
    """Lowercase, decompose compatibility forms and strip combining accents."""
    decomposed = unicodedata.normalize("NFKD", s.lower())
    return "".join(c for c in decomposed if not unicodedata.combining(c))


def tokens(s: str) -> frozenset[str]:
    """Lowercased alphanumeric tokens of three or more characters, minus stop words.

    Letters and digits of any script count, and accents are folded away.
    """
    return frozenset(t for t in _TOKEN.findall(_fold(s)) if t not in _STOP)


def norm_entity(s: str) -> str:
    """Lowercase an entity name (any script), strip punctuation and drop a trailing company suffix.

    The suffix is kept when it is all that would remain ("AI" stays "ai").
    """
    words = "".join(c if c.isalnum() else " " for c in _fold(s)).split()
    while len(words) > 1 and words[-1] in _TRAILING_NOISE:
        words.pop()
    return " ".join(words)


def jaccard(a: Collection[str], b: Collection[str]) -> float:
    """Intersection over union of two collections; 0.0 when both are empty."""
    sa, sb = set(a), set(b)
    union = sa | sb
    return len(sa & sb) / len(union) if union else 0.0


def utc_date(moment: datetime) -> date:
    """The UTC calendar date of ``moment``, whatever timezone it carries."""
    return moment.astimezone(UTC).date()


def defuse_tags(text: str, *names: str) -> str:
    """``text`` with any opening or closing tag of ``names`` escaped, so text placed
    inside a prompt block cannot open or close a block."""
    pattern = re.compile(r"<(/?\s*(?:" + "|".join(map(re.escape, names)) + r")\b)", re.IGNORECASE)
    return pattern.sub(r"&lt;\1", text)

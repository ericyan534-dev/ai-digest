"""The personal layer: score events against the reader's interests, then let the model order them.

Each interest is a concrete description embedded on its own. An event scores
by its single best match, so a story squarely inside one narrow interest beats
one that is vaguely near all of them. Mutes keep events out of the personal
order; they never touch the day's top stories, which are chosen elsewhere.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from aidigest.events.candidates import _centre, _cosine
from aidigest.events.models import Event
from aidigest.events.text import jaccard, tokens
from aidigest.llm.base import LLMClient
from aidigest.personalize.profile import load_profile
from aidigest.ranking import tuning
from aidigest.ranking.models import ScoredEvent
from aidigest.ranking.prompts import PERSONAL_RERANK, load_prompt
from aidigest.ranking.replies import event_blocks, generate_reply, json_object, reply_number

logger = logging.getLogger("aidigest.ranking.personal")

STAGE = "personal_rerank"

_DEFAULT_INTERESTS_PATH = Path(__file__).resolve().parents[2] / "interests.yaml"
_PROFILE_MARKER = "{{reader_profile}}"

# No count bounds: the API rejects schemas that carry them.
_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {"order": {"type": "array", "items": {"type": "integer"}}},
    "required": ["order"],
}


class PersonalRerankError(RuntimeError):
    """A personal-rerank reply could not be used."""


@dataclass(frozen=True)
class Interests:
    """The reader's interest descriptions, mutes, and a plain-language profile for prompts."""

    queries: list[str]
    mutes: list[str]
    profile_text: str


@dataclass(frozen=True)
class InterestVectors:
    """Embeddings of the interest descriptions and of the mutes, in the order given."""

    queries: list[list[float]]
    mutes: list[list[float]]


def _strings(value: Any) -> list[str]:
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, list):
        return []
    return [s.strip() for s in value if isinstance(s, str) and s.strip()]


def _profile_text(profile: dict[str, Any]) -> str:
    lines: list[str] = []
    subfields = _strings(profile.get("subfields"))
    if subfields:
        lines.append("Research interests, highest priority first: " + "; ".join(subfields) + ".")
    venues = _strings(profile.get("venues"))
    if venues:
        lines.append("Venues they follow: " + ", ".join(venues) + ".")
    voice = profile.get("voice")
    if isinstance(voice, dict):
        emulate = _strings(voice.get("emulate"))
        if emulate:
            lines.append("Voices they read and trust: " + ", ".join(emulate) + ".")
        tone = _strings(voice.get("tone"))
        if tone:
            lines.append("Writing they want: " + ", ".join(tone) + ".")
    else:
        tone = _strings(voice)
        if tone:
            lines.append("Writing they want: " + ", ".join(tone) + ".")
    return "\n".join(lines)


def load_interests(path: str | None = None, *, profile: dict[str, Any] | None = None) -> Interests:
    """Interest descriptions and mutes from ``interests.yaml``, and the profile as text.

    Mutes come from the interests file, else from the profile. ``profile``
    defaults to ``profile.yaml``.
    """
    interests_path = Path(path) if path else _DEFAULT_INTERESTS_PATH
    if not interests_path.is_file():
        raise FileNotFoundError(f"interests not found: {interests_path}")
    loaded = yaml.safe_load(interests_path.read_text(encoding="utf-8"))
    if not isinstance(loaded, dict) or not isinstance(loaded.get("subfields"), dict):
        raise ValueError(f"interests must map 'subfields' to descriptions: {interests_path}")
    if profile is None:
        profile = load_profile()
    queries: list[str] = []
    for descriptions in loaded["subfields"].values():
        queries.extend(_strings(descriptions))
    mutes = _strings(loaded.get("mutes")) if "mutes" in loaded else _strings(profile.get("mutes"))
    return Interests(
        queries=list(dict.fromkeys(queries)),
        mutes=mutes,
        profile_text=_profile_text(profile),
    )


async def embed_interests(interests: Interests, *, llm: LLMClient) -> InterestVectors:
    """Embed every interest description and every mute in one call.

    The task type is the one event embeddings use (``tuning.EMBED_TASK_TYPE``),
    so cosines against events are comparable.
    """
    texts = interests.queries + interests.mutes
    if not texts:
        return InterestVectors(queries=[], mutes=[])
    vectors = await llm.embed(texts, task_type=tuning.EMBED_TASK_TYPE)
    if len(vectors) != len(texts):
        raise ValueError(f"embedding returned {len(vectors)} vectors for {len(texts)} texts")
    split = len(interests.queries)
    return InterestVectors(queries=vectors[:split], mutes=vectors[split:])


def score(
    event: Event,
    text: str,
    *,
    query_vectors: list[list[float]],
    query_tokens: list[frozenset[str]],
    mean: list[float] | None,
) -> float:
    """How well an event fits the reader's closest interest, in 0..1.

    The higher of the best centred cosine across interests and the best word
    overlap across interests scaled by ``PERSONAL_LEXICAL_WEIGHT``. A missing
    embedding leaves only the word overlap.
    """
    vector = _centre(event.embedding, mean)
    best_cosine = max(
        (c for q in query_vectors if (c := _cosine(vector, _centre(q, mean))) is not None),
        default=0.0,
    )
    words = tokens(f"{event.title} {text}")
    best_overlap = max((jaccard(words, q) for q in query_tokens), default=0.0)
    return max(best_cosine, tuning.PERSONAL_LEXICAL_WEIGHT * best_overlap, 0.0)


def is_muted(
    title: str,
    text: str,
    mutes: list[str],
    *,
    embedding: list[float] | None = None,
    mute_vectors: Sequence[list[float]] = (),
    mean: list[float] | None = None,
) -> bool:
    """Whether an event matches a mute by keyword or by meaning.

    By keyword: a mute phrase appears as whole words in the title or text,
    ignoring case. By meaning: the event's centred embedding has a cosine of at
    least ``MUTE_COSINE`` with a mute's. Without an embedding only keywords count.
    """
    haystack = f"{title}\n{text}".lower()
    for mute in mutes:
        phrase = " ".join(mute.lower().split())
        if phrase and re.search(rf"(?<!\w){re.escape(phrase)}(?!\w)", haystack):
            return True
    vector = _centre(embedding, mean)
    return any(
        (c := _cosine(vector, _centre(m, mean))) is not None and c >= tuning.MUTE_COSINE
        for m in mute_vectors
    )


async def _ask(
    shown: list[str], cards: dict[str, str], *, llm: LLMClient, profile_text: str
) -> list[str]:
    prompt = (
        load_prompt(PERSONAL_RERANK).replace(_PROFILE_MARKER, profile_text.strip())
        + "\n\n"
        + event_blocks(shown, cards)
    )
    text = await generate_reply(llm, prompt, stage=STAGE, schema=_SCHEMA, error=PersonalRerankError)
    order = json_object(text, PersonalRerankError).get("order")
    if not isinstance(order, list):
        raise PersonalRerankError("reply has no 'order' list")
    numbers = [n for raw in order if (n := reply_number(raw, len(shown))) is not None]
    if not numbers:
        raise PersonalRerankError("reply names no shown event")
    return [shown[n - 1] for n in numbers]


async def rerank(
    scored: list[ScoredEvent],
    cards: dict[str, str],
    *,
    llm: LLMClient,
    interests: Interests,
    mute_vectors: Sequence[list[float]],
    mean: list[float] | None,
) -> tuple[list[str], bool]:
    """The reader's personal order of the top events by personal score, and whether it fell back.

    Muted events (by keyword in the title or card, or by meaning) are left out.
    The rest, cut to ``PERSONAL_RERANK_SIZE`` by personal score, are reordered
    by the model reading the profile; events the reply leaves out follow in
    fused order. On an unusable reply the order is the fused order of the same
    events and the second element is True.
    """
    pool = [
        s
        for s in scored
        if not is_muted(
            s.event.title,
            cards.get(s.event.id, ""),
            interests.mutes,
            embedding=s.event.embedding,
            mute_vectors=mute_vectors,
            mean=mean,
        )
    ]
    pool.sort(key=lambda s: (-s.personal, -s.fused, s.event.id))
    pool = pool[: tuning.PERSONAL_RERANK_SIZE]
    if not pool:
        return [], False
    fused_order = [
        s.event.id for s in sorted(pool, key=lambda s: (-s.fused, -s.personal, s.event.id))
    ]
    try:
        chosen = await _ask(
            [s.event.id for s in pool], cards, llm=llm, profile_text=interests.profile_text
        )
    except PersonalRerankError as exc:
        logger.warning("personal_rerank reply unusable, keeping fused order: %s", exc)
        return fused_order, True
    ordered = list(dict.fromkeys(chosen))
    placed = set(ordered)
    return ordered + [eid for eid in fused_order if eid not in placed], False


__all__ = [
    "InterestVectors",
    "Interests",
    "PersonalRerankError",
    "STAGE",
    "embed_interests",
    "is_muted",
    "load_interests",
    "rerank",
    "score",
]

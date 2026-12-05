"""Rank the active events an item might belong to, using four fused signals."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from fractions import Fraction

from aidigest.events import tuning
from aidigest.events.models import Event, ItemFacts
from aidigest.events.text import jaccard, norm_entity, tokens, utc_date
from aidigest.models import Item


@dataclass(frozen=True)
class Signals:
    """How one event scores against one item on each signal."""

    cosine: float | None
    lexical: float
    entities: float
    days_apart: float


@dataclass(frozen=True)
class Candidate:
    """An event, its signals and the fused score used to order candidates."""

    event: Event
    signals: Signals
    fused: float


def corpus_mean(vectors: list[list[float]]) -> list[float] | None:
    """Component-wise mean of the vectors, or None when there are none."""
    if not vectors:
        return None
    n = len(vectors)
    return [sum(column) / n for column in zip(*vectors, strict=True)]


def _centre(vector: list[float] | None, mean: list[float] | None) -> list[float] | None:
    """The vector with the corpus mean removed (unchanged when there is no mean, None when the lengths differ)."""
    if vector is None or mean is None:
        return vector
    if len(vector) != len(mean):
        return None
    return [x - m for x, m in zip(vector, mean, strict=True)]


def _cosine(a: list[float] | None, b: list[float] | None) -> float | None:
    """Cosine of two centred vectors; None when either is missing, zero-length or of another length."""
    if a is None or b is None or len(a) != len(b):
        return None
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(x * x for x in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return None
    return sum(x * y for x, y in zip(a, b, strict=True)) / (norm_a * norm_b)


def centred_cosine(
    a: list[float] | None, b: list[float] | None, mean: list[float] | None
) -> float | None:
    """Cosine of two vectors after removing the corpus mean; None when it cannot be computed."""
    return _cosine(_centre(a, mean), _centre(b, mean))


def _ranks(values: Sequence[float | None], *, descending: bool) -> list[int]:
    """1-based competition ranks; equal values share a rank and None ranks last."""
    counts = Counter(v for v in values if v is not None)
    rank_of: dict[float, int] = {}
    position = 1
    for value in sorted(counts, reverse=descending):
        rank_of[value] = position
        position += counts[value]
    return [position if v is None else rank_of[v] for v in values]


def rank_candidates(
    facts: ItemFacts,
    item: Item,
    events: list[Event],
    event_text: dict[str, str],
    *,
    mean: list[float] | None,
    top_n: int = tuning.CANDIDATE_TOP_N,
) -> list[Candidate]:
    """The ``top_n`` events most likely to be the one this item reports.

    Events more than ``MAX_DAYS_APART`` days from the item are dropped. The rest
    are ranked separately by centred embedding cosine, word overlap, shared
    entities and closeness in time, and the four ranks are fused by summing
    ``1 / (RRF_K + rank)`` in exact arithmetic. Events with equal values on a
    signal share a rank, and an event with no cosine ranks after all others on
    it. Ties go to the higher cosine, then the event id. The embedding used is
    the fact's own; without one the cosine is None.
    """
    item_day = facts.event_date or utc_date(item.published_at)
    item_tokens = tokens(f"{facts.what} {item.title}")
    item_entities = {n for e in facts.entities if (n := norm_entity(e))}
    item_vector = _centre(facts.embedding, mean)

    signals: list[tuple[Event, Signals]] = []
    for event in events:
        event_day = event.event_date or utc_date(event.first_seen_at)
        days_apart = float(abs((item_day - event_day).days))
        if days_apart > tuning.MAX_DAYS_APART:
            continue
        event_tokens = tokens(f"{event.title} {event_text.get(event.id, '')}")
        event_entities = {n for e in event.entities if (n := norm_entity(e))}
        signals.append(
            (
                event,
                Signals(
                    cosine=_cosine(item_vector, _centre(event.embedding, mean)),
                    lexical=jaccard(item_tokens, event_tokens),
                    entities=jaccard(item_entities, event_entities),
                    days_apart=days_apart,
                ),
            )
        )

    columns: list[tuple[Callable[[Signals], float | None], bool]] = [
        (lambda s: s.cosine, True),
        (lambda s: s.lexical, True),
        (lambda s: s.entities, True),
        (lambda s: s.days_apart, False),
    ]
    fused = [Fraction(0)] * len(signals)
    for get, descending in columns:
        ranks = _ranks([get(s) for _, s in signals], descending=descending)
        for i, rank in enumerate(ranks):
            fused[i] += Fraction(1, tuning.RRF_K + rank)

    scored = list(zip(signals, fused, strict=True))
    scored.sort(
        key=lambda x: (
            -x[1],
            -(x[0][1].cosine if x[0][1].cosine is not None else -math.inf),
            x[0][0].id,
        )
    )
    return [Candidate(e, s, float(f)) for (e, s), f in scored[:top_n]]

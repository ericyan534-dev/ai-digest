"""Rank the active events an item might belong to, using four fused signals."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import date
from fractions import Fraction

import numpy as np

from aidigest.events import tuning
from aidigest.events.models import Event, ItemFacts
from aidigest.events.text import entity_key_sets, entity_overlap, jaccard, tokens, utc_date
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


@dataclass
class _Row:
    event: Event
    day: date
    tokens: frozenset[str]
    entities: list[frozenset[str]]
    vector: np.ndarray | None  # centred, unit length


class EventIndex:
    """What ranking needs from each event (day, words, entities, centred unit
    vector), computed once and updated in place, so ranking many items against
    the same events does not recompute it per item."""

    def __init__(
        self, events: list[Event], event_text: dict[str, str], *, mean: list[float] | None
    ) -> None:
        self._mean = mean
        self._centre_by = np.asarray(mean, dtype=float) if mean is not None else None
        self._rows: dict[str, _Row] = {}
        self._matrix: tuple[list[str], np.ndarray] | None = None
        for event in events:
            self.put(event, event_text.get(event.id, ""))

    def put(self, event: Event, text: str) -> None:
        """Add an event, or replace it with its current state."""
        self._rows[event.id] = _Row(
            event=event,
            day=event.event_date or utc_date(event.first_seen_at),
            tokens=tokens(f"{event.title} {text}"),
            entities=entity_key_sets(event.entities),
            vector=self._unit(event.embedding),
        )
        self._matrix = None

    def _unit(self, vector: list[float] | None) -> np.ndarray | None:
        """The centred vector at unit length; None when missing, of another length
        than the mean, or zero."""
        if vector is None:
            return None
        arr = np.asarray(vector, dtype=float)
        if self._centre_by is not None:
            if arr.shape != self._centre_by.shape:
                return None
            arr = arr - self._centre_by
        norm = float(np.sqrt(np.einsum("i,i->", arr, arr)))
        return arr / norm if norm != 0.0 else None

    def _cosines(self, item_vector: np.ndarray | None) -> dict[str, float]:
        """Cosine of the item with every event whose vector has the item's length."""
        if item_vector is None:
            return {}
        dim = item_vector.shape[0]
        if self._matrix is None or self._matrix[1].shape[1:] != (dim,):
            ids: list[str] = []
            vectors: list[np.ndarray] = []
            for event_id, row in self._rows.items():
                if row.vector is not None and row.vector.shape == (dim,):
                    ids.append(event_id)
                    vectors.append(row.vector)
            self._matrix = (ids, np.stack(vectors) if vectors else np.zeros((0, dim)))
        ids, matrix = self._matrix
        values = np.einsum("ij,j->i", matrix, item_vector)
        return dict(zip(ids, (float(v) for v in values), strict=True))

    def rank(
        self,
        facts: ItemFacts,
        item: Item,
        *,
        top_n: int = tuning.CANDIDATE_TOP_N,
        max_days: float | None = tuning.MAX_DAYS_APART,
    ) -> list[Candidate]:
        """See ``rank_candidates``."""
        item_day = facts.event_date or utc_date(item.published_at)
        item_tokens = tokens(f"{facts.what} {item.title}")
        item_entities = entity_key_sets(facts.entities)
        cosines = self._cosines(self._unit(facts.embedding))

        signals: list[tuple[Event, Signals]] = []
        for event_id, row in self._rows.items():
            days_apart = float(abs((item_day - row.day).days))
            if max_days is not None and days_apart > max_days:
                continue
            signals.append(
                (
                    row.event,
                    Signals(
                        cosine=cosines.get(event_id),
                        lexical=jaccard(item_tokens, row.tokens),
                        entities=entity_overlap(item_entities, row.entities),
                        days_apart=days_apart,
                    ),
                )
            )
        return _fuse(signals, top_n)


def rank_candidates(
    facts: ItemFacts,
    item: Item,
    events: list[Event],
    event_text: dict[str, str],
    *,
    mean: list[float] | None,
    top_n: int = tuning.CANDIDATE_TOP_N,
    max_days: float | None = tuning.MAX_DAYS_APART,
) -> list[Candidate]:
    """The ``top_n`` events most likely to be the one this item reports.

    Events more than ``max_days`` days from the item are dropped (none when it is
    None). The rest are ranked separately by centred embedding cosine, word
    overlap, shared entities and closeness in time, and the four ranks are fused
    by summing ``1 / (RRF_K + rank)`` in exact arithmetic. Events with equal values
    on a signal share a rank, and an event with no cosine ranks after all others
    on it. Ties go to the higher cosine, then the event id. The embedding used is
    the fact's own; without one the cosine is None. To rank many items against
    the same events, build an ``EventIndex`` once and call its ``rank``.
    """
    return EventIndex(events, event_text, mean=mean).rank(
        facts, item, top_n=top_n, max_days=max_days
    )


# Two fused scores closer than this in floating point are compared exactly.
_FUSE_MARGIN = 1e-9


def _fuse(signals: list[tuple[Event, Signals]], top_n: int) -> list[Candidate]:
    """The ``top_n`` events by fused rank, the fusion in exact arithmetic.

    Ranks are summed as floats first to find the few events that can reach the top
    ``top_n``; only those are summed exactly and sorted, which gives the same
    result as summing every event exactly.
    """
    columns: list[tuple[Callable[[Signals], float | None], bool]] = [
        (lambda s: s.cosine, True),
        (lambda s: s.lexical, True),
        (lambda s: s.entities, True),
        (lambda s: s.days_apart, False),
    ]
    all_ranks = [
        _ranks([get(s) for _, s in signals], descending=descending)
        for get, descending in columns
    ]
    rough = [sum(1.0 / (tuning.RRF_K + r[i]) for r in all_ranks) for i in range(len(signals))]
    if top_n <= 0 or not signals:
        return []
    cutoff = sorted(rough, reverse=True)[min(top_n, len(rough)) - 1] - _FUSE_MARGIN
    contenders = [i for i, value in enumerate(rough) if value >= cutoff]
    exact = {
        i: sum((Fraction(1, tuning.RRF_K + r[i]) for r in all_ranks), Fraction(0))
        for i in contenders
    }
    def order(i: int) -> tuple[Fraction, float, str]:
        cosine = signals[i][1].cosine
        return (-exact[i], -(cosine if cosine is not None else -math.inf), signals[i][0].id)

    contenders.sort(key=order)
    return [Candidate(signals[i][0], signals[i][1], float(exact[i])) for i in contenders[:top_n]]

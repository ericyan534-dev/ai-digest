"""Rank fusion of the six signals into one score per event."""

from __future__ import annotations

from fractions import Fraction

from aidigest.events.models import Event
from aidigest.ranking import tuning
from aidigest.ranking.models import ScoredEvent, Signals


def _ranks(values: list[float]) -> list[int]:
    """1-based rank of each value, highest first; ties share the better rank."""
    ordered = sorted(values, reverse=True)
    return [ordered.index(v) + 1 for v in values]


def strength(signals: Signals) -> float:
    """The fusion-weighted mean of the six signals, in 0..1, independent of the day's size."""
    weights = tuning.FUSION_WEIGHTS
    return sum(w * getattr(signals, name) for name, w in weights.items()) / sum(weights.values())


def fuse(scored: list[tuple[Event, Signals]]) -> list[ScoredEvent]:
    """Fuse each event's signal ranks into a 0..1 score, best event first.

    Each signal ranks the events; an event's score is the weighted sum of
    ``1 / (K + rank)`` over signals, divided by the score of an event ranked
    first on every signal. Sums are exact fractions, so the same inputs in any
    order give the same scores. Ties break on later ``first_seen_at``, then id.
    Each result also carries its ``strength``.
    """
    if not scored:
        return []
    weights = {name: Fraction(str(w)) for name, w in tuning.FUSION_WEIGHTS.items()}
    best = sum(w / (tuning.FUSION_K + 1) for w in weights.values())
    totals = [Fraction(0)] * len(scored)
    for name, w in weights.items():
        ranks = _ranks([getattr(sig, name) for _, sig in scored])
        for i, rank in enumerate(ranks):
            totals[i] += w / (tuning.FUSION_K + rank)
    out = [
        ScoredEvent(event=event, signals=sig, fused=float(total / best), strength=strength(sig))
        for (event, sig), total in zip(scored, totals, strict=True)
    ]
    out.sort(key=lambda s: s.event.id)
    out.sort(key=lambda s: s.event.first_seen_at, reverse=True)
    out.sort(key=lambda s: s.fused, reverse=True)
    return out

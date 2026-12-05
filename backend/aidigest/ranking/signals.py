"""The six per-event signals. Pure functions; no I/O.

Engagement counts are never compared across sources: an item's engagement is
turned into a percentile within its own source's recent values.
"""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from aidigest.events.models import Event, ItemFacts, Role
from aidigest.ingest.config import source_by_name
from aidigest.models import Item
from aidigest.ranking import tuning
from aidigest.ranking.models import Signals

_ENGAGEMENT_KEYS = ("upvotes", "hf_upvotes", "hf_likes")


@dataclass(frozen=True)
class Member:
    """An item that belongs to an event, with its facts and its role in the event."""

    item: Item
    facts: ItemFacts | None
    role: Role


def configured_authority(source: str) -> float:
    """Authority of a configured source; unknown sources get the default."""
    spec = source_by_name(source)
    return spec.authority if spec is not None else tuning.DEFAULT_AUTHORITY


def configured_aggregator(source: str) -> bool:
    """Whether a configured source is an aggregator; unknown sources are not."""
    spec = source_by_name(source)
    return spec.aggregator if spec is not None else False


def engagement_value(item: Item) -> float | None:
    """The item's main count: upvotes, else hf_upvotes, else hf_likes, else None."""
    return metrics_engagement(item.metrics)


def metrics_engagement(metrics: dict[str, Any]) -> float | None:
    """The main count in a metrics mapping, as ``engagement_value`` reads it."""
    for key in _ENGAGEMENT_KEYS:
        value = metrics.get(key)
        if value is not None:
            return float(value)
    return None


def percentile(value: float, reference: list[float]) -> float:
    """Share of reference values at or below ``value``; 0.5 with fewer than 2 values."""
    if len(reference) < 2:
        return 0.5
    return bisect_right(sorted(reference), value) / len(reference)


def compute(
    event: Event,
    members: list[Member],
    *,
    reference: dict[str, list[float]],
    has_parent: bool,
    authority: Callable[[str], float] = configured_authority,
    aggregator: Callable[[str], bool] = configured_aggregator,
) -> Signals:
    """Score one event on the six signals from its members."""
    breadth_sources = {
        m.item.source for m in members if m.role != "recap" and not aggregator(m.item.source)
    }
    x = sum(authority(s) for s in breadth_sources)
    breadth = x / (x + tuning.BREADTH_HALF)

    attention = 0.0
    for m in members:
        value = engagement_value(m.item)
        if value is not None:
            attention = max(attention, percentile(value, reference.get(m.item.source, [])))

    n_pickup = sum(1 for m in members if aggregator(m.item.source) or m.role == "recap")
    pickup = n_pickup / (n_pickup + 1)

    primary = [authority(m.item.source) for m in members if m.role == "primary"]
    if primary:
        source_authority = max(primary)
    elif members:
        source_authority = tuning.NO_PRIMARY_AUTHORITY_FACTOR * max(
            authority(m.item.source) for m in members
        )
    else:
        source_authority = 0.0

    return Signals(
        breadth=breadth,
        attention=attention,
        pickup=pickup,
        authority=source_authority,
        type_prior=tuning.TYPE_PRIOR.get(event.event_type, tuning.TYPE_PRIOR["other"]),
        novelty=tuning.FOLLOW_UP_NOVELTY if has_parent else 1.0,
    )

"""Models for scored events, the ranked day and its slots."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

from aidigest.events.models import Event

Placement = Literal["lead", "top", "brief", "paper", "pulse", "update"]


class Signals(BaseModel):
    """The six per-event signals, each in 0..1 unless noted."""

    breadth: float
    attention: float
    pickup: float
    authority: float
    type_prior: float
    novelty: float


class Checklist(BaseModel):
    """Yes/no facts about an event used to decide the day's tier."""

    primary_source: bool
    new_capability_or_number: bool
    independent_outlets: int
    affects: str = ""


class ScoredEvent(BaseModel):
    """An event with its signals.

    ``fused`` is its rank-fusion score, which orders the day but depends on how
    many events the day has. ``strength`` is the weighted mean of its signals,
    comparable across days, and judges how strong the day is.
    """

    event: Event
    signals: Signals
    fused: float
    strength: float = 0.0
    checklist: Checklist | None = None
    personal: float = 0.0


class Slot(BaseModel):
    """One event's place in an issue; ``rank`` is 1-based across the whole day."""

    event_id: str
    placement: Placement
    rank: int
    note: str = ""


class RankedDay(BaseModel):
    window_start: datetime
    window_end: datetime
    tier: Literal["breakthrough", "notable", "quiet"]
    slots: list[Slot]
    papers_trend_ids: list[str] = Field(default_factory=list)
    degraded: list[str] = Field(default_factory=list)
    status: dict[str, Any] = Field(default_factory=dict)

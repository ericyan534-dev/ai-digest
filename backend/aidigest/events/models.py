"""Domain models for item facts, events and logged pipeline decisions."""

from __future__ import annotations

from datetime import date, datetime
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, Field

ItemKind = Literal[
    "announcement",
    "report",
    "discussion",
    "opinion",
    "recap",
    "tutorial",
    "paper",
    "release_notes",
    "other",
]
EventType = Literal[
    "model_release",
    "paper",
    "product",
    "funding",
    "policy",
    "incident",
    "evaluation",
    "opinion",
    "other",
]
Topic = Literal[
    "models", "agents_tools", "research", "infrastructure", "business", "policy_safety", "other"
]
Role = Literal["primary", "report", "discussion", "reaction", "recap", "follow_up"]


def new_event_id() -> str:
    """A fresh event id: ``ev_`` and 12 lowercase hex characters."""
    return f"ev_{uuid4().hex[:12]}"


class ItemFacts(BaseModel):
    """What one item says, read once and stored."""

    item_id: str
    relevant: bool
    kind: ItemKind
    event_type: EventType = "other"
    what: str = ""
    entities: list[str] = Field(default_factory=list)
    event_date: date | None = None
    topic: Topic = "other"
    embedding: list[float] | None = None
    method: Literal["llm", "rule", "gave_up"] = "llm"


class Event(BaseModel):
    """One thing that happened, with the items that report or discuss it."""

    id: str
    title: str
    event_type: EventType
    topic: Topic
    entities: list[str]
    event_date: date | None
    first_seen_at: datetime
    last_update_at: datetime
    primary_item_id: str | None
    parent_event_id: str | None = None
    embedding: list[float] | None = None
    n_items: int = 0
    n_sources: int = 0
    status: Literal["open", "merged"] = "open"
    merged_into: str | None = None


class Decision(BaseModel):
    """A pipeline choice recorded for later inspection."""

    stage: str
    subject: str
    verdict: str
    detail: dict[str, Any] = Field(default_factory=dict)
    run_id: str = ""

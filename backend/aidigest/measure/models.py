"""Models for reference newsletter issues and the events extracted from them."""

from __future__ import annotations

from datetime import date, datetime
from typing import Literal

from pydantic import BaseModel, Field

Curator = Literal["ainews", "tldr_ai"]


class ReferenceIssue(BaseModel):
    """One issue of a human-edited newsletter, stored locally as a yardstick."""

    id: str  # "<curator>:YYYY-MM-DD" (UTC date of published_at)
    curator: Curator
    published_at: datetime
    url: str
    title: str
    raw_text: str


class ReferenceEvent(BaseModel):
    """One news event a reference issue covered."""

    id: int | None = None
    issue_id: str
    position: int
    is_lead: bool
    what: str
    who: list[str] = Field(default_factory=list)
    url: str | None = None


class ConsensusEvent(BaseModel):
    """An event covered by several curators on one news date."""

    id: int | None
    news_date: date
    what: str
    curators: list[str]
    n_curators: int
    lead_votes: int
    is_consensus_lead: bool
    first_reference_at: datetime
    member_ids: list[int]
    embedding: list[float] | None = None

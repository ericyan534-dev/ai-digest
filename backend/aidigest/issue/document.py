"""The issue document: the single structure every channel renders from."""

from __future__ import annotations

import json
from datetime import date as date_type
from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

SCHEMA_ID: Literal["aidigest.issue/2"] = "aidigest.issue/2"
ID_PATTERN = r"^(daily-\d{4}-\d{2}-\d{2}|weekly-\d{4}-W\d{2})$"

# Display order of sections: (key, heading).
SECTIONS: tuple[tuple[str, str], ...] = (
    ("top", "Top stories"),
    ("models", "Models"),
    ("agents_tools", "Agents and tools"),
    ("research", "Research"),
    ("infrastructure", "Infrastructure"),
    ("business", "Business"),
    ("policy_safety", "Policy and safety"),
    ("other", "Also"),
    ("papers", "Papers for you"),
    ("community", "Community"),
    ("updates", "Updates"),
)


class SourceRef(BaseModel):
    url: str
    domain: str
    role: str
    title: str = ""


class Point(BaseModel):
    label: str
    text: str
    cites: list[str] = Field(default_factory=list)


class IssueItem(BaseModel):
    rank: int
    event_id: str
    kind: Literal["lead", "top", "brief", "paper", "pulse", "update"]
    title: str
    topic: str = "other"
    paragraphs: list[str] = Field(default_factory=list)
    points: list[Point] = Field(default_factory=list)
    caveat: str = ""
    reason: str = ""
    meta: str = ""
    sources: list[SourceRef] = Field(default_factory=list)
    cites: list[str] = Field(default_factory=list)


class IssueSection(BaseModel):
    key: str
    heading: str
    intro: str = ""
    items: list[IssueItem] = Field(default_factory=list)


class IssueStatus(BaseModel):
    events_considered: int = 0
    sources_used: int = 0
    sources_failed: list[str] = Field(default_factory=list)
    degraded: list[str] = Field(default_factory=list)


class IssueDocument(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    schema_: Literal["aidigest.issue/2"] = Field(alias="schema")
    id: str = Field(pattern=ID_PATTERN)
    kind: Literal["daily", "weekly"]
    date: date_type
    timezone: str
    published_at: datetime | None
    headline: str
    preheader: str = ""
    tier: Literal["breakthrough", "notable", "quiet"]
    quiet: bool
    number: int
    lead: IssueItem | None
    sections: list[IssueSection]
    status: IssueStatus
    model: str = ""
    cost_usd: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        """The document as JSON-compatible data, always under the published field names."""
        return self.model_dump(mode="json", by_alias=True)

    def to_json(self) -> str:
        """The document as JSON: published field names, sorted keys, two-space indent, UTF-8 text."""
        return json.dumps(self.to_dict(), indent=2, sort_keys=True, ensure_ascii=False) + "\n"


def all_items(doc: IssueDocument) -> list[IssueItem]:
    """The lead first, then every section item, in rank order."""
    items = [item for section in doc.sections for item in section.items]
    if doc.lead is not None:
        items.append(doc.lead)
    return sorted(items, key=lambda item: item.rank)


def validate_ranks(doc: IssueDocument) -> None:
    """Raise ValueError unless item ranks are exactly 1..n and a lead, when present, is rank 1."""
    if doc.lead is not None and doc.lead.rank != 1:
        raise ValueError(f"the lead must have rank 1, got {doc.lead.rank}")
    ranks = sorted(item.rank for item in all_items(doc))
    expected = list(range(1, len(ranks) + 1))
    if ranks != expected:
        raise ValueError(f"item ranks must be exactly 1..{len(ranks)}, got {ranks}")


def json_schema() -> dict[str, Any]:
    """The published JSON schema, using the serialised field names."""
    return IssueDocument.model_json_schema(by_alias=True)

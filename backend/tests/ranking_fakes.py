"""Scripted model client and small builders for the ranking tests."""

from __future__ import annotations

import re
from datetime import UTC, date, datetime

from aidigest.db.repo import Repo
from aidigest.events.models import Event, EventType, ItemFacts, Role
from aidigest.models import Family, Item
from aidigest.ranking.models import Checklist, RankedDay, ScoredEvent, Signals
from aidigest.ranking.signals import Member
from tests.events_fakes import FakeLLM

NOW = datetime(2026, 12, 1, 9, 0, tzinfo=UTC)


def shown(prompt: str, *, tag: str = "event", heading: str = "# Events") -> list[str]:
    """Titles of the cards in a prompt (after its last ``heading``), in the order shown."""
    pattern = re.compile(rf'<{tag} n="(\d+)">\s*title: ([^\n]*)')
    return [title for _, title in pattern.findall(prompt.rsplit(heading, 1)[-1])]


def event(
    event_id: str,
    *,
    event_type: EventType = "product",
    title: str | None = None,
    primary_item_id: str | None = None,
    parent_event_id: str | None = None,
    embedding: list[float] | None = None,
) -> Event:
    return Event(
        id=event_id,
        title=title or event_id,
        event_type=event_type,
        topic="other",
        entities=[],
        event_date=date(2026, 12, 1),
        first_seen_at=NOW,
        last_update_at=NOW,
        primary_item_id=primary_item_id,
        parent_event_id=parent_event_id,
        embedding=embedding,
    )


def signals(v: float = 0.5, **over: float) -> Signals:
    base = {k: v for k in ("breadth", "attention", "pickup", "authority", "type_prior", "novelty")}
    base.update(over)
    return Signals(**base)


def scored(
    event_id: str,
    fused: float,
    *,
    checklist: Checklist | None = None,
    sig: Signals | None = None,
    strength: float | None = None,
    **event_kw: object,
) -> ScoredEvent:
    """A scored event; its strength is ``fused`` unless given."""
    return ScoredEvent(
        event=event(event_id, **event_kw),  # type: ignore[arg-type]
        signals=sig or signals(),
        fused=fused,
        strength=fused if strength is None else strength,
        checklist=checklist,
    )


def member(
    source: str,
    role: Role = "report",
    *,
    item_id: str | None = None,
    what: str = "",
    title: str = "t",
    identity_keys: list[str] | None = None,
    **metrics: float,
) -> Member:
    item = Item(
        id=item_id or f"{source}-{role}",
        source=source,
        family=Family.INDUSTRY,
        url=f"https://example.com/{source}",
        title=title,
        published_at=NOW,
        metrics=dict(metrics),
        identity_keys=identity_keys or [],
    )
    facts = (
        ItemFacts(item_id=item.id, relevant=True, kind="announcement", what=what) if what else None
    )
    return Member(item=item, facts=facts, role=role)


__all__ = ["NOW", "FakeLLM", "event", "member", "scored", "shown", "signals"]


async def save_written(repo: Repo, issue_id: str, kind: str, day: RankedDay) -> None:
    """Save a ranked day and mark its issue as written, as an earlier issue that was published."""
    from aidigest.ranking import memory

    await memory.save_ranked_day(repo, issue_id, kind, day)
    async with repo.connection() as conn:
        await conn.execute("UPDATE issues SET document = '{}'::jsonb WHERE id = %s", (issue_id,))

"""Persistence for reference issues, their extracted events, and consensus events."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta
from typing import Any

from pgvector import Vector
from psycopg import AsyncConnection
from psycopg.rows import dict_row

from aidigest.db.repo import Repo
from aidigest.measure.models import ConsensusEvent, ReferenceEvent, ReferenceIssue

_ISSUE_COLS = "id, curator, published_at, url, title, raw_text"


def _day_start(d: date) -> datetime:
    return datetime.combine(d, time.min, tzinfo=UTC)


def _window(since: date, until: date) -> tuple[datetime, datetime]:
    """Half-open UTC range covering ``since`` through ``until`` inclusive."""
    return _day_start(since), _day_start(until + timedelta(days=1))


async def save_issue(repo: Repo, issue: ReferenceIssue) -> None:
    """Store an issue. An already-stored id is left untouched."""
    async with repo.connection() as conn:
        await conn.execute(
            "INSERT INTO reference_issues (id, curator, published_at, url, title, raw_text) "
            "VALUES (%s, %s, %s, %s, %s, %s) ON CONFLICT (id) DO NOTHING",
            (issue.id, issue.curator, issue.published_at, issue.url, issue.title, issue.raw_text),
        )


async def get_issue(repo: Repo, issue_id: str) -> ReferenceIssue | None:
    async with repo.connection() as conn, conn.cursor(row_factory=dict_row) as cur:
        await cur.execute(
            f"SELECT {_ISSUE_COLS} FROM reference_issues WHERE id = %s", (issue_id,)
        )
        row = await cur.fetchone()
    return ReferenceIssue(**row) if row else None


async def list_issues(repo: Repo, *, since: date, until: date) -> list[ReferenceIssue]:
    start, end = _window(since, until)
    async with repo.connection() as conn, conn.cursor(row_factory=dict_row) as cur:
        await cur.execute(
            f"SELECT {_ISSUE_COLS} FROM reference_issues "
            "WHERE published_at >= %s AND published_at < %s ORDER BY published_at, id",
            (start, end),
        )
        return [ReferenceIssue(**r) for r in await cur.fetchall()]


async def issues_needing_extraction(repo: Repo) -> list[ReferenceIssue]:
    """Issues never extracted and not marked failed, oldest first."""
    async with repo.connection() as conn, conn.cursor(row_factory=dict_row) as cur:
        await cur.execute(
            f"SELECT {_ISSUE_COLS} FROM reference_issues "
            "WHERE extracted_at IS NULL AND NOT extract_failed ORDER BY published_at, id"
        )
        return [ReferenceIssue(**r) for r in await cur.fetchall()]


async def save_events(
    repo: Repo, issue_id: str, events: list[ReferenceEvent]
) -> list[ReferenceEvent]:
    """Replace the issue's events and stamp it extracted. Returns events with ids."""
    saved: list[ReferenceEvent] = []
    async with repo.connection() as conn:
        await conn.execute("DELETE FROM reference_events WHERE issue_id = %s", (issue_id,))
        for ev in events:
            cur = await conn.execute(
                "INSERT INTO reference_events (issue_id, position, is_lead, what, who, url) "
                "VALUES (%s, %s, %s, %s, %s, %s) RETURNING id",
                (issue_id, ev.position, ev.is_lead, ev.what, ev.who, ev.url),
            )
            row = await cur.fetchone()
            assert row is not None
            saved.append(ev.model_copy(update={"id": row[0], "issue_id": issue_id}))
        await conn.execute(
            "UPDATE reference_issues SET extracted_at = now(), extract_failed = FALSE "
            "WHERE id = %s",
            (issue_id,),
        )
    return saved


async def mark_extract_failed(repo: Repo, issue_id: str) -> None:
    async with repo.connection() as conn:
        await conn.execute(
            "UPDATE reference_issues SET extract_failed = TRUE WHERE id = %s", (issue_id,)
        )


async def list_events(repo: Repo, *, since: date, until: date) -> list[ReferenceEvent]:
    """Events of issues published in the range, ordered by issue then position."""
    start, end = _window(since, until)
    async with repo.connection() as conn, conn.cursor(row_factory=dict_row) as cur:
        await cur.execute(
            "SELECT e.id, e.issue_id, e.position, e.is_lead, e.what, e.who, e.url "
            "FROM reference_events e JOIN reference_issues i ON i.id = e.issue_id "
            "WHERE i.published_at >= %s AND i.published_at < %s "
            "ORDER BY i.published_at, e.issue_id, e.position",
            (start, end),
        )
        return [ReferenceEvent(**r) for r in await cur.fetchall()]


# --------------------------------------------------------------------------- #
# Consensus events
# --------------------------------------------------------------------------- #

_EVENT_COLS = "e.id, e.issue_id, e.position, e.is_lead, e.what, e.who, e.url"


@dataclass(frozen=True)
class SourcedEvent:
    """A reference event with the curator and publication time of its issue."""

    event: ReferenceEvent
    curator: str
    published_at: datetime


def _sourced(row: dict[str, Any]) -> SourcedEvent:
    curator = row.pop("curator")
    published_at = row.pop("published_at")
    return SourcedEvent(ReferenceEvent(**row), curator, published_at)


async def unassigned_events(repo: Repo, *, since: date, until: date) -> list[ReferenceEvent]:
    """Events of issues published in the range that belong to no consensus event."""
    return [s.event for s in await unassigned_sourced_events(repo, since=since, until=until)]


async def unassigned_sourced_events(
    repo: Repo, *, since: date, until: date
) -> list[SourcedEvent]:
    """``unassigned_events`` with curator and publication time, in reading order."""
    start, end = _window(since, until)
    async with repo.connection() as conn, conn.cursor(row_factory=dict_row) as cur:
        await cur.execute(
            f"SELECT {_EVENT_COLS}, i.curator, i.published_at "
            "FROM reference_events e JOIN reference_issues i ON i.id = e.issue_id "
            "WHERE i.published_at >= %s AND i.published_at < %s "
            "AND NOT EXISTS (SELECT 1 FROM consensus_members m "
            "                WHERE m.reference_event_id = e.id) "
            "ORDER BY i.published_at, e.issue_id, e.position",
            (start, end),
        )
        return [_sourced(r) for r in await cur.fetchall()]


async def sourced_events(repo: Repo, event_ids: list[int]) -> list[SourcedEvent]:
    """The given events with curator and publication time, in reading order."""
    if not event_ids:
        return []
    async with repo.connection() as conn, conn.cursor(row_factory=dict_row) as cur:
        await cur.execute(
            f"SELECT {_EVENT_COLS}, i.curator, i.published_at "
            "FROM reference_events e JOIN reference_issues i ON i.id = e.issue_id "
            "WHERE e.id = ANY(%s) ORDER BY i.published_at, e.issue_id, e.position",
            (event_ids,),
        )
        return [_sourced(r) for r in await cur.fetchall()]


async def _save_consensus(conn: AsyncConnection, event: ConsensusEvent) -> ConsensusEvent:
    params = (
        event.news_date,
        event.what,
        event.curators,
        event.n_curators,
        event.lead_votes,
        event.is_consensus_lead,
        event.first_reference_at,
        Vector(event.embedding) if event.embedding is not None else None,
    )
    if event.id is None:
        cur = await conn.execute(
            "INSERT INTO consensus_events (news_date, what, curators, n_curators, "
            "lead_votes, is_consensus_lead, first_reference_at, embedding) "
            "VALUES (%s, %s, %s, %s, %s, %s, %s, %s) RETURNING id",
            params,
        )
        row = await cur.fetchone()
        assert row is not None
        return event.model_copy(update={"id": row[0]})
    # Match decisions were made against the old text; drop them if it changes.
    await conn.execute(
        "DELETE FROM match_cache WHERE consensus_id = %s AND EXISTS ("
        "SELECT 1 FROM consensus_events WHERE id = %s AND what <> %s)",
        (event.id, event.id, event.what),
    )
    await conn.execute(
        "UPDATE consensus_events SET news_date = %s, what = %s, curators = %s, "
        "n_curators = %s, lead_votes = %s, is_consensus_lead = %s, "
        "first_reference_at = %s, embedding = %s WHERE id = %s",
        (*params, event.id),
    )
    return event


async def save_consensus(repo: Repo, event: ConsensusEvent) -> ConsensusEvent:
    """Insert ``event`` (no id) or update the stored row (with id). Members are
    stored separately by ``add_members``."""
    async with repo.connection() as conn:
        return await _save_consensus(conn, event)


async def _add_members(conn: AsyncConnection, consensus_id: int, member_ids: list[int]) -> None:
    for member_id in member_ids:
        await conn.execute(
            "INSERT INTO consensus_members (consensus_id, reference_event_id) "
            "VALUES (%s, %s) ON CONFLICT (consensus_id, reference_event_id) DO NOTHING",
            (consensus_id, member_id),
        )


async def add_members(repo: Repo, consensus_id: int, member_ids: list[int]) -> None:
    """Attach reference events to a consensus event. Re-adding is a no-op; an event
    already in another consensus event violates the unique constraint."""
    async with repo.connection() as conn:
        await _add_members(conn, consensus_id, member_ids)


async def save_window(
    repo: Repo,
    *,
    news_date: date,
    planned: list[tuple[ConsensusEvent, list[int]]],
    lead_dates: set[date],
) -> list[int]:
    """Store one window's result in a single transaction.

    Saves each planned consensus event and its new members, recomputes the leads
    of ``lead_dates`` plus every saved event's date, and marks ``news_date``
    built. Any failure rolls all of it back. Returns the saved ids in order.
    """
    ids: list[int] = []
    dates = set(lead_dates)
    async with repo.connection() as conn:
        for event, member_ids in planned:
            saved = await _save_consensus(conn, event)
            assert saved.id is not None
            await _add_members(conn, saved.id, member_ids)
            ids.append(saved.id)
            dates.add(saved.news_date)
        for d in sorted(dates):
            await _set_consensus_leads(conn, d)
        await _mark_window_built(conn, news_date)
    return ids


def _embedding(value: Any) -> list[float] | None:
    return None if value is None else [float(x) for x in value]


async def list_consensus(
    repo: Repo, *, since: date, until: date, min_curators: int = 1
) -> list[ConsensusEvent]:
    """Consensus events with ``news_date`` in the range, by date then id."""
    async with repo.connection() as conn, conn.cursor(row_factory=dict_row) as cur:
        await cur.execute(
            "SELECT c.id, c.news_date, c.what, c.curators, c.n_curators, c.lead_votes, "
            "c.is_consensus_lead, c.first_reference_at, c.embedding, "
            "COALESCE(array_agg(m.reference_event_id ORDER BY m.reference_event_id) "
            "         FILTER (WHERE m.reference_event_id IS NOT NULL), '{}') AS member_ids "
            "FROM consensus_events c "
            "LEFT JOIN consensus_members m ON m.consensus_id = c.id "
            "WHERE c.news_date >= %s AND c.news_date <= %s AND c.n_curators >= %s "
            "GROUP BY c.id ORDER BY c.news_date, c.id",
            (since, until, min_curators),
        )
        rows = await cur.fetchall()
    return [
        ConsensusEvent(**{**r, "embedding": _embedding(r["embedding"])}) for r in rows
    ]


async def built_windows(repo: Repo, *, since: date, until: date) -> set[date]:
    async with repo.connection() as conn:
        cur = await conn.execute(
            "SELECT news_date FROM consensus_windows WHERE news_date >= %s AND news_date <= %s",
            (since, until),
        )
        return {r[0] for r in await cur.fetchall()}


async def _mark_window_built(conn: AsyncConnection, news_date: date) -> None:
    await conn.execute(
        "INSERT INTO consensus_windows (news_date) VALUES (%s) "
        "ON CONFLICT (news_date) DO UPDATE SET built_at = now()",
        (news_date,),
    )


async def mark_window_built(repo: Repo, news_date: date) -> None:
    async with repo.connection() as conn:
        await _mark_window_built(conn, news_date)


async def _set_consensus_leads(conn: AsyncConnection, news_date: date) -> None:
    """Mark exactly one consensus event of ``news_date`` as the day's lead.

    Order: most lead votes, then most curators, then the one holding the AINews
    lead, then the oldest row.
    """
    await conn.execute(
        "UPDATE consensus_events SET is_consensus_lead = (id = ("
        "  SELECT c.id FROM consensus_events c WHERE c.news_date = %(d)s "
        "  ORDER BY c.lead_votes DESC, c.n_curators DESC, "
        "  EXISTS (SELECT 1 FROM consensus_members m "
        "          JOIN reference_events e ON e.id = m.reference_event_id "
        "          JOIN reference_issues i ON i.id = e.issue_id "
        "          WHERE m.consensus_id = c.id AND e.is_lead AND i.curator = 'ainews') DESC, "
        "  c.id LIMIT 1)) "
        "WHERE news_date = %(d)s",
        {"d": news_date},
    )


async def set_consensus_leads(repo: Repo, news_date: date) -> None:
    """Mark exactly one consensus event of ``news_date`` as the day's lead (see
    ``_set_consensus_leads`` for the order)."""
    async with repo.connection() as conn:
        await _set_consensus_leads(conn, news_date)


# --------------------------------------------------------------------------- #
# Match cache
# --------------------------------------------------------------------------- #


async def cached_matches(
    repo: Repo, consensus_ids: list[int], candidate_keys: list[str]
) -> dict[tuple[int, str], bool]:
    """Stored decisions for any of the given consensus events and candidate keys."""
    if not consensus_ids or not candidate_keys:
        return {}
    async with repo.connection() as conn:
        cur = await conn.execute(
            "SELECT consensus_id, candidate_key, is_match FROM match_cache "
            "WHERE consensus_id = ANY(%s) AND candidate_key = ANY(%s)",
            (consensus_ids, candidate_keys),
        )
        return {(r[0], r[1]): r[2] for r in await cur.fetchall()}


async def save_matches(repo: Repo, decisions: dict[tuple[int, str], bool]) -> None:
    """Record match decisions, replacing earlier ones for the same pairs."""
    if not decisions:
        return
    async with repo.connection() as conn, conn.cursor() as cur:
        await cur.executemany(
            "INSERT INTO match_cache (consensus_id, candidate_key, is_match) "
            "VALUES (%s, %s, %s) ON CONFLICT (consensus_id, candidate_key) "
            "DO UPDATE SET is_match = EXCLUDED.is_match, decided_at = now()",
            # sorted, so concurrent writers take row locks in the same order
            [(cid, key, decisions[(cid, key)]) for cid, key in sorted(decisions)],
        )

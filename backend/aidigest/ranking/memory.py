"""What each issue carried, remembered so later issues can build on it.

Every function takes the ``Repo`` first. ``save_ranked_day`` runs in a single
transaction, so a failure part-way leaves the previous version of the issue.
"""

from __future__ import annotations

from datetime import date, datetime
from typing import cast

from psycopg.types.json import Jsonb
from pydantic import BaseModel

from aidigest.db.repo import Repo
from aidigest.ranking.models import Placement, RankedDay


class CarriedInfo(BaseModel):
    """The most recent issue that carried an event."""

    issue_id: str
    placement: Placement
    at: datetime


async def last_cutoff(
    repo: Repo, kind: str = "daily", *, before: datetime | None = None
) -> datetime | None:
    """The latest ``window_end`` among issues of ``kind`` (ending before ``before``), or None."""
    async with repo.connection() as conn:
        cur = await conn.execute(
            "SELECT max(window_end) FROM issues WHERE kind = %s "
            "AND (%s::timestamptz IS NULL OR window_end < %s)",
            (kind, before, before),
        )
        row = await cur.fetchone()
    return cast("datetime | None", row[0]) if row else None


async def save_ranked_day(repo: Repo, issue_id: str, kind: str, day: RankedDay) -> None:
    """Write the issue row and one ``issue_events`` row per slot, replacing any earlier save.

    A day ranked again loses its written document, so a ranking and its document cannot disagree.
    """
    async with repo.connection() as conn:
        await conn.execute(
            """
            INSERT INTO issues (id, kind, window_start, window_end, tier, ranked)
            VALUES (%s, %s, %s, %s, %s, %s)
            ON CONFLICT (id) DO UPDATE SET
                kind=EXCLUDED.kind, window_start=EXCLUDED.window_start,
                window_end=EXCLUDED.window_end, tier=EXCLUDED.tier, ranked=EXCLUDED.ranked,
                document=NULL
            """,
            (
                issue_id,
                kind,
                day.window_start,
                day.window_end,
                day.tier,
                Jsonb(day.model_dump(mode="json")),
            ),
        )
        await conn.execute("DELETE FROM issue_events WHERE issue_id = %s", (issue_id,))
        async with conn.cursor() as cur:
            # An event can hold two slots (a paper among the top stories and in the
            # papers section); the row kept is its first, best-ranked placement.
            for slot in sorted(day.slots, key=lambda s: s.rank):
                await cur.execute(
                    "INSERT INTO issue_events (issue_id, event_id, placement, rank) "
                    "VALUES (%s, %s, %s, %s) ON CONFLICT (issue_id, event_id) DO NOTHING",
                    (issue_id, slot.event_id, slot.placement, slot.rank),
                )


async def carried(
    repo: Repo,
    event_ids: list[str],
    *,
    before: datetime | None = None,
    written_only: bool = True,
) -> dict[str, CarriedInfo]:
    """For each event an issue carried, the most recent carry.

    With ``before``, only issues whose window ended at or before it count, so a
    day being ranked again does not see its own earlier save. With ``written_only``
    (the default) only issues whose document was written count: a ranking nobody read
    is not earlier coverage.
    """
    if not event_ids:
        return {}
    async with repo.connection() as conn:
        cur = await conn.execute(
            """
            SELECT DISTINCT ON (ie.event_id) ie.event_id, ie.issue_id, ie.placement, i.window_end
            FROM issue_events ie JOIN issues i ON i.id = ie.issue_id
            WHERE ie.event_id = ANY(%s)
              AND (%s::timestamptz IS NULL OR i.window_end <= %s)
              AND (NOT %s OR i.document IS NOT NULL)
            ORDER BY ie.event_id, i.window_end DESC, i.id DESC
            """,
            (event_ids, before, before, written_only),
        )
        rows = await cur.fetchall()
    return {
        r[0]: CarriedInfo(issue_id=r[1], placement=r[2], at=r[3])  # type: ignore[arg-type]
        for r in rows
    }


async def placements(
    repo: Repo,
    event_ids: list[str],
    *,
    before: datetime | None = None,
    written_only: bool = True,
) -> dict[str, set[str]]:
    """Every placement any issue gave each event (ending at or before ``before``).

    With ``written_only`` (the default) only issues whose document was written count.
    """
    if not event_ids:
        return {}
    async with repo.connection() as conn:
        cur = await conn.execute(
            """
            SELECT DISTINCT ie.event_id, ie.placement
            FROM issue_events ie JOIN issues i ON i.id = ie.issue_id
            WHERE ie.event_id = ANY(%s) AND (%s::timestamptz IS NULL OR i.window_end <= %s)
              AND (NOT %s OR i.document IS NOT NULL)
            """,
            (event_ids, before, before, written_only),
        )
        rows = await cur.fetchall()
    out: dict[str, set[str]] = {}
    for event_id, placement in rows:
        out.setdefault(str(event_id), set()).add(str(placement))
    return out


async def is_written(repo: Repo, issue_id: str) -> bool:
    """Whether the issue has a stored document."""
    async with repo.connection() as conn:
        cur = await conn.execute(
            "SELECT document IS NOT NULL FROM issues WHERE id = %s", (issue_id,)
        )
        row = await cur.fetchone()
    return bool(row and row[0])


async def get_ranked_day(repo: Repo, issue_id: str) -> RankedDay | None:
    """The stored ranked day for an issue, or None."""
    async with repo.connection() as conn:
        cur = await conn.execute("SELECT ranked FROM issues WHERE id = %s", (issue_id,))
        row = await cur.fetchone()
    if row is None or not row[0]:
        return None
    return RankedDay.model_validate(row[0])


async def daily_lead_strengths(
    repo: Repo, *, since: date, before: date | None = None
) -> list[float]:
    """Lead strengths recorded on or after ``since`` (and before ``before``), in date order."""
    async with repo.connection() as conn:
        cur = await conn.execute(
            "SELECT lead_strength FROM day_scores WHERE day >= %s "
            "AND (%s::date IS NULL OR day < %s) ORDER BY day",
            (since, before, before),
        )
        rows = await cur.fetchall()
    return [float(r[0]) for r in rows]


async def record_lead_strength(repo: Repo, day: date, strength: float, tier: str) -> None:
    """Record (or replace) the day's lead strength and tier."""
    async with repo.connection() as conn:
        await conn.execute(
            """
            INSERT INTO day_scores (day, lead_strength, tier) VALUES (%s, %s, %s)
            ON CONFLICT (day) DO UPDATE SET lead_strength=EXCLUDED.lead_strength,
                tier=EXCLUDED.tier
            """,
            (day, strength, tier),
        )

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


async def last_cutoff(repo: Repo, kind: str = "daily") -> datetime | None:
    """The latest ``window_end`` among issues of ``kind``, or None."""
    async with repo.connection() as conn:
        cur = await conn.execute("SELECT max(window_end) FROM issues WHERE kind = %s", (kind,))
        row = await cur.fetchone()
    return cast("datetime | None", row[0]) if row else None


async def save_ranked_day(repo: Repo, issue_id: str, kind: str, day: RankedDay) -> None:
    """Write the issue row and one ``issue_events`` row per slot, replacing any earlier save."""
    async with repo.connection() as conn:
        await conn.execute(
            """
            INSERT INTO issues (id, kind, window_start, window_end, tier, ranked)
            VALUES (%s, %s, %s, %s, %s, %s)
            ON CONFLICT (id) DO UPDATE SET
                kind=EXCLUDED.kind, window_start=EXCLUDED.window_start,
                window_end=EXCLUDED.window_end, tier=EXCLUDED.tier, ranked=EXCLUDED.ranked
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
            for slot in day.slots:
                await cur.execute(
                    "INSERT INTO issue_events (issue_id, event_id, placement, rank) "
                    "VALUES (%s, %s, %s, %s)",
                    (issue_id, slot.event_id, slot.placement, slot.rank),
                )


async def carried(repo: Repo, event_ids: list[str]) -> dict[str, CarriedInfo]:
    """For each event an earlier issue carried, the most recent carry."""
    if not event_ids:
        return {}
    async with repo.connection() as conn:
        cur = await conn.execute(
            """
            SELECT DISTINCT ON (ie.event_id) ie.event_id, ie.issue_id, ie.placement, i.window_end
            FROM issue_events ie JOIN issues i ON i.id = ie.issue_id
            WHERE ie.event_id = ANY(%s)
            ORDER BY ie.event_id, i.window_end DESC, i.id DESC
            """,
            (event_ids,),
        )
        rows = await cur.fetchall()
    return {
        r[0]: CarriedInfo(issue_id=r[1], placement=r[2], at=r[3])  # type: ignore[arg-type]
        for r in rows
    }


async def get_ranked_day(repo: Repo, issue_id: str) -> RankedDay | None:
    """The stored ranked day for an issue, or None."""
    async with repo.connection() as conn:
        cur = await conn.execute("SELECT ranked FROM issues WHERE id = %s", (issue_id,))
        row = await cur.fetchone()
    if row is None or not row[0]:
        return None
    return RankedDay.model_validate(row[0])


async def daily_top_scores(repo: Repo, *, since: date) -> list[float]:
    """Top scores recorded on or after ``since``, in date order."""
    async with repo.connection() as conn:
        cur = await conn.execute(
            "SELECT top_score FROM day_scores WHERE day >= %s ORDER BY day", (since,)
        )
        rows = await cur.fetchall()
    return [float(r[0]) for r in rows]


async def record_top_score(repo: Repo, day: date, score: float, tier: str) -> None:
    """Record (or replace) the day's top score and tier."""
    async with repo.connection() as conn:
        await conn.execute(
            """
            INSERT INTO day_scores (day, top_score, tier) VALUES (%s, %s, %s)
            ON CONFLICT (day) DO UPDATE SET top_score=EXCLUDED.top_score, tier=EXCLUDED.tier
            """,
            (day, score, tier),
        )

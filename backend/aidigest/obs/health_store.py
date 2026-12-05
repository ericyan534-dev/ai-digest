"""Persistence for per-source run records (table ``source_runs``)."""

from __future__ import annotations

from datetime import datetime
from typing import TYPE_CHECKING

from psycopg.types.json import Jsonb

from aidigest.ingest._health import SourceRun

if TYPE_CHECKING:
    from aidigest.db.repo import Repo


async def record_source_runs(repo: Repo, run_id: str, runs: list[SourceRun]) -> None:
    """Insert one ``source_runs`` row per run, all tagged with ``run_id``."""
    if not runs:
        return
    rows = [
        (
            run_id,
            r.source,
            r.started_at,
            r.duration_ms,
            r.status,
            r.http_status,
            r.error,
            r.items_fetched,
            r.items_new,
            Jsonb(r.detail),
        )
        for r in runs
    ]
    async with repo.connection() as conn:
        async with conn.cursor() as cur:
            await cur.executemany(
                """
                INSERT INTO source_runs (run_id, source, started_at, duration_ms, status,
                                         http_status, error, items_fetched, items_new, detail)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                """,
                rows,
            )


async def recent_source_runs(repo: Repo, *, since: datetime) -> list[SourceRun]:
    """Runs started at or after ``since``, oldest first."""
    async with repo.connection() as conn:
        cur = await conn.execute(
            """
            SELECT source, started_at, duration_ms, status, http_status, error,
                   items_fetched, items_new, detail
            FROM source_runs WHERE started_at >= %s ORDER BY started_at, id
            """,
            (since,),
        )
        rows = await cur.fetchall()
    return [
        SourceRun(
            source=r[0],
            started_at=r[1],
            duration_ms=r[2],
            status=r[3],
            http_status=r[4],
            error=r[5],
            items_fetched=r[6],
            items_new=r[7],
            detail=r[8] or {},
        )
        for r in rows
    ]


async def existing_item_ids(repo: Repo, ids: list[str]) -> set[str]:
    """Which of ``ids`` are already stored in ``items``."""
    if not ids:
        return set()
    async with repo.connection() as conn:
        cur = await conn.execute("SELECT id FROM items WHERE id = ANY(%s)", (ids,))
        return {r[0] for r in await cur.fetchall()}


__all__ = ["existing_item_ids", "recent_source_runs", "record_source_runs"]

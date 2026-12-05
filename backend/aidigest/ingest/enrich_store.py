"""Storage for what enrichment learns about stored items: full text, discussion, metrics."""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import TYPE_CHECKING, Any

from psycopg.types.json import Jsonb

from aidigest.ingest.fulltext import FullText
from aidigest.ingest.identity import with_identity
from aidigest.models import Item

if TYPE_CHECKING:
    from aidigest.db.repo import Repo


async def save_full_text(repo: Repo, item_id: str, ft: FullText) -> None:
    """Store the fetch outcome; on success also store the text and refresh the item's keys."""
    async with repo.connection() as conn:
        if ft.status == "ok":
            await conn.execute(
                "UPDATE items SET full_text = %s, full_text_status = 'ok' WHERE id = %s",
                (ft.text, item_id),
            )
        else:
            await conn.execute(
                "UPDATE items SET full_text_status = %s WHERE id = %s", (ft.status, item_id)
            )
    if ft.status != "ok":
        return
    [item] = await repo.get_items_by_ids([item_id])
    refreshed = with_identity(item)
    async with repo.connection() as conn:
        await conn.execute(
            "UPDATE items SET identity_keys = %s, links = %s WHERE id = %s",
            (refreshed.identity_keys, refreshed.links, item_id),
        )


async def save_discussion(
    repo: Repo, item_id: str, n_comments: int, comments: list[dict[str, Any]]
) -> None:
    async with repo.connection() as conn:
        await conn.execute(
            """
            INSERT INTO item_discussions (item_id, fetched_at, n_comments, comments)
            VALUES (%s, now(), %s, %s)
            ON CONFLICT (item_id) DO UPDATE SET
                fetched_at = now(), n_comments = EXCLUDED.n_comments,
                comments = EXCLUDED.comments
            """,
            (item_id, n_comments, Jsonb(comments)),
        )


async def discussion_counts(
    repo: Repo, item_ids: list[str], *, as_of: datetime | None = None
) -> dict[str, int]:
    """Comment counts of fetched discussions, for items that have one.

    With ``as_of``, a discussion fetched after it is left out, so a past day
    does not see comments that came later.
    """
    if not item_ids:
        return {}
    async with repo.connection() as conn:
        cur = await conn.execute(
            "SELECT item_id, n_comments FROM item_discussions WHERE item_id = ANY(%s) "
            "AND (%s::timestamptz IS NULL OR fetched_at <= %s)",
            (item_ids, as_of, as_of),
        )
        rows = await cur.fetchall()
    return {str(r[0]): int(r[1]) for r in rows}


async def metrics_as_of(repo: Repo, item_ids: list[str], as_of: datetime) -> dict[str, dict]:
    """Each item's latest metrics snapshot taken at or before ``as_of``, for items that have one."""
    if not item_ids:
        return {}
    async with repo.connection() as conn:
        cur = await conn.execute(
            "SELECT DISTINCT ON (item_id) item_id, metrics FROM item_metrics "
            "WHERE item_id = ANY(%s) AND observed_at <= %s ORDER BY item_id, observed_at DESC",
            (item_ids, as_of),
        )
        rows = await cur.fetchall()
    return {str(r[0]): dict(r[1] or {}) for r in rows}


async def record_metrics(repo: Repo, items: list[Item], *, observed_at: datetime) -> int:
    """Snapshot each item's metrics, skipping those unchanged since its latest snapshot.

    Returns the number of snapshots written.
    """
    written = 0
    async with repo.connection() as conn:
        for it in items:
            if not it.metrics:
                continue
            cur = await conn.execute(
                """
                INSERT INTO item_metrics (item_id, observed_at, metrics)
                SELECT %(id)s, %(at)s, %(metrics)s
                WHERE NOT EXISTS (
                    SELECT 1 FROM (
                        SELECT metrics FROM item_metrics WHERE item_id = %(id)s
                        ORDER BY observed_at DESC LIMIT 1
                    ) latest WHERE latest.metrics = %(metrics)s
                )
                ON CONFLICT (item_id, observed_at) DO UPDATE SET metrics = EXCLUDED.metrics
                """,
                {"id": it.id, "at": observed_at, "metrics": Jsonb(it.metrics)},
            )
            written += cur.rowcount
    return written


async def items_needing_full_text(repo: Repo, ids: list[str]) -> list[Item]:
    """The stored items among `ids` whose full text has not been tried."""
    if not ids:
        return []
    items = await repo.get_items_by_ids(ids)
    async with repo.connection() as conn:
        cur = await conn.execute(
            "SELECT id FROM items WHERE id = ANY(%s) AND full_text_status IS NULL", (ids,)
        )
        untried = {r[0] for r in await cur.fetchall()}
    return [it for it in items if it.id in untried]


async def backfill_identity_keys(
    repo: Repo, *, batch: int = 1000, dry_run: bool = False
) -> tuple[int, int]:
    """Compute identity keys and links for stored items that have none.

    Walks items with empty `identity_keys` in id order, `batch` at a time. Returns
    (items examined, items given keys); with `dry_run` the second count is what
    would be written and nothing is. Items that yield no keys are left as they are,
    and items that already have keys are never touched, so a re-run does nothing.
    """
    examined = updated = 0
    last = ""
    while True:
        async with repo.connection() as conn:
            cur = await conn.execute(
                "SELECT id FROM items WHERE identity_keys = '{}' AND id > %s ORDER BY id LIMIT %s",
                (last, batch),
            )
            ids = [r[0] for r in await cur.fetchall()]
        if not ids:
            return examined, updated
        last = ids[-1]
        examined += len(ids)
        keyed = [it for it in map(with_identity, await repo.get_items_by_ids(ids)) if it.identity_keys]
        updated += len(keyed)
        if dry_run or not keyed:
            continue
        async with repo.connection() as conn:
            async with conn.cursor() as cur:
                await cur.executemany(
                    "UPDATE items SET identity_keys = %s, links = %s "
                    "WHERE id = %s AND identity_keys = '{}'",
                    [(it.identity_keys, it.links, it.id) for it in keyed],
                )


async def ids_needing_discussion(
    repo: Repo, ids: list[str], *, now: datetime, max_age: timedelta
) -> set[str]:
    """The ids among `ids` with no stored discussion, or one older than `max_age`."""
    if not ids:
        return set()
    async with repo.connection() as conn:
        cur = await conn.execute(
            "SELECT item_id FROM item_discussions WHERE item_id = ANY(%s) AND fetched_at >= %s",
            (ids, now - max_age),
        )
        fresh = {r[0] for r in await cur.fetchall()}
    return set(ids) - fresh


async def get_discussions(
    repo: Repo, item_ids: list[str]
) -> dict[str, tuple[int, list[dict[str, Any]]]]:
    """Stored discussions by item id: (total comments, the stored top comments).

    Items without a stored discussion are absent.
    """
    if not item_ids:
        return {}
    async with repo.connection() as conn:
        cur = await conn.execute(
            "SELECT item_id, n_comments, comments FROM item_discussions WHERE item_id = ANY(%s)",
            (item_ids,),
        )
        return {r[0]: (int(r[1]), list(r[2] or [])) for r in await cur.fetchall()}


__all__ = [
    "backfill_identity_keys",
    "get_discussions",
    "ids_needing_discussion",
    "items_needing_full_text",
    "record_metrics",
    "save_discussion",
    "save_full_text",
]

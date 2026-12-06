"""Shared limits for reading new items with the model: how far back, how many, how much to spend."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime

from aidigest.db.repo import Repo
from aidigest.llm.ledger import get_ledger

# Items read per run (rules and model together), oldest first. A larger backlog is spread over
# the next runs instead of spending the day's budget in one go.
MAX_ITEMS_PER_RUN = 400
# How far back to read: two days on a database with no facts yet, three otherwise.
LOOKBACK_DAYS = 3
FIRST_LOOKBACK_DAYS = 2
# The ingest-time step stops once the day's spend reaches this share of the daily budget, so
# the daily digest always has the rest.
INTAKE_BUDGET_SHARE = 0.5


async def lookback_days(repo: Repo) -> int:
    """`FIRST_LOOKBACK_DAYS` when no item has facts yet, else `LOOKBACK_DAYS`."""
    async with repo.connection() as conn:
        cur = await conn.execute("SELECT EXISTS (SELECT 1 FROM item_facts)")
        row = await cur.fetchone()
    return LOOKBACK_DAYS if row and row[0] else FIRST_LOOKBACK_DAYS


async def unread_items(repo: Repo, since: datetime, until: datetime | None = None) -> int:
    """Items published since `since` (and before `until`) that still have no facts."""
    async with repo.connection() as conn:
        cur = await conn.execute(
            "SELECT count(*) FROM items i LEFT JOIN item_facts f ON f.item_id = i.id "
            "WHERE f.item_id IS NULL AND i.published_at >= %s "
            "AND (%s::timestamptz IS NULL OR i.published_at < %s)",
            (since, until, until),
        )
        row = await cur.fetchone()
    return int(row[0]) if row else 0


async def spent_today(now: datetime | None = None) -> float:
    """Dollars recorded in the ledger since the start of the current UTC day."""
    moment = (now or datetime.now(UTC)).astimezone(UTC)
    day_start = moment.replace(hour=0, minute=0, second=0, microsecond=0)
    return await get_ledger().spent_since(day_start)


log = logging.getLogger("aidigest.intake")

# Facts and assignment are read from the same unlocked queries; two runs at once would pay twice
# and could put one item into two new events. One session-level advisory lock serialises them.
INTAKE_LOCK_KEY = 0x41494E54
# How long the daily job waits for the lock, and how often it asks again.
LOCK_WAIT_SECONDS = 600.0
LOCK_POLL_SECONDS = 5.0
# A stage with fewer items than this due does not fall back on a share of skipped ones.
MIN_ITEMS_FOR_SKIP_RULE = 20


@asynccontextmanager
async def intake_lock(
    repo: Repo, *, wait_seconds: float = 0.0, poll_seconds: float | None = None
) -> AsyncIterator[bool]:
    """Hold the reading-and-grouping lock; yields whether it was obtained.

    With `wait_seconds` of 0 it asks once (a try-lock); otherwise it asks again every
    `poll_seconds` until `wait_seconds` have passed. The lock lives on one connection in
    autocommit mode, so the session is never left idle inside a transaction (a server that
    ends such sessions would otherwise take the lock with it). If that connection has died by
    the time the work is done, the lock died with it: that is logged and the work carries on.
    """
    pause = LOCK_POLL_SECONDS if poll_seconds is None else poll_seconds
    async with repo.connection() as conn:
        await conn.set_autocommit(True)
        obtained = False
        try:
            waited = 0.0
            while True:
                cur = await conn.execute("SELECT pg_try_advisory_lock(%s)", (INTAKE_LOCK_KEY,))
                row = await cur.fetchone()
                obtained = bool(row and row[0])
                if obtained or waited >= wait_seconds:
                    break
                await asyncio.sleep(pause)
                waited += pause
            yield obtained
        finally:
            if obtained:
                try:
                    await conn.execute("SELECT pg_advisory_unlock(%s)", (INTAKE_LOCK_KEY,))
                except Exception as exc:  # the session ended; its lock went with it
                    log.warning(
                        "intake lock: the lock connection was lost (%s)", type(exc).__name__
                    )
            try:
                await conn.set_autocommit(False)
            except Exception:  # a dead connection is discarded by the pool
                log.warning("intake lock: the connection could not be reset")

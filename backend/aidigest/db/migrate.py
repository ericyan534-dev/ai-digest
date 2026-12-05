"""Idempotent schema migration: apply db/schema.sql, then db/migrations/*.sql.

The schema is written with ``CREATE ... IF NOT EXISTS`` everywhere, so applying
it repeatedly is safe. This module is the canonical entrypoint used by
``scripts/migrate.py``.
"""

from __future__ import annotations

import asyncio

from aidigest.db.repo import Repo


async def migrate(dsn: str | None = None) -> None:
    """Connect, apply schema.sql, then any unapplied migrations (idempotent)."""
    repo = Repo(dsn)
    await repo.connect()
    try:
        await repo.init_schema()
        await repo.apply_migrations()
    finally:
        await repo.close()


def main() -> None:
    """Synchronous CLI entrypoint."""
    asyncio.run(migrate())


if __name__ == "__main__":
    main()


__all__ = ["migrate", "main"]

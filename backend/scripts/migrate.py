"""Apply the database schema and numbered migrations (idempotent). `make migrate` -> this.

Connects via the repository, calls `Repo.init_schema()` (applies `db/schema.sql`
with CREATE ... IF NOT EXISTS, safe to re-run), then `Repo.apply_migrations()`
(applies each unrecorded `db/migrations/*.sql` once) and prints which ran.
"""

from __future__ import annotations

import argparse
import asyncio

from aidigest.db.repo import get_repo
from scripts._common import setup_logging


async def _main() -> None:
    repo = await get_repo()
    await repo.init_schema()
    applied = await repo.apply_migrations()
    print("schema applied;", "migrations applied: " + ", ".join(applied) if applied
          else "no pending migrations")


def main() -> None:
    argparse.ArgumentParser(description="Apply ai-digest DB schema (idempotent).").parse_args()
    setup_logging()
    asyncio.run(_main())


if __name__ == "__main__":
    main()

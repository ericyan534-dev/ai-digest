"""Copy the last N days of production data into the local development database.

Usage (from ``backend/``)::

    SNAPSHOT_SOURCE_URL=postgresql://... python -m scripts.snapshot_prod --days 65

The source is read from ``SNAPSHOT_SOURCE_URL`` only, never from ``.env``, and is
opened read-only. The target is ``DATABASE_URL`` and must be a local database
(AIDIGEST_ALLOW_REMOTE_DB does not apply) different from the source.

Tables with generated ids (``feedback``, ``eval_runs``) keep their production ids,
so a local row with the same id is overwritten. Each table is committed on its own:
a failed run leaves a partial snapshot, and re-running completes it.
"""

from __future__ import annotations

import argparse
import asyncio
import os
import sys

from aidigest.config import get_settings
from aidigest.db.snapshot import copy_window


async def _main(days: int, batch: int) -> None:
    source = os.environ.get("SNAPSHOT_SOURCE_URL", "")
    if not source:
        sys.exit("SNAPSHOT_SOURCE_URL is not set (the source is never read from .env)")
    counts = await copy_window(source, get_settings().database_url, days=days, batch=batch)
    for table, n in counts.items():
        print(f"{table}: {n}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Snapshot recent production data locally.")
    parser.add_argument("--days", type=int, default=65)
    parser.add_argument("--batch", type=int, default=500)
    args = parser.parse_args()
    asyncio.run(_main(args.days, args.batch))


if __name__ == "__main__":
    main()

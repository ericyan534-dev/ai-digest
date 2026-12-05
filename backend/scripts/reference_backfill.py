"""Fetch reference newsletter issues into the local database.

Usage (from `backend/`): python -m scripts.reference_backfill --days 60
"""

from __future__ import annotations

import argparse
import asyncio
from datetime import UTC, datetime, timedelta

from aidigest.db.repo import get_repo
from aidigest.devdb import require_local_db
from aidigest.measure.fetch import backfill
from scripts._common import setup_logging


async def _main(days: int) -> None:
    repo = await get_repo()
    until = datetime.now(UTC).date()
    counts = await backfill(repo, since=until - timedelta(days=days), until=until)
    print(counts)


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch reference newsletter issues.")
    parser.add_argument("--days", type=int, default=60)
    args = parser.parse_args()
    require_local_db()
    setup_logging()
    asyncio.run(_main(args.days))


if __name__ == "__main__":
    main()

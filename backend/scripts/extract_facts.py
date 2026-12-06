"""Read recent items that have no facts yet into structured facts.

    python -m scripts.extract_facts --days 3
    python -m scripts.extract_facts --days 7 --limit 200

Writes to the configured database, which must be local unless
AIDIGEST_ALLOW_REMOTE_DB=1.
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from datetime import UTC, datetime, timedelta
from uuid import uuid4

from aidigest.db.repo import get_repo
from aidigest.devdb import require_local_db
from aidigest.events.facts import extract_pending
from aidigest.flows.intake import LOCK_WAIT_SECONDS, intake_lock
from aidigest.llm.factory import get_llm
from aidigest.llm.ledger import get_ledger, run_scope
from scripts._common import setup_logging, use_database_ledger


async def _main(days: int, limit: int) -> int:
    require_local_db()
    started = datetime.now(UTC)
    run_id = f"facts-{started:%Y%m%dT%H%M%S}-{uuid4().hex[:6]}"
    repo = await get_repo()
    llm = get_llm()
    try:
        async with intake_lock(repo, wait_seconds=LOCK_WAIT_SECONDS) as locked:
            if not locked:
                print("another run is reading and grouping items; try again later")
                return 1
            with run_scope(run_id):
                counts = await extract_pending(
                    repo, llm=llm, since=started - timedelta(days=days), limit=limit
                )
        spent = await get_ledger().spent_since(started)
    finally:
        await repo.close()
    tallies = " ".join(f"{k}={v}" for k, v in counts.items())
    print(f"run={run_id} {tallies} spent_usd={spent:.4f}")
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract facts for items that have none.")
    parser.add_argument("--days", type=int, required=True, help="look-back window in days")
    parser.add_argument("--limit", type=int, default=2000, help="most items to read")
    args = parser.parse_args()
    setup_logging()
    use_database_ledger()
    sys.exit(asyncio.run(_main(args.days, args.limit)))


if __name__ == "__main__":
    main()

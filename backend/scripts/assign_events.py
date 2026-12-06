"""Attach recent items that have facts but no event to events.

    python -m scripts.assign_events --days 3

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
from aidigest.events.assign import assign_pending
from aidigest.flows.intake import LOCK_WAIT_SECONDS, intake_lock
from aidigest.llm.factory import get_llm
from aidigest.llm.ledger import get_ledger, run_scope
from scripts._common import setup_logging, use_database_ledger


async def _main(days: int, limit: int) -> int:
    require_local_db()
    started = datetime.now(UTC)
    run_id = f"assign-{started:%Y%m%dT%H%M%S}-{uuid4().hex[:6]}"
    repo = await get_repo()
    llm = get_llm()
    try:
        async with intake_lock(repo, wait_seconds=LOCK_WAIT_SECONDS) as locked:
            if not locked:
                print("another run is reading and grouping items; try again later")
                return 1
            with run_scope(run_id):
                counts = await assign_pending(
                    repo, llm=llm, since=started - timedelta(days=days), limit=limit
                )
        spent = await get_ledger().spent_since(started)
    finally:
        await repo.close()
    verdicts = " ".join(f"{k}={v}" for k, v in sorted(counts.items())) or "nothing to assign"
    print(f"run={run_id} {verdicts} spent_usd={spent:.4f}")
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description="Assign items with facts to events.")
    parser.add_argument("--days", type=int, required=True, help="look-back window in days")
    parser.add_argument("--limit", type=int, default=2000, help="most items to assign")
    args = parser.parse_args()
    setup_logging()
    use_database_ledger()
    sys.exit(asyncio.run(_main(args.days, args.limit)))


if __name__ == "__main__":
    main()

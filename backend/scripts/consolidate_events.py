"""Merge events that were opened twice for one occurrence.

    python -m scripts.consolidate_events --days 7
    python -m scripts.consolidate_events --days 7 --dry-run

With --dry-run, prints the pairs a run would ask the model about, without asking
or writing anything. Uses the configured database, which must be local unless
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
from aidigest.events.consolidate import consolidate, plan_merges
from aidigest.llm.factory import get_llm
from aidigest.llm.ledger import get_ledger, run_scope
from scripts._common import setup_logging, use_database_ledger


async def _main(days: int, dry_run: bool) -> int:
    require_local_db()
    started = datetime.now(UTC)
    since = started - timedelta(days=days)
    repo = await get_repo()
    try:
        if dry_run:
            pairs = await plan_merges(repo, since=since)
            for p in pairs:
                shared = ", ".join(p.shared_entities)
                print(
                    f"{p.keep.id} <- {p.drop.id} cosine={p.cosine:.3f} shared=[{shared}]\n"
                    f"    keep: {p.keep.title}\n    drop: {p.drop.title}"
                )
            print(f"dry run: {len(pairs)} pair(s) would be asked; nothing was written")
            return 0
        run_id = f"consolidate-{started:%Y%m%dT%H%M%S}-{uuid4().hex[:6]}"
        with run_scope(run_id):
            counts = await consolidate(repo, llm=get_llm(), since=since)
        spent = await get_ledger().spent_since(started)
    finally:
        await repo.close()
    print(
        f"run={run_id} checked={counts['checked']} merged={counts['merged']} "
        f"spent_usd={spent:.4f}"
    )
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge duplicate events.")
    parser.add_argument("--days", type=int, default=7, help="events updated in this many days")
    parser.add_argument(
        "--dry-run", action="store_true", help="print the pairs to ask about; ask and write nothing"
    )
    args = parser.parse_args()
    setup_logging()
    use_database_ledger()
    sys.exit(asyncio.run(_main(args.days, args.dry_run)))


if __name__ == "__main__":
    main()

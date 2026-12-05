"""Compute identity keys and links for items stored before they existed.

    python -m scripts.backfill_identity --dry-run
    python -m scripts.backfill_identity --batch 500

Only items whose `identity_keys` is empty are touched, so it is safe to re-run.
Local database only (as for `scripts.backfill_sources`); a remote one needs
`--allow-remote` or AIDIGEST_ALLOW_REMOTE_DB=1.
"""

from __future__ import annotations

import argparse
import asyncio
import sys

from aidigest.db.repo import get_repo
from aidigest.devdb import RemoteDatabaseRefused, require_local_db
from aidigest.ingest.enrich_store import backfill_identity_keys
from scripts._common import setup_logging


async def _main(batch: int, dry_run: bool) -> int:
    repo = await get_repo()
    examined, updated = await backfill_identity_keys(repo, batch=batch, dry_run=dry_run)
    verb = "would update" if dry_run else "updated"
    print(f"examined {examined} items without keys; {verb} {updated}")
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description="Backfill identity keys for older items.")
    parser.add_argument("--batch", type=int, default=1000, help="items per query (default 1000)")
    parser.add_argument("--dry-run", action="store_true", help="count what would change; write nothing")
    parser.add_argument("--allow-remote", action="store_true", help="permit a non-local database")
    args = parser.parse_args()
    if args.batch < 1:
        parser.error("--batch must be at least 1")
    setup_logging()
    if not args.allow_remote:
        try:
            require_local_db()
        except RemoteDatabaseRefused as exc:
            print(f"refused: {exc}", file=sys.stderr)
            sys.exit(2)
    sys.exit(asyncio.run(_main(args.batch, args.dry_run)))


if __name__ == "__main__":
    main()

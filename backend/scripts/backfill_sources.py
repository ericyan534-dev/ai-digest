"""Load history from sources that keep an archive (HN, HF papers, arXiv, sitemaps, releases).

    python -m scripts.backfill_sources --days 30
    python -m scripts.backfill_sources --start 2026-11-01 --end 2026-11-07 --sources hn,arxiv

Local database only. Full text and discussion are not fetched here.
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from datetime import UTC, date, datetime, timedelta

from aidigest.db.repo import get_repo
from aidigest.devdb import RemoteDatabaseRefused, require_local_db
from aidigest.ingest.backfill import backfill
from scripts._common import setup_logging


def _table(report: dict[str, dict[str, int]]) -> str:
    width = max([len("source"), *(len(s) for s in report)])
    lines = [f"{'source':<{width}}  {'fetched':>7}  {'new':>5}"]
    lines += [f"{s:<{width}}  {c['fetched']:>7}  {c['new']:>5}" for s, c in sorted(report.items())]
    return "\n".join(lines)


async def _main(start: date, end: date, sources: list[str] | None) -> int:
    repo = await get_repo()
    errors: list[str] = []
    try:
        report = await backfill(repo, start=start, end=end, sources=sources, errors=errors)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(_table(report))
    for line in errors:
        print(f"error: {line}", file=sys.stderr)
    return 1 if errors else 0


def main() -> None:
    parser = argparse.ArgumentParser(description="Backfill items from archive-keeping sources.")
    parser.add_argument("--days", type=int, help="the last N days, ending today")
    parser.add_argument("--start", type=date.fromisoformat, help="first day, YYYY-MM-DD")
    parser.add_argument("--end", type=date.fromisoformat, help="last day, YYYY-MM-DD (default today)")
    parser.add_argument("--sources", help="comma-separated source names (default: all)")
    args = parser.parse_args()
    today = datetime.now(UTC).date()
    end = args.end or today
    if args.days:
        start = end - timedelta(days=args.days - 1)
    elif args.start:
        start = args.start
    else:
        parser.error("give --days or --start")
    sources = [s.strip() for s in args.sources.split(",")] if args.sources else None
    setup_logging()
    try:
        require_local_db()
    except RemoteDatabaseRefused as exc:
        print(f"refused: {exc}", file=sys.stderr)
        sys.exit(2)
    sys.exit(asyncio.run(_main(start, end, sources)))


if __name__ == "__main__":
    main()

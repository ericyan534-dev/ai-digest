"""Run ingestion only (fetch sources -> upsert items). `make` / cron entrypoint.

    python -m scripts.ingest            # run_ingest's default look-back (academia window, 96h)
    python -m scripts.ingest --hours 72
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from datetime import UTC, datetime, timedelta

from aidigest.flows.pipeline import CriticalSourceError, run_ingest
from scripts._common import setup_logging


async def _main(hours: int | None = None) -> int:
    # None lets run_ingest apply its own (wider, academia) look-back.
    since = None if hours is None else datetime.now(UTC) - timedelta(hours=hours)
    try:
        written = await run_ingest(since=since)
    except CriticalSourceError as exc:
        print(f"ingest FAILED: {exc}", file=sys.stderr)
        return 1
    print(f"ingested items written={written}")
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest sources into the items table.")
    parser.add_argument("--hours",
        type=int,
        default=None,
        help="look-back window in hours (default: the pipeline's academia look-back)",
    )
    args = parser.parse_args()
    setup_logging()
    sys.exit(asyncio.run(_main(args.hours)))


if __name__ == "__main__":
    main()

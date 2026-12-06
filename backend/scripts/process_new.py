"""Read and group newly ingested items. Runs after ingest in the scheduled job.

    python -m scripts.process_new

Facts, then event assignment, for items of the last three days that lack them. A model outage
or a spent budget ends the step cleanly (exit 0, the items wait for the next run); a
configuration error exits 1; unapplied migrations exit 2.
"""

from __future__ import annotations

import asyncio
import sys

from aidigest.config import get_settings
from aidigest.db.repo import get_repo
from aidigest.flows.process_new import ProcessNewResult, process_new
from aidigest.llm.factory import get_llm
from scripts._common import setup_logging, use_database_ledger


def format_result(result: ProcessNewResult) -> list[str]:
    lines = [
        f"{name}: " + ", ".join(f"{k}={v}" for k, v in sorted(counts.items()))
        for name, counts in result.counts.items()
    ]
    return lines + result.notes


async def _main() -> int:
    if not enabled():
        print("AIDIGEST_DAILY_PIPELINE is not `events`: nothing to read or group")
        return 0
    repo = await get_repo()
    try:
        result = await process_new(repo, llm=get_llm())
    finally:
        await repo.close()
    for line in format_result(result):
        print(line)
    return result.exit_code


def enabled() -> bool:
    """Whether the event pipeline is the one in use; with `legacy` nothing of it runs."""
    return get_settings().daily_pipeline == "events"


def main() -> None:
    setup_logging()
    if not enabled():
        print("AIDIGEST_DAILY_PIPELINE is not `events`: nothing to read or group")
        sys.exit(0)
    use_database_ledger()
    sys.exit(asyncio.run(_main()))


if __name__ == "__main__":
    main()

"""Extract reference events and build consensus windows in the local database.

Usage (from `backend/`): python -m scripts.reference_build --days 60

Windows stop two days before today: a window for D also reads issues dated D+1,
and a built window is never rebuilt, so building one before D+1's issues exist
would leave D's unmatched stories unmatched for good.
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from collections import Counter
from datetime import UTC, datetime, timedelta

from aidigest.db.repo import get_repo
from aidigest.devdb import require_local_db
from aidigest.llm.factory import get_llm
from aidigest.measure.consensus import build_range
from aidigest.measure.extract import extract_pending
from aidigest.measure.store import built_windows, list_consensus, list_issues
from scripts._common import setup_logging, use_database_ledger

CURATORS = ("ainews", "tldr_ai")


async def _main(days: int) -> int:
    """Run extraction and the windows; return the process exit status."""
    repo = await get_repo()
    llm = get_llm()
    extraction = await extract_pending(repo, llm=llm)
    print(extraction)
    until = datetime.now(UTC).date() - timedelta(days=2)
    since = until - timedelta(days=days)
    before = await built_windows(repo, since=since, until=until)
    built = await build_range(repo, since=since, until=until, llm=llm)
    after = await built_windows(repo, since=since, until=until)
    for d in sorted(after - before):
        issues = await list_issues(repo, since=d, until=d)
        counts = Counter(i.curator for i in issues)
        per_curator = " ".join(f"{c}={counts.get(c, 0)}" for c in CURATORS)
        print(f"built {d.isoformat()}: issues {per_curator}")
    events = await list_consensus(repo, since=since, until=until)
    multi = sum(1 for e in events if e.n_curators >= 2)
    print(f"windows built: {built}; consensus events: {len(events)} ({multi} with 2+ curators)")
    for e in events:
        if e.is_consensus_lead:
            print(
                f"{e.news_date.isoformat()}  lead_votes={e.lead_votes} "
                f"curators={'+'.join(e.curators)}  {e.what}"
            )

    status = 0
    if extraction["failed"]:
        print(f"FAILED: {extraction['failed']} issue(s) failed extraction (see the log)")
        status = 1
    unbuilt = []
    d = since
    while d <= until:
        if d not in after:
            unbuilt.append(d)
        d += timedelta(days=1)
    if unbuilt:
        print(
            f"FAILED: window {unbuilt[0].isoformat()} could not be built; the run stopped "
            "there and the next run resumes from it (see the log)"
        )
        status = 1
    return status


def main() -> None:
    parser = argparse.ArgumentParser(description="Build reference consensus events.")
    parser.add_argument("--days", type=int, default=60)
    args = parser.parse_args()
    require_local_db()
    setup_logging()
    use_database_ledger()
    sys.exit(asyncio.run(_main(args.days)))


if __name__ == "__main__":
    main()

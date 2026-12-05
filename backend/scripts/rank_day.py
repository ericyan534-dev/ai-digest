"""Rank one day's events into a daily issue and print its slots.

    python -m scripts.rank_day --date 2026-12-05 [--no-model] [--no-save]

The window ends at 15:00 UTC on the date and starts at the previous daily
issue's cutoff (36 hours earlier when there is none). The day is saved as
``daily-<date>`` unless ``--no-save``. Writes to the configured database, which
must be local unless AIDIGEST_ALLOW_REMOTE_DB=1.
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from datetime import UTC, date, datetime, time

from aidigest.db.repo import get_repo
from aidigest.devdb import require_local_db
from aidigest.events import store
from aidigest.llm.factory import get_llm
from aidigest.ranking import select
from aidigest.ranking.models import RankedDay
from scripts._common import setup_logging

CUTOFF = time(15, 0, tzinfo=UTC)


def _print(day: RankedDay, titles: dict[str, str]) -> None:
    print(f"window {day.window_start.isoformat()} .. {day.window_end.isoformat()}  tier={day.tier}")
    scores = day.status.get("slot_scores", {})
    for slot in day.slots:
        note = f"  [{slot.note}]" if slot.note else ""
        score = scores.get(slot.event_id, {})
        print(
            f"{slot.rank:>3} {slot.placement:<6} "
            f"strength={score.get('strength', 0.0):.3f} fused={score.get('fused', 0.0):.3f}  "
            f"{titles.get(slot.event_id, slot.event_id)}{note}"
        )
    print(f"degraded: {', '.join(day.degraded) or 'none'}")
    for key, value in day.status.items():
        if key != "slot_scores":
            print(f"{key}: {value}")


async def _main(day: date, *, run_model: bool, save: bool) -> int:
    require_local_db()
    end = datetime.combine(day, CUTOFF)
    repo = await get_repo()
    llm = get_llm()
    try:
        if save:
            ranked = await select.rank_and_save(
                repo, llm=llm, issue_id=f"daily-{day.isoformat()}", window_end=end,
                run_model=run_model,
            )  # fmt: skip
        else:
            start = await select.window_start_for(repo, end)
            ranked = await select.rank_window(
                repo, llm=llm, window_start=start, window_end=end, run_model=run_model
            )
        events = await store.get_events(repo, [s.event_id for s in ranked.slots])
    finally:
        await repo.close()
    _print(ranked, {e.id: e.title for e in events})
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description="Rank one day's events into a daily issue.")
    parser.add_argument("--date", type=date.fromisoformat, required=True, help="YYYY-MM-DD")
    parser.add_argument("--no-model", action="store_true", help="fused order, no model calls")
    parser.add_argument("--no-save", action="store_true", help="print only; store nothing")
    args = parser.parse_args()
    setup_logging()
    sys.exit(asyncio.run(_main(args.date, run_model=not args.no_model, save=not args.no_save)))


if __name__ == "__main__":
    main()

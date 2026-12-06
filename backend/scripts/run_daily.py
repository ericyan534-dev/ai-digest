"""Generate today's daily digest. `make daily` -> this.

    python -m scripts.run_daily                  # today, no delivery
    python -m scripts.run_daily --date 2026-06-21
    python -m scripts.run_daily --deliver        # also email/telegram
    python -m scripts.run_daily --deliver --if-missing  # catch-up; no-op if already shipped
    python -m scripts.run_daily --pipeline events        # the event-based pipeline

The pipeline defaults to AIDIGEST_DAILY_PIPELINE (`legacy` unless set). With `events`, a failing
stage or an empty issue falls back to the current pipeline for that day; the output says which
path produced the digest. Exit code 1 when delivery failed after the digest was saved.
"""

from __future__ import annotations

import argparse
import asyncio
import sys

from aidigest.config import get_settings
from aidigest.deliver.render_md import render_daily_md
from aidigest.devdb import is_local_dsn
from aidigest.flows.daily_events import DailyEventsResult, PastDateRefused, run_daily_events
from aidigest.flows.pipeline import run_daily, run_daily_if_missing
from scripts._common import setup_logging


async def _legacy(date: str | None, deliver: bool, if_missing: bool) -> int:
    if if_missing:
        digest = await run_daily_if_missing(date=date, deliver=deliver)
        if digest is None:
            # The resolved date is already in the run log (_catch_up logs date=%s
            # on both skip paths); this just needs to be clear to a human reading
            # stdout, so echo back what the caller asked for.
            print(
                f"skipped: {date or 'today'} — daily digest already shipped "
                "or a run is in flight"
            )
            return 0
    else:
        digest = await run_daily(date=date, deliver=deliver)
    print(render_daily_md(digest))
    return 0


async def _events(
    date: str | None, deliver: bool, if_missing: bool, allow_past: bool = False
) -> int:
    if allow_past and not is_local_dsn(get_settings().database_url):
        print("--allow-past only works against a local database", file=sys.stderr)
        return 2
    try:
        result = await run_daily_events(
            date=date, deliver=deliver, if_missing=if_missing, allow_past=allow_past
        )
    except PastDateRefused as exc:
        print(
            f"refused: {exc}. Use --allow-past with a local database to rank it anyway.",
            file=sys.stderr,
        )
        return 2
    for line in format_events_result(result):
        print(line)
    if result.digest is not None and result.path != "skipped":
        print(render_daily_md(result.digest))
    return 0 if result.ok else 1


def format_events_result(result: DailyEventsResult) -> list[str]:
    """What the event pipeline did, for the run log: the path taken, each stage, delivery."""
    lines = [f"pipeline: {result.path} ({result.date})"]
    if result.fallback_reason:
        lines.append(f"fell back to the current pipeline: {result.fallback_reason}")
    if result.skipped_reason:
        lines.append(f"skipped: {result.skipped_reason}")
    for stage in result.stages:
        state = "ok" if stage.ok else "FAILED"
        note = stage.detail.get("error") or stage.detail.get("skipped") or ""
        lines.append(
            f"{stage.name:<8} {state:<6} {stage.seconds:>7.1f}s ${stage.cost_usd:.4f} {note}".rstrip()
        )
    if result.delivered is not None:
        lines.append(f"delivered: {result.delivered}")
    if result.delivery_error:
        lines.append(f"delivery problem: {result.delivery_error}")
    return lines


async def _main(
    date: str | None,
    deliver: bool,
    if_missing: bool,
    pipeline: str = "legacy",
    allow_past: bool = False,
) -> int:
    if pipeline == "events":
        return await _events(date, deliver, if_missing, allow_past)
    return await _legacy(date, deliver, if_missing)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate the daily digest.")
    parser.add_argument("--date", default=None, help="ISO date YYYY-MM-DD (default: today)")
    parser.add_argument("--deliver", action="store_true", help="send via email/telegram")
    parser.add_argument(
        "--if-missing",
        action="store_true",
        help="only run if this date's digest has not already shipped; for catch-up "
        "after a missed schedule",
    )
    parser.add_argument(
        "--pipeline",
        choices=("events", "legacy"),
        default=None,
        help="which pipeline writes the digest (default: AIDIGEST_DAILY_PIPELINE, else legacy)",
    )
    parser.add_argument(
        "--allow-past",
        action="store_true",
        help="event pipeline: rank a date other than today (local database only)",
    )
    args = parser.parse_args()
    setup_logging()
    pipeline = args.pipeline or get_settings().daily_pipeline
    sys.exit(
        asyncio.run(_main(args.date, args.deliver, args.if_missing, pipeline, args.allow_past))
    )


if __name__ == "__main__":
    main()

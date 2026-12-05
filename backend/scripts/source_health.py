"""Print per-source health from recorded runs and optionally alert via Telegram.

    python -m scripts.source_health               # last 24h
    python -m scripts.source_health --hours 48 --alert

Exit code 2 when any alert is critical (hn / arxiv), else 0; with --alert always 0.
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from collections import defaultdict
from datetime import UTC, datetime, timedelta

from aidigest.db.repo import get_repo
from aidigest.deliver.telegram_bot import send_message
from aidigest.ingest._health import SourceRun
from aidigest.ingest.config import load_sources
from aidigest.obs.health import (
    HISTORY,
    HealthAlert,
    daily_median,
    evaluate,
    monitored_runs,
    should_send,
    split,
)
from aidigest.obs.health_store import recent_source_runs
from scripts._common import setup_logging

_STATE_KEY = "health_alert_state"


def _pairs(alerts: list[HealthAlert]) -> list[list[str]]:
    return sorted([a.source, a.kind] for a in alerts)


def report_lines(runs: list[SourceRun], *, now: datetime, hours: int) -> list[str]:
    """One line per monitored source: last status, recent items, daily median."""
    by_source: defaultdict[str, list[SourceRun]] = defaultdict(list)
    for r in monitored_runs(runs):
        by_source[r.source].append(r)
    cutoff = now - timedelta(hours=hours)
    lines = []
    for source in sorted(by_source):
        history, _ = split(by_source[source], now=now)
        recent = [r for r in by_source[source] if r.started_at >= cutoff]
        last = by_source[source][-1]
        fetched = sum(r.items_fetched for r in recent)
        median = daily_median(history, now=now)
        extra = "".join(
            f" {key}={sum(r.detail.get(key, 0) for r in recent)}"
            for key in sorted({k for r in recent for k in r.detail})
        )
        lines.append(
            f"{source:<24} last={last.status:<7} items_{hours}h={fetched:<5} "
            f"daily_median={median:g}{extra}"
        )
    if by_source:
        # An enabled source with no history at all is shown, not alerted on.
        never = sorted(s.name for s in load_sources() if s.enabled and s.name not in by_source)
        lines += [f"{name:<24} last=never run" for name in never]
    return lines


async def _main(hours: int, alert: bool) -> int:
    now = datetime.now(UTC)
    repo = await get_repo()
    runs = await recent_source_runs(repo, since=now - HISTORY - timedelta(hours=24))
    for line in report_lines(runs, now=now, hours=hours):
        print(line)

    alerts: list[HealthAlert] = evaluate(runs, now=now)
    for a in alerts:
        print(f"ALERT [{a.kind}{', critical' if a.critical else ''}] {a.source}: {a.detail}")
    if alert:
        previous = await repo.get_app_state(_STATE_KEY)
        if should_send(previous, alerts, now=now):
            lines = [f"Source health: {len(alerts)} alert(s)"]
            lines += [f"- {a.source} {a.kind}: {a.detail}" for a in alerts]
            # Record as sent only on success, so a rejected or unconfigured send is retried.
            if await send_message("\n".join(lines)):
                await repo.save_app_state(
                    _STATE_KEY, {"alerts": _pairs(alerts), "sent_at": now.isoformat()}
                )
        elif not alerts and previous and previous.get("alerts"):
            # Cleared: remember that, so a recurrence is announced again.
            await repo.save_app_state(
                _STATE_KEY, {"alerts": [], "sent_at": previous.get("sent_at", now.isoformat())}
            )
    # With --alert the Telegram message is the page (and ingest's own exit code covers a
    # hard critical failure), so exit 0 rather than tripping the workflow's failure page.
    return 2 if not alert and any(a.critical for a in alerts) else 0


def main() -> None:
    parser = argparse.ArgumentParser(description="Report source health from recorded runs.")
    parser.add_argument("--hours", type=int, default=24, help="window for the items column (alerts always use a 24-hour window)")
    parser.add_argument("--alert", action="store_true", help="send alerts via Telegram, then exit 0 even on a critical alert")
    args = parser.parse_args()
    setup_logging()
    sys.exit(asyncio.run(_main(args.hours, args.alert)))


if __name__ == "__main__":
    main()

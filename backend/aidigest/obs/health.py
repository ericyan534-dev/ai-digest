"""Source-health alert rules, evaluated over recorded ``SourceRun`` rows.

History is the 14 days before ``now``; the window is the last 24 hours. A
source's daily median is the median of its per-day ``items_fetched`` totals over
history days that have at least one run, so a naturally quiet source (a lab blog
that posts monthly) never alerts, while a normally busy one going quiet does.
"""

from __future__ import annotations

import statistics
from collections import defaultdict
from datetime import datetime, timedelta
from typing import Literal

from pydantic import BaseModel

from aidigest.ingest._health import SourceRun
from aidigest.ingest.config import critical_sources, monitored_sources

HISTORY = timedelta(days=14)
WINDOW = timedelta(hours=24)
# A source is only "stale" once we have watched it for a week: right after the health
# table is created, every quiet source would otherwise look dead.
_STALE_MIN_OBSERVED = timedelta(days=7)
_FAILING_MIN_RUNS = 3
_SILENT_MIN_MEDIAN = 5
_DEGRADED_MIN_MEDIAN = 10
_DEGRADED_FRACTION = 0.3


class HealthAlert(BaseModel):
    source: str
    kind: Literal["failing", "silent", "degraded", "stale"]
    detail: str
    critical: bool


def daily_median(history: list[SourceRun], *, now: datetime) -> float:
    """Median of per-day fetched totals over history days that have a run."""
    per_day: dict[int, int] = defaultdict(int)
    for r in history:
        per_day[(now - r.started_at) // timedelta(days=1)] += r.items_fetched
    return float(statistics.median(per_day.values())) if per_day else 0.0


def split(
    runs: list[SourceRun], *, now: datetime
) -> tuple[list[SourceRun], list[SourceRun]]:
    """(history, window) for one source's runs; history excludes the window."""
    window = [r for r in runs if now - WINDOW <= r.started_at <= now]
    history = [r for r in runs if now - HISTORY <= r.started_at < now - WINDOW]
    return history, window


def _add(
    alerts: list[HealthAlert],
    source: str,
    critical: bool,
    kind: Literal["failing", "silent", "degraded", "stale"],
    detail: str,
) -> None:
    alerts.append(HealthAlert(source=source, kind=kind, detail=detail, critical=critical))


ALERT_REPEAT = timedelta(hours=24)


def should_send(
    previous: dict | None, alerts: list[HealthAlert], *, now: datetime
) -> bool:
    """Whether to notify: alerts exist and are new, or were last sent over 24h ago.

    ``previous`` is the stored ``{"alerts": [[source, kind], ...], "sent_at": iso}``.
    """
    if not alerts:
        return False
    if not previous:
        return True
    current = {(a.source, a.kind) for a in alerts}
    last = {(str(s), str(k)) for s, k in previous.get("alerts", [])}
    if current != last:
        return True
    try:
        sent_at = datetime.fromisoformat(previous["sent_at"])
    except (KeyError, TypeError, ValueError):
        return True
    return now - sent_at > ALERT_REPEAT


def monitored_runs(runs: list[SourceRun]) -> list[SourceRun]:
    """The runs of sources health covers (see ``monitored_sources``)."""
    covered = monitored_sources()
    return [r for r in runs if r.source in covered]


def evaluate(runs: list[SourceRun], *, now: datetime) -> list[HealthAlert]:
    """Apply the alert rules to every monitored source in ``runs``; sorted by source."""
    by_source: dict[str, list[SourceRun]] = defaultdict(list)
    for r in monitored_runs(runs):
        by_source[r.source].append(r)

    critical_names = critical_sources()
    alerts: list[HealthAlert] = []
    for source in sorted(by_source):
        history, window = split(by_source[source], now=now)
        if not window:
            continue
        critical = source in critical_names
        median = daily_median(history, now=now)
        total = sum(r.items_fetched for r in window)
        failing = len(window) >= _FAILING_MIN_RUNS and all(r.status == "error" for r in window)

        if failing:
            last = next((r.error for r in reversed(window) if r.error), None)
            _add(alerts, source, critical, "failing", f"all {len(window)} runs in 24h errored" + (f": {last}" if last else ""))
        silent = median >= _SILENT_MIN_MEDIAN and total == 0
        if silent:
            _add(alerts, source, critical, "silent", f"0 items in 24h (daily median {median:g})")
        elif median >= _DEGRADED_MIN_MEDIAN and total < _DEGRADED_FRACTION * median:
            _add(alerts, source, critical, "degraded", f"{total} items in 24h vs daily median {median:g}")
        observed = min(r.started_at for r in [*history, *window])
        if (
            not failing
            and now - observed >= _STALE_MIN_OBSERVED
            and sum(r.items_fetched for r in history) + total == 0
        ):
            _add(alerts, source, critical, "stale", "nothing fetched in 14 days")
    return alerts


__all__ = ["HealthAlert", "monitored_runs", "daily_median", "evaluate", "should_send", "split"]

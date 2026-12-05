"""Backfill: load history from sources that keep an archive.

Each range-capable adapter is asked for one window at a time (a day by default),
so a failure in one window loses only that window. Items go in with identity keys
and an engagement snapshot; full text and discussion are not fetched.
"""

from __future__ import annotations

from datetime import UTC, date, datetime, time, timedelta
from typing import TYPE_CHECKING, Protocol, runtime_checkable

from aidigest.ingest._health import collecting, note_error
from aidigest.ingest._util import log
from aidigest.ingest.enrich_store import record_metrics
from aidigest.ingest.identity import with_identity
from aidigest.models import Item
from aidigest.obs.health_store import existing_item_ids

if TYPE_CHECKING:
    from aidigest.db.repo import Repo


@runtime_checkable
class RangeAdapter(Protocol):
    name: str

    async def fetch_range(self, start: datetime, end: datetime) -> list[Item]:
        """Items from the half-open interval [start, end)."""
        ...


def range_adapters() -> list[RangeAdapter]:
    """The enabled adapters that can fetch a date range."""
    from aidigest.ingest.registry import all_adapters

    return [a for a in all_adapters() if isinstance(a, RangeAdapter)]


def _windows(start: date, end: date, step_days: int) -> list[tuple[datetime, datetime]]:
    """Consecutive [from, to) windows covering the days start..end inclusive."""
    first = datetime.combine(start, time.min, tzinfo=UTC)
    stop = datetime.combine(end, time.min, tzinfo=UTC) + timedelta(days=1)
    out: list[tuple[datetime, datetime]] = []
    cursor = first
    while cursor < stop:
        out.append((cursor, min(cursor + timedelta(days=step_days), stop)))
        cursor += timedelta(days=step_days)
    return out


async def backfill(
    repo: Repo,
    *,
    start: date,
    end: date,
    sources: list[str] | None = None,
    step_days: int = 1,
    adapters: list[RangeAdapter] | None = None,
    errors: list[str] | None = None,
) -> dict[str, dict[str, int]]:
    """Fetch and store the days start..end (inclusive) from each chosen source.

    Returns `{source: {"fetched": n, "new": n}}`. A window that fails is noted and
    skipped; each failure is also appended to `errors` when given.
    """
    if step_days < 1:
        raise ValueError("step_days must be at least 1")
    chosen = adapters if adapters is not None else range_adapters()
    if sources is not None:
        unknown = sorted(set(sources) - {a.name for a in chosen})
        if unknown:
            raise ValueError(
                f"no range-capable source named {', '.join(unknown)} "
                f"(available: {', '.join(sorted(a.name for a in chosen))})"
            )
        chosen = [a for a in chosen if a.name in sources]
    report: dict[str, dict[str, int]] = {}
    for adapter in chosen:
        counts = report.setdefault(adapter.name, {"fetched": 0, "new": 0})
        # A source whose one fetch covers any range is asked once, not per window.
        step = (end - start).days + 1 if getattr(adapter, "single_range", False) else step_days
        for window_start, window_end in _windows(start, end, step):
            with collecting() as seen:
                try:
                    items = await adapter.fetch_range(window_start, window_end)
                except Exception as exc:
                    log.warning("backfill %s %s failed: %s", adapter.name, window_start.date(), exc)
                    note_error(exc)
                    items = []
            if seen.count and errors is not None:
                more = f" (+{seen.count - 1} more)" if seen.count > 1 else ""
                errors.append(f"{adapter.name} {window_start.date()}: {seen.error}{more}")
            if not items:
                continue
            items = list({it.id: with_identity(it) for it in items}.values())
            known = await existing_item_ids(repo, [it.id for it in items])
            await repo.upsert_items(items)
            await record_metrics(repo, items, observed_at=datetime.now(UTC))
            counts["fetched"] += len(items)
            counts["new"] += sum(it.id not in known for it in items)
    return report


__all__ = ["RangeAdapter", "backfill", "range_adapters"]

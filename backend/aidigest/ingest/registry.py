"""Adapter registry — the one place that knows every source.

`all_adapters()` assembles the singleton adapters (hn/reddit/arxiv/openreview/
hf_papers/smol.ai) plus one `RSSAdapter` per row in `FEEDS`.
`ingest_all()` runs them all concurrently, isolates per-adapter failures, and
returns a de-duplicated-by-id list of Items — never crashing the batch.
"""

from __future__ import annotations

import asyncio
import time
from datetime import UTC, datetime
from functools import lru_cache

from aidigest.ingest._health import SourceRun, collecting, note_error, status_for
from aidigest.ingest._util import log
from aidigest.ingest.arxiv import ADAPTER as ARXIV
from aidigest.ingest.base import Adapter
from aidigest.ingest.feeds import FEEDS
from aidigest.ingest.hf_papers import ADAPTER as HF_PAPERS
from aidigest.ingest.hn import ADAPTER as HN
from aidigest.ingest.openreview import ADAPTER as OPENREVIEW
from aidigest.ingest.reddit import ADAPTER as REDDIT
from aidigest.ingest.rss import RSSAdapter
from aidigest.ingest.smolai import ADAPTER as SMOLAI
from aidigest.models import Item

# The fixed, non-RSS adapters (single instance each).
_CORE_ADAPTERS: tuple[Adapter, ...] = (
    HN,
    REDDIT,
    ARXIV,
    OPENREVIEW,
    HF_PAPERS,
    SMOLAI,
)


@lru_cache(maxsize=1)
def all_adapters() -> list[Adapter]:
    """Return every enabled adapter instance (core + one RSSAdapter per FEEDS row)."""
    rss_adapters: list[Adapter] = [
        RSSAdapter(name=slug, url=url, family=family) for slug, url, family in FEEDS
    ]
    return [*_CORE_ADAPTERS, *rss_adapters]


def get_adapter(name: str) -> Adapter | None:
    """Look up a single adapter by its `name` (e.g. 'hn', 'rss:openai')."""
    for adapter in all_adapters():
        if adapter.name == name:
            return adapter
    return None


async def _run_one(adapter: Adapter, since: datetime) -> tuple[list[Item], SourceRun]:
    """Run one adapter, isolating any exception into an empty result + a SourceRun."""
    started = datetime.now(UTC)
    t0 = time.monotonic()
    items: list[Item] = []
    raised = False
    with collecting() as collector:
        try:
            items = await adapter.fetch(since)
            log.info("adapter %s -> %d items", adapter.name, len(items))
        except Exception as exc:  # defensive: fetch should already guard, double-safe.
            log.warning("adapter %s crashed (isolated): %s", adapter.name, exc)
            note_error(exc)
            raised = True
    run = SourceRun(
        source=adapter.name,
        started_at=started,
        duration_ms=int((time.monotonic() - t0) * 1000),
        status=status_for(items=len(items), errored=collector.count > 0, raised=raised),
        http_status=collector.http_status,
        error=collector.error,
        items_fetched=len(items),
    )
    return items, run


async def ingest_with_report(
    since: datetime, *, adapters: list[Adapter] | None = None
) -> tuple[list[Item], list[SourceRun]]:
    """Run all adapters concurrently; return de-duplicated Items and one SourceRun each.

    Exceptions are isolated per adapter, so one failing source never aborts the run.
    """
    chosen = adapters if adapters is not None else all_adapters()
    if not chosen:
        return [], []
    results = await asyncio.gather(*(_run_one(a, since) for a in chosen))

    seen: set[str] = set()
    combined: list[Item] = []
    for batch, _ in results:
        for item in batch:
            if item.id in seen:
                continue
            seen.add(item.id)
            combined.append(item)
    log.info("ingest_all: %d unique items from %d adapters", len(combined), len(chosen))
    return combined, [run for _, run in results]


async def ingest_all(
    since: datetime, *, adapters: list[Adapter] | None = None
) -> list[Item]:
    """`ingest_with_report` without the per-source runs."""
    items, _ = await ingest_with_report(since, adapters=adapters)
    return items


__all__ = ["all_adapters", "get_adapter", "ingest_all", "ingest_with_report"]

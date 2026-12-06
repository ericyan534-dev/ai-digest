"""Adapter registry — the one place that knows every source.

`all_adapters()` builds one adapter per enabled entry of the sources file.
`ingest_all()` runs them all concurrently, isolates per-adapter failures, and
returns a de-duplicated-by-id list of Items — never crashing the batch.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable
from datetime import UTC, datetime
from functools import lru_cache

from aidigest.ingest._health import SourceRun, collecting, note_error, status_for
from aidigest.ingest._util import log
from aidigest.ingest.arctic_shift import ArcticShiftAdapter
from aidigest.ingest.arxiv import CATEGORIES, ArxivAdapter
from aidigest.ingest.base import Adapter
from aidigest.ingest.config import SourceConfigError, SourceSpec, load_sources
from aidigest.ingest.github_releases import GithubReleasesAdapter
from aidigest.ingest.hf_papers import ADAPTER as HF_PAPERS
from aidigest.ingest.hf_trending import HfTrendingAdapter
from aidigest.ingest.hn import ADAPTER as HN
from aidigest.ingest.lobsters import LobstersAdapter
from aidigest.ingest.openreview import ADAPTER as OPENREVIEW
from aidigest.ingest.rss import RSSAdapter
from aidigest.ingest.sitemap import SitemapAdapter
from aidigest.models import Item


def _rss(spec: SourceSpec) -> Adapter:
    return RSSAdapter(
        name=spec.name,
        url=spec.params["url"],
        family=spec.family,
        discovery=spec.discovery,
    )


def _arxiv(spec: SourceSpec) -> Adapter:
    categories = tuple(spec.params.get("categories") or CATEGORIES)
    return ArxivAdapter(categories)


async def _stored_ids(ids: list[str]) -> set[str]:
    from aidigest.db.repo import get_repo
    from aidigest.obs.health_store import existing_item_ids

    return await existing_item_ids(await get_repo(), ids)


async def _store_items(items: list[Item]) -> None:
    from aidigest.db.repo import get_repo
    from aidigest.ingest.identity import with_identity

    await (await get_repo()).insert_missing_items([with_identity(it) for it in items])


def _sitemap(spec: SourceSpec) -> Adapter:
    return SitemapAdapter(
        name=spec.name,
        family=spec.family,
        sitemap_url=spec.params["url"],
        include=spec.params["include"],
        exclude=spec.params.get("exclude"),
        known_ids=_stored_ids,
        store_old=_store_items,
    )


def _github_releases(spec: SourceSpec) -> Adapter:
    return GithubReleasesAdapter(name=spec.name, repos=list(spec.params["repos"]))


def _hf_trending(spec: SourceSpec) -> Adapter:
    try:
        return HfTrendingAdapter(
            name=spec.name,
            kind=spec.params.get("kind", "model"),
            limit=int(spec.params.get("limit", 30)),
            family=spec.family,
        )
    except ValueError as exc:
        raise SourceConfigError(f"source {spec.name!r}: {exc}") from exc


def _lobsters(spec: SourceSpec) -> Adapter:
    return LobstersAdapter(name=spec.name, tags=list(spec.params["tags"]))


def _arctic_shift(spec: SourceSpec) -> Adapter:
    return ArcticShiftAdapter(
        name=spec.name,
        subreddits=list(spec.params["subreddits"]),
        min_age_hours=int(spec.params.get("min_age_hours", 36)),
        max_age_hours=int(spec.params.get("max_age_hours", 60)),
    )


# One builder per source kind; kinds without an entry here are not implemented yet.
KIND_BUILDERS: dict[str, Callable[[SourceSpec], Adapter]] = {
    "hn": lambda spec: HN,
    "arxiv": _arxiv,
    "openreview": lambda spec: OPENREVIEW,
    "hf_papers": lambda spec: HF_PAPERS,
    "rss": _rss,
    "sitemap": _sitemap,
    "github_releases": _github_releases,
    "hf_trending": _hf_trending,
    "lobsters": _lobsters,
    "arctic_shift": _arctic_shift,
}


def build_adapter(spec: SourceSpec) -> Adapter:
    """The adapter that fetches the source described by `spec`."""
    builder = KIND_BUILDERS.get(spec.kind)
    if builder is None:
        raise SourceConfigError(f"source {spec.name!r}: no adapter for kind {spec.kind!r}")
    return builder(spec)


@lru_cache(maxsize=1)
def all_adapters() -> list[Adapter]:
    """Every enabled source in the sources file, as an adapter."""
    return [build_adapter(spec) for spec in load_sources() if spec.enabled]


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
        status=status_for(
            items=len(items) + collector.known, errored=collector.count > 0, raised=raised
        ),
        http_status=collector.http_status,
        error=collector.error,
        items_fetched=len(items) + collector.known,
        detail=dict(collector.detail),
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


__all__ = ["KIND_BUILDERS", "all_adapters", "build_adapter", "get_adapter", "ingest_all", "ingest_with_report"]

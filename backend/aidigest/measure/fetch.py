"""Fetch reference newsletter issues (AINews, TLDR AI) for local scoring only."""

from __future__ import annotations

import asyncio
import logging
from datetime import UTC, date, datetime, time, timedelta

import httpx
import trafilatura

from aidigest.db.repo import Repo
from aidigest.ingest.base import make_async_client, with_retry
from aidigest.measure import store
from aidigest.measure.models import ReferenceIssue

log = logging.getLogger(__name__)

MIN_TEXT_CHARS = 500
_TLDR_PUBLISH_HOUR_UTC = 11
# Where AINews arrives in our own item pool: posts titled "[AINews] ..." on the
# Latent Space feed, and (before September 2026) every item from smol.ai.
AINEWS_FEED_SOURCE = "rss:latent-space"
AINEWS_LEGACY_SOURCE = "smol.ai"
AINEWS_TITLE_PREFIX = "[AINews]"
_AINEWS_SOURCES = (AINEWS_FEED_SOURCE, AINEWS_LEGACY_SOURCE)


def is_reference_post(source: str, title: str) -> bool:
    """True for an item that is a reference newsletter's own post (an AINews issue).

    Such items must never count as a pipeline candidate: a consensus event could
    otherwise match the very post it was extracted from.
    """
    if source == AINEWS_LEGACY_SOURCE:
        return True
    return source == AINEWS_FEED_SOURCE and title.lstrip().lower().startswith(
        AINEWS_TITLE_PREFIX.lower()
    )


class ReferenceFetchError(RuntimeError):
    """A reference issue could not be fetched or yielded too little text."""


def tldr_ai_url(d: date) -> str:
    return f"https://tldr.tech/ai/{d.isoformat()}"


async def fetch_issue_text(url: str) -> str:
    """Download ``url`` and extract its main text (links kept, comments dropped)."""

    async def _get() -> str:
        async with make_async_client() as client:
            resp = await client.get(url)
            resp.raise_for_status()
            return resp.text

    try:
        html = await with_retry(_get)
    except httpx.HTTPError as exc:
        raise ReferenceFetchError(f"fetch failed for {url}: {exc}") from exc
    text = trafilatura.extract(html, include_links=True, include_comments=False) or ""
    if len(text) < MIN_TEXT_CHARS:
        raise ReferenceFetchError(
            f"extracted only {len(text)} characters from {url} (need {MIN_TEXT_CHARS})"
        )
    return text


async def ainews_issue_refs(
    repo: Repo, *, since: datetime
) -> list[tuple[str, str, datetime]]:
    """(url, title, published_at) of AINews items stored since ``since``, oldest first."""
    async with repo.connection() as conn:
        cur = await conn.execute(
            "SELECT url, title, published_at FROM items "
            "WHERE title LIKE '[AINews]%%' AND source = ANY(%s) "
            "AND url IS NOT NULL AND published_at >= %s ORDER BY published_at",
            (list(_AINEWS_SOURCES), since),
        )
        return [(r[0], r[1], r[2]) for r in await cur.fetchall()]


def _issue_id(curator: str, published_at: datetime) -> str:
    return f"{curator}:{published_at.astimezone(UTC).date().isoformat()}"


async def backfill(
    repo: Repo,
    *,
    since: date,
    until: date,
    curators: tuple[str, ...] = ("ainews", "tldr_ai"),
    delay: float = 1.0,
) -> dict[str, int]:
    """Fetch and store issues published from ``since`` to ``until`` inclusive.

    Already-stored issues are skipped, ``delay`` seconds separate requests, and a
    failed fetch is counted and logged without stopping the run.
    """
    counts = {"stored": 0, "skipped_existing": 0, "failed": 0}
    # (issue id, curator, published_at, url, title) for everything in range
    wanted: list[tuple[str, str, datetime, str, str]] = []
    if "ainews" in curators:
        refs = await ainews_issue_refs(repo, since=datetime.combine(since, time.min, tzinfo=UTC))
        for url, title, published_at in refs:
            if published_at.astimezone(UTC).date() > until:
                continue
            wanted.append((_issue_id("ainews", published_at), "ainews", published_at, url, title))
    if "tldr_ai" in curators:
        d = since
        while d <= until:
            if d.weekday() < 5:
                stamp = datetime.combine(d, time(_TLDR_PUBLISH_HOUR_UTC), tzinfo=UTC)
                wanted.append(
                    (_issue_id("tldr_ai", stamp), "tldr_ai", stamp, tldr_ai_url(d),
                     f"TLDR AI {d.isoformat()}")
                )
            d += timedelta(days=1)

    seen: set[str] = set()
    requested = False
    for issue_id, curator, published_at, url, title in wanted:
        if issue_id in seen:
            continue
        seen.add(issue_id)
        if await store.get_issue(repo, issue_id) is not None:
            counts["skipped_existing"] += 1
            continue
        if requested:
            await asyncio.sleep(delay)
        requested = True
        try:
            text = await fetch_issue_text(url)
        except ReferenceFetchError as exc:
            log.warning("reference fetch failed for %s: %s", issue_id, exc)
            counts["failed"] += 1
            continue
        await store.save_issue(
            repo,
            ReferenceIssue(
                id=issue_id, curator=curator, published_at=published_at,  # type: ignore[arg-type]
                url=url, title=title, raw_text=text,
            ),
        )
        counts["stored"] += 1
    return counts

"""arXiv adapter — arXiv API (Atom), filtered to cs.CL / cs.LG / cs.AI by date.

Queries the public arXiv export API (HTTP GET, Atom XML) for the categories this
engine cares about, sorted by submission date, and keeps entries at-or-after
`since`. Parsed with feedparser (Atom). No key required.

The query is OAI-PMH-friendly in spirit: category-scoped + date-windowed so it
maps cleanly onto a future OAI-PMH `ListRecords` harvest if we switch transports.

API: https://export.arxiv.org/api/query
"""

from __future__ import annotations

import asyncio
from datetime import datetime
from typing import Any
from urllib.parse import urlencode

import feedparser
import httpx

from aidigest.ingest._feed import entry_author, entry_dt, entry_text, iter_recent_entries
from aidigest.ingest._health import note_error
from aidigest.ingest._util import after, log
from aidigest.ingest.base import make_async_client
from aidigest.models import Family, Item

CATEGORIES: tuple[str, ...] = ("cs.CL", "cs.LG", "cs.AI", "cs.MA", "cs.IR", "stat.ML")
_API = "https://export.arxiv.org/api/query"
PAGE_SIZE = 200
MAX_PAGES = 5
MAX_RANGE_PAGES = 15
MAX_ATTEMPTS = 3
# arXiv asks for no more than one request every three seconds.
PAUSE_SECONDS = 3.0


async def pause() -> None:
    """Wait between arXiv requests. Tests replace this."""
    await asyncio.sleep(PAUSE_SECONDS)


def _build_query(
    categories: tuple[str, ...] = CATEGORIES, *, start: int = 0, date_range: str | None = None
) -> str:
    cat_clause = "+OR+".join(f"cat:{c}" for c in categories)
    if date_range:
        cat_clause = f"({cat_clause})+AND+submittedDate:{date_range}"
    rest = urlencode(
        {
            "start": start,
            "max_results": PAGE_SIZE,
            "sortBy": "submittedDate",
            "sortOrder": "descending",
        }
    )
    # The '+OR+' joins must stay literal, so the query is built outside urlencode.
    return f"{_API}?search_query={cat_clause}&{rest}"


def _arxiv_categories(entry: Any) -> list[str]:
    tags = entry.get("tags") or []
    return [t.get("term") for t in tags if t.get("term")]


def _entry_to_item(entry: Any, published: datetime) -> Item | None:
    title = (entry.get("title") or "").replace("\n", " ").strip()
    if not title:
        return None
    # Prefer the canonical abstract page link; fall back to entry id.
    url = entry.get("link") or entry.get("id") or None
    abstract = entry_text(entry, max_len=6000)
    cats = _arxiv_categories(entry)
    arxiv_id = (entry.get("id") or "").rsplit("/", 1)[-1]
    return Item.create(
        source="arxiv",
        family=Family.ACADEMIA,
        title=title,
        url=url,
        author=entry_author(entry),
        published_at=published,
        raw_text=abstract,
        metrics={},
        raw={"arxiv_id": arxiv_id, "categories": cats},
    )


class ArxivAdapter:
    """Recent submissions in the configured categories from the arXiv Atom API."""

    name = "arxiv"
    family = Family.ACADEMIA

    def __init__(self, categories: tuple[str, ...] = CATEGORIES) -> None:
        self.categories = categories

    async def fetch(self, since: datetime) -> list[Item]:
        """Page newest-first until a page reaches back past `since` (or the page cap)."""
        items: list[Item] = []
        async with make_async_client() as client:
            for page in range(MAX_PAGES):
                if page:
                    await pause()
                url = _build_query(self.categories, start=page * PAGE_SIZE)
                parsed = await self._get_page(client, url)
                if parsed is None:
                    break
                entries = list(parsed.entries)
                items.extend(self._items(parsed, since))
                if len(entries) < PAGE_SIZE:
                    break
                dates = [d for d in (entry_dt(e) for e in entries) if d is not None]
                if dates and not after(min(dates), since):
                    break
        return items

    async def fetch_range(self, start: datetime, end: datetime) -> list[Item]:
        """Submissions with a submission time in [start, end), every page of them."""
        # The API's bounds are inclusive to the minute, so ask up to `end` itself and
        # drop what was submitted at or after it; the next window picks those up.
        date_range = f"[{start:%Y%m%d%H%M}+TO+{end:%Y%m%d%H%M}]"
        items: list[Item] = []
        full_pages = 0
        async with make_async_client() as client:
            for page in range(MAX_RANGE_PAGES):
                await pause()
                url = _build_query(
                    self.categories, start=page * PAGE_SIZE, date_range=date_range
                )
                parsed = await self._get_page(client, url)
                if parsed is None:
                    break
                items.extend(self._items(parsed, start, end))
                if len(parsed.entries) < PAGE_SIZE:
                    break
                full_pages += 1
        if full_pages == MAX_RANGE_PAGES:
            note_error(
                f"arxiv range {start:%Y-%m-%d %H:%M} truncated at {MAX_RANGE_PAGES * PAGE_SIZE} entries"
            )
        return items

    async def _get_text(self, client: httpx.AsyncClient, url: str) -> str:
        """The response text. Server errors and transport failures are retried, each
        retry a full pause after the last request; a rate limit (429) or any other
        client error is not retried and raises."""
        last: Exception | None = None
        for attempt in range(MAX_ATTEMPTS):
            if attempt:
                await pause()
            try:
                response = await client.get(url)
            except httpx.TransportError as exc:
                last = exc
                continue
            if response.status_code >= 500:
                last = httpx.HTTPStatusError(
                    f"server error {response.status_code}", request=response.request, response=response
                )
                continue
            response.raise_for_status()
            return response.text
        assert last is not None
        raise last

    async def _get_page(self, client: httpx.AsyncClient, url: str) -> Any | None:
        try:
            text = await self._get_text(client, url)
        except Exception as exc:
            log.warning("arxiv adapter failed to fetch: %s", exc)
            note_error(exc)
            return None
        parsed = feedparser.parse(text)
        if parsed.bozo and not parsed.entries:
            log.warning("arxiv feed parse error: %s", parsed.bozo_exception)
            note_error(f"arxiv feed parse error: {parsed.bozo_exception}")
            return None
        return parsed

    def _items(self, parsed: Any, since: datetime, until: datetime | None = None) -> list[Item]:
        items: list[Item] = []
        for entry, published in iter_recent_entries(parsed, since):
            if until is not None and published >= until:
                continue
            try:
                cats = set(_arxiv_categories(entry))
                if cats and not cats.intersection(self.categories):
                    continue
                item = _entry_to_item(entry, published)
                if item is not None:
                    items.append(item)
            except Exception as exc:
                log.warning("arxiv skipped a bad entry: %s", exc)
                note_error(exc)
        return items


ADAPTER = ArxivAdapter()

__all__ = ["ADAPTER", "ArxivAdapter", "CATEGORIES", "pause"]

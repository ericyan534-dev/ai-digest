"""Sitemap adapter: sources that publish no feed but do list their pages.

Reads a sitemap (and one level of sitemap index), keeps the URLs that match the
`include` pattern and were modified at or after `since`, and takes each page's
`<title>`. The article text is left for the full-text step.
"""

from __future__ import annotations

import asyncio
import html
import re
import xml.etree.ElementTree as ET
from collections.abc import Awaitable, Callable
from datetime import datetime

import httpx

from aidigest.ingest._health import note_error, note_known
from aidigest.ingest._util import after, log, parse_dt
from aidigest.ingest.base import fetch_text, make_async_client
from aidigest.models import Family, Item, content_hash

MAX_TITLES_PER_RUN = 15
MAX_TITLES_PER_BACKFILL = 300
TITLE_CONCURRENCY = 3
MAX_CHILD_SITEMAPS = 20
# What bot-protection pages call themselves; such a page is not the article.
_INTERSTITIAL = re.compile(r"^(just a moment|attention required|access denied)", re.IGNORECASE)
_TITLE = re.compile(r"<title[^>]*>(.*?)</title>", re.IGNORECASE | re.DOTALL)


def _parse(text: str, url: str) -> ET.Element | None:
    try:
        return ET.fromstring(text)
    except ET.ParseError as exc:
        note_error(f"{url}: expected a sitemap, got unparseable XML ({exc})")
        return None


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


class SitemapAdapter:
    def __init__(
        self,
        *,
        name: str,
        family: Family,
        sitemap_url: str,
        include: str,
        exclude: str | None = None,
        known_ids: Callable[[list[str]], Awaitable[set[str]]] | None = None,
    ) -> None:
        self.name = name
        self.family = family
        self.sitemap_url = sitemap_url
        self.include = re.compile(include)
        self.exclude = re.compile(exclude) if exclude else None
        # Which of these item ids are already stored; those pages are not fetched again.
        self.known_ids = known_ids

    async def _entries(
        self, client: httpx.AsyncClient, url: str, *, follow_index: bool
    ) -> list[tuple[str, datetime | None]]:
        """(loc, lastmod) pairs from the sitemap at `url`, following one index level."""
        try:
            root = _parse(await fetch_text(url, client=client), url)
        except Exception as exc:
            log.warning("sitemap %s failed: %s", url, exc)
            note_error(exc)
            return []
        if root is None:
            return []
        if _local(root.tag) == "sitemapindex":
            if not follow_index:
                return []
            children = [e.findtext("{*}loc") or "" for e in root.findall("{*}sitemap")]
            out: list[tuple[str, datetime | None]] = []
            for child in filter(None, children[:MAX_CHILD_SITEMAPS]):
                out.extend(await self._entries(client, child, follow_index=False))
            return out
        return [
            ((u.findtext("{*}loc") or "").strip(), parse_dt(u.findtext("{*}lastmod")))
            for u in root.findall("{*}url")
        ]

    async def _title(self, client: httpx.AsyncClient, url: str) -> str | None:
        try:
            page = await fetch_text(url, client=client)
        except Exception as exc:
            log.warning("sitemap page %s failed: %s", url, exc)
            note_error(exc)
            return None
        match = _TITLE.search(page)
        title = re.sub(r"\s+", " ", html.unescape(match.group(1))).strip() if match else ""
        if not title:
            note_error(f"{url}: page has no title")
            return None
        if _INTERSTITIAL.match(title):
            note_error(f"{url}: got an interstitial page ({title!r}), not the article")
            return None
        return title

    # One sitemap fetch covers any range.
    single_range = True

    async def fetch(self, since: datetime) -> list[Item]:
        return await self._collect(since, None, MAX_TITLES_PER_RUN, skip_known=True)

    async def fetch_range(self, start: datetime, end: datetime) -> list[Item]:
        """Pages last modified in [start, end)."""
        return await self._collect(start, end, MAX_TITLES_PER_BACKFILL, report_truncation=True)

    async def _collect(
        self,
        since: datetime,
        until: datetime | None,
        limit: int,
        *,
        skip_known: bool = False,
        report_truncation: bool = False,
    ) -> list[Item]:
        async with make_async_client() as client:
            entries = await self._entries(client, self.sitemap_url, follow_index=True)
            fresh = sorted(
                (
                    (loc, mod)
                    for loc, mod in entries
                    if mod is not None
                    and after(mod, since)
                    and (until is None or mod < until)
                    and self.include.search(loc)
                    and not (self.exclude and self.exclude.search(loc))
                ),
                key=lambda pair: pair[1],
                reverse=True,
            )
            if skip_known and self.known_ids is not None and fresh:
                ids = {content_hash(url=loc, text=""): loc for loc, _ in fresh}
                stored = await self.known_ids(list(ids))
                kept = [(loc, mod) for loc, mod in fresh if content_hash(url=loc, text="") not in stored]
                note_known(len(fresh) - len(kept))
                fresh = kept
            if report_truncation and len(fresh) > limit:
                note_error(f"{self.name}: {len(fresh)} pages in range, keeping the newest {limit}")
            fresh = fresh[:limit]
            gate = asyncio.Semaphore(TITLE_CONCURRENCY)

            async def title(loc: str) -> str | None:
                async with gate:
                    return await self._title(client, loc)

            titles = await asyncio.gather(*(title(loc) for loc, _ in fresh))
        return [
            Item.create(
                source=self.name,
                family=self.family,
                title=title,
                url=loc,
                published_at=mod,
            )
            for (loc, mod), title in zip(fresh, titles, strict=True)
            if title
        ]


__all__ = ["SitemapAdapter"]

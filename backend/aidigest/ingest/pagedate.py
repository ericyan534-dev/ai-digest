"""A web page's own publication date, as the page states it.

A sitemap's `lastmod` says when a page was last touched, not when it was
published, so adapters that list pages by sitemap read the date from the page.
Sources are tried from most to least explicit.
"""

from __future__ import annotations

import asyncio
import re
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from aidigest.ingest import fulltext
from aidigest.ingest._health import note_error
from aidigest.ingest._util import log, parse_dt

# A date outside this window is a typo or a placeholder, not a publication date.
EARLIEST = datetime(2015, 1, 1, tzinfo=UTC)
FUTURE_TOLERANCE = timedelta(hours=36)

_META_TAG = re.compile(r"<meta\b[^>]*>", re.IGNORECASE)
_META_PROPERTY = re.compile(r"""(?:property|name)\s*=\s*["']article:published_time["']""", re.IGNORECASE)
_META_CONTENT = re.compile(r"""content\s*=\s*["']([^"']+)["']""", re.IGNORECASE)
_LD_SCRIPT = re.compile(
    r"""<script\b[^>]*type\s*=\s*["']application/ld\+json["'][^>]*>(.*?)</script>""",
    re.IGNORECASE | re.DOTALL,
)
_DATE_PUBLISHED = re.compile(r'"datePublished"\s*:\s*"([^"]+)"')
_TIME_TAG = re.compile(r"""<time\b[^>]*?\bdatetime\s*=\s*["']([^"']+)["']""", re.IGNORECASE)
# Partial strings ("2026", "12") would be completed from today's date; require a full day.
_FULL_DATE = re.compile(r"^\s*\d{4}-\d{2}-\d{2}")


@dataclass(frozen=True)
class PageDate:
    date: datetime | None = None
    source: str | None = None  # meta | jsonld | time | extractor
    bad: bool = False  # the page stated a date, but an implausible one


def _meta(page: str) -> str | None:
    for tag in _META_TAG.findall(page):
        if _META_PROPERTY.search(tag) and (m := _META_CONTENT.search(tag)):
            return m.group(1)
    return None


def _json_ld(page: str) -> str | None:
    for block in _LD_SCRIPT.findall(page):
        if m := _DATE_PUBLISHED.search(block):
            return m.group(1)
    return None


async def _extractor(page: str) -> str | None:
    try:
        meta = await asyncio.to_thread(fulltext.trafilatura.extract_metadata, page)
    except Exception as exc:
        log.warning("date extraction failed: %s", exc)
        note_error(exc)
        return None
    return meta.date if meta is not None and meta.date else None


async def page_date(page: str, *, now: datetime) -> PageDate:
    """The page's stated publication date; `now` is the fetch time it is judged against."""
    candidates = [("meta", _meta(page)), ("jsonld", _json_ld(page))]
    if m := _TIME_TAG.search(page):
        candidates.append(("time", m.group(1)))
    candidates.append(("extractor", None))  # read lazily: it parses the whole page
    for source, raw in candidates:
        if source == "extractor":
            raw = await _extractor(page)
        if not raw or not _FULL_DATE.match(raw) or (parsed := parse_dt(raw)) is None:
            continue
        if parsed < EARLIEST or parsed > now + FUTURE_TOLERANCE:
            return PageDate(bad=True)
        return PageDate(parsed, source)
    return PageDate()


__all__ = ["PageDate", "page_date"]

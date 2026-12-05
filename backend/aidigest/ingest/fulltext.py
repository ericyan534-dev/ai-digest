"""Readable article text for an item's URL.

The feed snippet is rarely enough to write from, so for items that want it we
fetch the page ourselves and extract the article body. Every outcome is explicit:
`ok` with text, `skipped` when the URL is not an HTML page, `failed` when the
fetch or the extraction produced nothing usable.
"""

from __future__ import annotations

import asyncio
import ipaddress
import warnings
from dataclasses import dataclass
from typing import Literal
from urllib.parse import urlsplit

import httpx

# trafilatura probes for optional SOCKS support and urllib3 warns when it is absent.
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    import trafilatura

from aidigest.ingest._health import note_error
from aidigest.ingest._util import log
from aidigest.ingest.base import make_async_client
from aidigest.models import Item

TIMEOUT_SECONDS = 10.0
MAX_BYTES = 2_000_000
MIN_CHARS = 400
MAX_CHARS = 40_000
ENOUGH_RAW_TEXT_CHARS = 3_000

_HTML_TYPES = frozenset({"text/html", "application/xhtml+xml"})
# The abstract is the text for papers.
_NO_FULL_TEXT_SOURCES = frozenset({"arxiv", "hf_papers"})
# Pages that are not articles: discussion threads, video, social posts, code hosting.
_NO_FULL_TEXT_HOSTS = (
    "news.ycombinator.com",
    "youtube.com",
    "youtu.be",
    "x.com",
    "twitter.com",
    "github.com",
    "reddit.com",
    "redd.it",
)


@dataclass(frozen=True)
class FullText:
    status: Literal["ok", "skipped", "failed"]
    text: str = ""


def wants_full_text(item: Item) -> bool:
    """Whether fetching the page could add anything to what the item already has."""
    if item.source in _NO_FULL_TEXT_SOURCES or not item.url:
        return False
    if len(item.raw_text) >= ENOUGH_RAW_TEXT_CHARS:
        return False
    parts = urlsplit(item.url)
    host = (parts.hostname or "").removeprefix("www.")
    if any(host == h or host.endswith(f".{h}") for h in _NO_FULL_TEXT_HOSTS):
        return False
    return not parts.path.lower().endswith(".pdf")


def is_private_host(host: str) -> bool:
    """True for hosts that name this machine or a non-public network."""
    host = host.strip("[]").rstrip(".").lower()
    if host == "localhost" or host.endswith((".localhost", ".local", ".internal")):
        return True
    try:
        return not ipaddress.ip_address(host).is_global
    except ValueError:
        return False


async def _read_html(url: str, client: httpx.AsyncClient) -> bytes | None:
    """The page body (at most MAX_BYTES), or None when it is not HTML."""
    async with client.stream("GET", url, timeout=TIMEOUT_SECONDS) as response:
        response.raise_for_status()
        content_type = response.headers.get("content-type", "").split(";")[0].strip().lower()
        if content_type not in _HTML_TYPES:
            return None
        body = bytearray()
        async for chunk in response.aiter_bytes():
            body += chunk
            if len(body) >= MAX_BYTES:
                del body[MAX_BYTES:]
                break
        return bytes(body)


async def fetch_full_text(url: str, *, client: httpx.AsyncClient | None = None) -> FullText:
    """Fetch `url` and extract its article text. Never raises; failures are noted."""
    try:
        if is_private_host(urlsplit(url).hostname or ""):
            return FullText("skipped")
    except ValueError as exc:
        note_error(exc)
        return FullText("failed")
    owned = client is None
    http = client or make_async_client()
    try:
        # Fetching and extracting share one time limit, so a pathological page cannot
        # hold the run: when it expires the item fails and its slots are released.
        async with asyncio.timeout(TIMEOUT_SECONDS):
            html = await _read_html(url, http)
            if html is None:
                return FullText("skipped")
            text = await asyncio.to_thread(
                trafilatura.extract, html, include_comments=False, include_links=True
            )
    except Exception as exc:
        log.warning("full text failed for %s: %s", url, exc)
        note_error(exc)
        return FullText("failed")
    finally:
        if owned:
            await http.aclose()
    if not text or len(text) < MIN_CHARS:
        return FullText("failed")
    return FullText("ok", text[:MAX_CHARS])


__all__ = ["FullText", "fetch_full_text", "wants_full_text"]

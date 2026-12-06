"""Curated headline feeds: entries that point at the articles they are about.

A feed such as Techmeme's carries a headline, the publisher and an excerpt, and
links to the original article. The item that matters is that article, so its URL
(not the feed's own permalink) identifies the item, and the same article arriving
through another source is recognisably the same.
"""

from __future__ import annotations

import html
import re
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlsplit

from aidigest.ingest._util import html_to_text
from aidigest.ingest.identity import canonical_url

_LINK = re.compile(r"""<a\b[^>]*?\bhref\s*=\s*["']([^"']+)["']""", re.IGNORECASE)
_HEADLINE_LINK = re.compile(
    r"""<b\b[^>]*>\s*<a\b[^>]*?\bhref\s*=\s*["']([^"']+)["']""", re.IGNORECASE
)
_PUBLISHER = re.compile(r"<a\b[^>]*>([^<]{1,80})</a>\s*:", re.IGNORECASE)


@dataclass(frozen=True)
class DiscoveredEntry:
    url: str  # the original article, canonicalised
    title: str
    text: str
    publisher: str | None


_MEDIA = re.compile(r"\.(?:jpe?g|png|gif|webp|svg|avif|bmp|ico|mp4|mov|webm|mp3)$", re.IGNORECASE)
# Links that are not the article: the poster's social page, or a redirector that hides it.
_NOT_ARTICLE_HOSTS = frozenset(
    {
        "x.com", "twitter.com", "facebook.com", "linkedin.com", "instagram.com", "threads.net",
        "bsky.app", "t.co", "bit.ly", "ow.ly", "lnkd.in", "buff.ly", "tinyurl.com", "goo.gl",
        "dlvr.it", "fb.me",
    }
)


def _host(url: str) -> str:
    try:
        return (urlsplit(url).hostname or "").removeprefix("www.")
    except ValueError:
        return ""


def _on(host: str, domain: str) -> bool:
    return host == domain or host.endswith(f".{domain}")


def _usable(url: str, feed_host: str) -> bool:
    """Whether `url` can be the article: an http(s) page on another site, with a real
    path, that is not an image, a social page or a redirector."""
    try:
        parts = urlsplit(url)
    except ValueError:
        return False
    host = (parts.hostname or "").removeprefix("www.")
    return (
        parts.scheme.lower() in ("http", "https")
        and bool(host)
        and not _on(host, feed_host)
        and not any(_on(host, h) for h in _NOT_ARTICLE_HOSTS)
        and bool(parts.path.strip("/"))
        and not _MEDIA.search(parts.path)
    )


def _article_url(markup: str, feed_url: str) -> str | None:
    """The article link: the headline's, else the first usable link."""
    feed_host = _host(feed_url)
    headline = [html.unescape(u) for u in _HEADLINE_LINK.findall(markup)]
    others = [html.unescape(u) for u in _LINK.findall(markup)]
    for url in [*headline, *others]:
        if _usable(url, feed_host):
            try:
                return canonical_url(url)
            except ValueError:
                continue
    return None


def read_entry(entry: Any, feed_url: str) -> DiscoveredEntry | None:
    """The entry as the article it points at, or None when no article link is found."""
    content = entry.get("content")
    markup = (
        content[0].get("value", "")
        if content and isinstance(content, list)
        else entry.get("summary") or entry.get("description") or ""
    )
    url = _article_url(markup, feed_url)
    if url is None:
        return None
    publisher_match = _PUBLISHER.search(markup)
    publisher = publisher_match.group(1).strip() if publisher_match else None
    title = (entry.get("title") or "").strip()
    if publisher and title.endswith(f"({publisher})"):
        title = title[: -len(publisher) - 2].rstrip()
    text = html_to_text(markup)
    if publisher:
        text = re.sub(rf"^\s*{re.escape(publisher)}\s*:\s*", "", text)
    return DiscoveredEntry(url=url, title=title, text=text.strip(), publisher=publisher)


__all__ = ["DiscoveredEntry", "read_entry"]

"""Generic RSS/Atom adapter (lab blogs + top newsletters).

One `RSSAdapter` instance per `kind: rss` entry in the sources file. Lab blogs
are `Family.INDUSTRY`; curator newsletters are `Family.META`.

`name` is the entry's name, used verbatim as the item source. Robust to missing
dates/fields and network errors.
"""

from __future__ import annotations

from datetime import datetime

from aidigest.ingest._feed import (
    entry_author,
    entry_text,
    fetch_feed,
    iter_recent_entries,
)
from aidigest.ingest._health import note_error
from aidigest.ingest._util import log
from aidigest.ingest.discovery import read_entry
from aidigest.models import Family, Item


class RSSAdapter:
    """Adapter over a single RSS/Atom feed."""

    def __init__(
        self, *, name: str, url: str, family: Family, discovery: bool = False
    ) -> None:
        self.name = name
        self.url = url
        self.family = family
        # A discovery feed points at articles; each entry becomes the article itself.
        self.discovery = discovery

    async def fetch(self, since: datetime) -> list[Item]:
        """Return AI feed entries published at-or-after `since`. Never raises."""
        try:
            parsed = await fetch_feed(self.url)
        except Exception as exc:
            log.warning("rss adapter %s failed to fetch %s: %s", self.name, self.url, exc)
            note_error(exc)
            return []

        items: list[Item] = []
        for entry, published in iter_recent_entries(parsed, since):
            try:
                title = (entry.get("title") or "").strip()
                if not title:
                    continue
                url = entry.get("link") or None
                body = entry_text(entry)
                raw: dict[str, str | None] = {"feed": self.url}
                if self.discovery:
                    found = read_entry(entry, self.url)
                    if found is None:
                        note_error(f"{self.name}: no article link in entry {url}")
                    else:
                        title, body = found.title or title, found.text
                        raw = {"feed": self.url, "via": url, "publisher": found.publisher}
                        url = found.url
                items.append(
                    Item.create(
                        source=self.name,
                        family=self.family,
                        title=title,
                        url=url,
                        author=entry_author(entry),
                        published_at=published,
                        raw_text=body,
                        raw=raw,
                    )
                )
            except Exception as exc:
                log.warning("rss adapter %s skipped a bad entry: %s", self.name, exc)
                note_error(exc)
        return items


# A single default instance so the module satisfies the "export ADAPTER" rule.
# Real fan-out over many feeds happens in the registry, from the sources file.
ADAPTER = RSSAdapter(
    name="rss:default",
    url="https://news.smol.ai/rss.xml",
    family=Family.META,
)

__all__ = ["ADAPTER", "RSSAdapter"]

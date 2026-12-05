"""Hacker News adapter (Algolia API) — AI-relevant stories + Show HN.

Uses the free, no-auth HN Search API (Algolia). Three paginated queries: stories
with >=100 points since `since`, stories with >=20 points from the last day, and
Show HN with >=20 points since `since`. All results (Show HN included) are filtered
to AI-relevant titles and mapped to community Items carrying upvotes/comments metrics.
A failing page keeps the pages already fetched and is noted as a source error.

API docs: https://hn.algolia.com/api  (search_by_date + numericFilters).
No key required; each request retries with backoff.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

from aidigest.ingest._health import note_error
from aidigest.ingest._util import after, is_ai_relevant, log, parse_dt
from aidigest.ingest.base import make_async_client, with_retry
from aidigest.models import Family, Item

_ALGOLIA = "https://hn.algolia.com/api/v1/search_by_date"
_HITS_PER_PAGE = 100
# Per-query limits. The recent-story query only looks at the last day, so modest-
# scoring fresh posts are caught without paging through weeks of them.
_BIG_STORY_POINTS = 100
_BIG_STORY_PAGES = 5
_RECENT_STORY_POINTS = 20
_RECENT_STORY_WINDOW = timedelta(hours=24)
_RECENT_STORY_PAGES = 3
_SHOW_HN_POINTS = 20
_SHOW_HN_PAGES = 2
_BACKFILL_POINTS = 50
_BACKFILL_PAGES = 10


async def _query(
    client: Any,
    *,
    tags: str,
    since_ts: int,
    min_points: int,
    max_pages: int,
    until_ts: int | None = None,
) -> list[dict]:
    """Hits for one query, following Algolia's `page` until a page is short.

    If a page fails, the hits from earlier pages are kept and the failure is noted.
    """
    hits: list[dict] = []
    for page in range(max_pages):
        params: dict[str, str | int] = {
            "tags": tags,
            "hitsPerPage": _HITS_PER_PAGE,
            "page": page,
            "numericFilters": f"created_at_i>{since_ts},points>={min_points}"
            + (f",created_at_i<{until_ts}" if until_ts is not None else ""),
        }

        async def _do(params: dict[str, str | int] = params) -> list[dict]:
            resp = await client.get(_ALGOLIA, params=params)
            resp.raise_for_status()
            data = resp.json()
            return list(data.get("hits", []))

        try:
            batch = await with_retry(_do)
        except Exception as exc:
            log.warning("hn query %s page %d failed: %s", tags, page, exc)
            note_error(exc)
            break
        hits.extend(batch)
        if len(batch) < _HITS_PER_PAGE:
            break
    return hits


def _hit_to_item(hit: dict, *, family: Family) -> Item | None:
    title = (hit.get("title") or hit.get("story_title") or "").strip()
    if not title:
        return None
    object_id = hit.get("objectID")
    story_url = hit.get("url")
    hn_url = f"https://news.ycombinator.com/item?id={object_id}" if object_id else None
    url = story_url or hn_url
    published = parse_dt(hit.get("created_at_i")) or parse_dt(hit.get("created_at"))
    metrics = {
        "upvotes": int(hit.get("points") or 0),
        "comments": int(hit.get("num_comments") or 0),
    }
    body = (hit.get("story_text") or hit.get("comment_text") or "").strip()
    return Item.create(
        source="hn",
        family=family,
        title=title,
        url=url,
        author=hit.get("author"),
        published_at=published,
        raw_text=body,
        metrics=metrics,
        raw={"hn_id": object_id, "hn_url": hn_url},
    )


class HackerNewsAdapter:
    """AI-relevant HN stories (front page by points) + all Show HN posts."""

    name = "hn"
    family = Family.COMMUNITY

    async def fetch(self, since: datetime) -> list[Item]:
        since_ts = int(since.timestamp())
        recent_ts = int((datetime.now(UTC) - _RECENT_STORY_WINDOW).timestamp())
        try:
            async with make_async_client() as client:
                big = await _query(
                    client,
                    tags="story",
                    since_ts=since_ts,
                    min_points=_BIG_STORY_POINTS,
                    max_pages=_BIG_STORY_PAGES,
                )
                recent = await _query(
                    client,
                    tags="story",
                    since_ts=recent_ts,
                    min_points=_RECENT_STORY_POINTS,
                    max_pages=_RECENT_STORY_PAGES,
                )
                show = await _query(
                    client,
                    tags="show_hn",
                    since_ts=since_ts,
                    min_points=_SHOW_HN_POINTS,
                    max_pages=_SHOW_HN_PAGES,
                )
        except Exception as exc:
            log.warning("hn adapter failed: %s", exc)
            note_error(exc)
            return []

        return self._to_items([*big, *recent, *show], since)

    def _to_items(self, hits: list[dict], since: datetime) -> list[Item]:
        seen: set[str] = set()
        items: list[Item] = []
        for hit in hits:
            try:
                oid = str(hit.get("objectID") or "")
                if oid and oid in seen:
                    continue
                seen.add(oid)
                title = hit.get("title") or hit.get("story_title") or ""
                if not is_ai_relevant(title, hit.get("url")):
                    continue
                item = _hit_to_item(hit, family=self.family)
                if item is None:
                    continue
                if not after(item.published_at, since):
                    continue
                items.append(item)
            except Exception as exc:
                log.warning("hn adapter skipped a bad hit: %s", exc)
                note_error(exc)
        return items

    async def fetch_range(self, start: datetime, end: datetime) -> list[Item]:
        """AI-relevant stories with at least 50 points created in [start, end)."""
        async with make_async_client() as client:
            hits = await _query(
                client,
                tags="story",
                since_ts=int(start.timestamp()) - 1,
                until_ts=int(end.timestamp()),
                min_points=_BACKFILL_POINTS,
                max_pages=_BACKFILL_PAGES,
            )
        if len(hits) >= _BACKFILL_PAGES * _HITS_PER_PAGE:
            note_error(f"hn range {start:%Y-%m-%d} truncated at {len(hits)} stories")
        return self._to_items(hits, start)


ADAPTER = HackerNewsAdapter()

__all__ = ["ADAPTER", "HackerNewsAdapter"]

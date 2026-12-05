"""Arctic Shift archive of Reddit posts, read when their scores have settled.

Reddit's own listings are not available to us, so posts come from a third-party
archive. Only posts in an age band (old enough for the score to be final, young
enough to be news) with a meaningful score are kept. The archive is unlicensed:
the source is marked non-public in the sources file.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

import httpx

from aidigest.ingest._health import note_error
from aidigest.ingest._util import after, log, parse_dt
from aidigest.ingest.base import make_async_client
from aidigest.models import Family, Item

API = "https://arctic-shift.photon-reddit.com/api/posts/search"
MIN_SCORE = 50
_REMOVED = {"[removed]", "[deleted]"}


class ArcticShiftAdapter:
    family = Family.COMMUNITY

    def __init__(
        self,
        *,
        name: str,
        subreddits: list[str],
        min_age_hours: int = 36,
        max_age_hours: int = 60,
    ) -> None:
        self.name = name
        self.subreddits = subreddits
        self.min_age = timedelta(hours=min_age_hours)
        self.max_age = timedelta(hours=max_age_hours)

    async def fetch(self, since: datetime) -> list[Item]:
        now = datetime.now(UTC)
        window = {
            "after": (now - self.max_age).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "before": (now - self.min_age).strftime("%Y-%m-%dT%H:%M:%SZ"),
        }
        items: list[Item] = []
        async with make_async_client() as client:
            for sub in self.subreddits:
                posts = await self._posts(client, sub, window)
                if posts is None:  # rate limited: stop, keep what we have
                    break
                items.extend(self._items(posts, sub, since))
        return items

    async def _posts(
        self, client: httpx.AsyncClient, sub: str, window: dict[str, str]
    ) -> list[dict[str, Any]] | None:
        params = {"subreddit": sub, **window, "limit": "100", "sort": "desc"}
        try:
            response = await client.get(API, params=params)
            if response.status_code == 429:
                reset = response.headers.get("X-RateLimit-Reset", "unknown")
                note_error(f"arctic shift rate limited (reset {reset})", http_status=429)
                return None
            response.raise_for_status()
            data = response.json().get("data")
        except Exception as exc:
            log.warning("arctic shift r/%s failed: %s", sub, exc)
            note_error(exc)
            return []
        if not isinstance(data, list):
            note_error(f"arctic shift r/{sub}: no data list in response")
            return []
        return data

    def _items(self, posts: list[dict[str, Any]], sub: str, since: datetime) -> list[Item]:
        out: list[Item] = []
        for post in posts:
            try:
                score = int(post.get("score") or 0)
                created = parse_dt(post.get("created_utc"))
                title = (post.get("title") or "").strip()
                if score < MIN_SCORE or not title or not after(created, since):
                    continue
                permalink = post.get("permalink") or ""
                thread = f"https://www.reddit.com{permalink}" if permalink else None
                url = post.get("url") or thread
                if url and "reddit.com/" in url:
                    url = thread or url
                body = (post.get("selftext") or "").strip()
                out.append(
                    Item.create(
                        source=self.name,
                        family=self.family,
                        title=title,
                        url=url,
                        author=post.get("author"),
                        published_at=created,
                        raw_text="" if body in _REMOVED else body,
                        metrics={"upvotes": score, "comments": int(post.get("num_comments") or 0)},
                        raw={
                            "subreddit": post.get("subreddit") or sub,
                            "reddit_id": post.get("id"),
                            "permalink": thread,
                        },
                    )
                )
            except Exception as exc:
                log.warning("arctic shift skipped a bad post: %s", exc)
                note_error(exc)
        return out


__all__ = ["ArcticShiftAdapter"]

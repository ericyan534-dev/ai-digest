"""Lobsters: a small, technical community; tags select the AI-related stories."""

from __future__ import annotations

from datetime import datetime

from aidigest.ingest._health import note_error
from aidigest.ingest._http import get_json
from aidigest.ingest._util import after, log, parse_dt
from aidigest.ingest.base import make_async_client
from aidigest.models import Family, Item


class LobstersAdapter:
    family = Family.COMMUNITY

    def __init__(self, *, name: str, tags: list[str]) -> None:
        self.name = name
        self.tags = tags

    async def fetch(self, since: datetime) -> list[Item]:
        url = f"https://lobste.rs/t/{','.join(self.tags)}.json"
        try:
            async with make_async_client() as client:
                data = await get_json(url, client=client)
        except Exception as exc:
            log.warning("lobsters failed: %s", exc)
            note_error(exc)
            return []
        if data is None:
            return []
        if not isinstance(data, list):
            note_error("lobsters returned a non-list payload")
            return []
        items: list[Item] = []
        for story in data:
            try:
                created = parse_dt(story.get("created_at"))
                title = (story.get("title") or "").strip()
                comments_url = story.get("comments_url") or story.get("short_id_url")
                if not title or not after(created, since):
                    continue
                submitter = story.get("submitter_user")
                if isinstance(submitter, dict):
                    submitter = submitter.get("username")
                items.append(
                    Item.create(
                        source=self.name,
                        family=self.family,
                        title=title,
                        url=story.get("url") or comments_url,
                        author=submitter or None,
                        published_at=created,
                        raw_text=(story.get("description_plain") or "").strip(),
                        metrics={
                            "upvotes": int(story.get("score") or 0),
                            "comments": int(story.get("comment_count") or 0),
                        },
                        raw={
                            "lobsters_id": story.get("short_id"),
                            "comments_url": comments_url,
                            "tags": story.get("tags") or [],
                        },
                    )
                )
            except Exception as exc:
                log.warning("lobsters skipped a bad story: %s", exc)
                note_error(exc)
        return items


__all__ = ["LobstersAdapter"]

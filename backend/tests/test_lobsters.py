"""Lobsters, with synthetic payloads."""

from __future__ import annotations

from datetime import UTC, datetime

from pytest_httpx import HTTPXMock

from aidigest.ingest._health import collecting
from aidigest.ingest.lobsters import LobstersAdapter
from aidigest.models import Family

SINCE = datetime(2026, 12, 1, tzinfo=UTC)
URL = "https://lobste.rs/t/ai,ml.json"


def _story(sid: str, created: str, **extra: object) -> dict:
    return {
        "short_id": sid, "created_at": created, "title": f"Story {sid}",
        "url": f"https://example.com/{sid}", "score": 12, "comment_count": 3,
        "description_plain": "", "submitter_user": "alice", "tags": ["ai"],
        "comments_url": f"https://lobste.rs/s/{sid}/story", **extra,
    }


async def test_maps_stories_and_filters_by_since(httpx_mock: HTTPXMock) -> None:
    httpx_mock.add_response(
        url=URL,
        json=[
            _story("new111", "2026-12-03T13:45:25.633-06:00"),
            _story("old222", "2026-01-03T13:45:25.633-06:00"),
        ],
    )
    [item] = await LobstersAdapter(name="lobsters:ai", tags=["ai", "ml"]).fetch(SINCE)
    assert item.title == "Story new111" and item.url == "https://example.com/new111"
    assert item.metrics == {"upvotes": 12, "comments": 3}
    assert item.family == Family.COMMUNITY and item.author == "alice"
    assert item.published_at == datetime(2026, 12, 3, 19, 45, 25, 633000, tzinfo=UTC)
    assert item.raw["comments_url"].endswith("/story")


async def test_text_post_uses_the_discussion_url(httpx_mock: HTTPXMock) -> None:
    httpx_mock.add_response(
        url=URL,
        json=[_story("txt333", "2026-12-03T00:00:00Z", url="", description_plain="Ask: how?")],
    )
    [item] = await LobstersAdapter(name="n", tags=["ai", "ml"]).fetch(SINCE)
    assert item.url == "https://lobste.rs/s/txt333/story" and item.raw_text == "Ask: how?"


async def test_html_instead_of_json_gives_nothing_and_notes_an_error(httpx_mock: HTTPXMock) -> None:
    httpx_mock.add_response(url=URL, text="<html><body>Cloudflare</body></html>")
    with collecting() as seen:
        assert await LobstersAdapter(name="n", tags=["ai", "ml"]).fetch(SINCE) == []
    assert seen.count == 1

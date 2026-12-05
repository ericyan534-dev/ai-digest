"""Arctic Shift archive adapter, with synthetic payloads and no network."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from urllib.parse import parse_qs

from pytest_httpx import HTTPXMock

from aidigest.ingest._health import collecting
from aidigest.ingest.arctic_shift import ArcticShiftAdapter
from aidigest.models import Family

SINCE = datetime(2020, 1, 1, tzinfo=UTC)


def _post(pid: str, score: int, **extra: object) -> dict:
    created = (datetime.now(UTC) - timedelta(hours=40)).timestamp()
    return {
        "id": pid, "title": f"Post {pid}", "selftext": "", "url": f"https://example.com/{pid}",
        "permalink": f"/r/LocalLLaMA/comments/{pid}/post/", "author": "bob",
        "created_utc": created, "score": score, "num_comments": 7, "subreddit": "LocalLLaMA", **extra,
    }


async def test_keeps_posts_with_a_final_score_and_maps_fields(httpx_mock: HTTPXMock) -> None:
    httpx_mock.add_response(json={"data": [_post("a1", 300), _post("b2", 49), _post("c3", 50)]})
    items = await ArcticShiftAdapter(name="reddit:archive", subreddits=["LocalLLaMA"]).fetch(SINCE)
    assert [i.raw["reddit_id"] for i in items] == ["a1", "c3"]
    first = items[0]
    assert first.metrics == {"upvotes": 300, "comments": 7}
    assert first.family == Family.COMMUNITY and first.source == "reddit:archive"
    assert first.url == "https://example.com/a1" and first.author == "bob"
    assert first.raw["permalink"] == "https://www.reddit.com/r/LocalLLaMA/comments/a1/post/"


async def test_self_post_uses_the_thread_url_and_removed_text_is_dropped(
    httpx_mock: HTTPXMock,
) -> None:
    permalink = "/r/LocalLLaMA/comments/s9/self/"
    httpx_mock.add_response(
        json={"data": [_post("s9", 80, url=f"https://www.reddit.com{permalink}", permalink=permalink, selftext="[removed]")]}
    )
    [item] = await ArcticShiftAdapter(name="r", subreddits=["LocalLLaMA"]).fetch(SINCE)
    assert item.url == f"https://www.reddit.com{permalink}" and item.raw_text == ""


async def test_request_covers_the_age_band_for_each_subreddit(httpx_mock: HTTPXMock) -> None:
    httpx_mock.add_response(json={"data": []})
    httpx_mock.add_response(json={"data": []})
    await ArcticShiftAdapter(name="r", subreddits=["A", "B"], min_age_hours=36, max_age_hours=60).fetch(SINCE)
    first, second = httpx_mock.get_requests()
    q = parse_qs(first.url.query.decode())
    assert q["subreddit"] == ["A"] and q["limit"] == ["100"] and q["sort"] == ["desc"]
    after = datetime.fromisoformat(q["after"][0].replace("Z", "+00:00"))
    before = datetime.fromisoformat(q["before"][0].replace("Z", "+00:00"))
    assert timedelta(hours=23, minutes=59) < before - after < timedelta(hours=24, minutes=1)
    assert timedelta(hours=35, minutes=59) < datetime.now(UTC) - before < timedelta(hours=36, minutes=1)
    assert parse_qs(second.url.query.decode())["subreddit"] == ["B"]


async def test_rate_limit_notes_an_error_and_returns_what_it_has(httpx_mock: HTTPXMock) -> None:
    httpx_mock.add_response(json={"data": [_post("a1", 300)]})
    httpx_mock.add_response(status_code=429, headers={"X-RateLimit-Reset": "1700000000"})
    with collecting() as seen:
        items = await ArcticShiftAdapter(name="r", subreddits=["A", "B", "C"]).fetch(SINCE)
    assert [i.raw["reddit_id"] for i in items] == ["a1"]
    assert seen.http_status == 429 and "1700000000" in (seen.error or "")
    assert len(httpx_mock.get_requests()) == 2  # stopped; C was never asked


async def test_html_error_page_gives_nothing_and_notes_an_error(httpx_mock: HTTPXMock) -> None:
    httpx_mock.add_response(text="<html><body>Bad gateway</body></html>")
    with collecting() as seen:
        assert await ArcticShiftAdapter(name="r", subreddits=["A"]).fetch(SINCE) == []
    assert seen.count == 1

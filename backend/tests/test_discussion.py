"""Hacker News discussion: the comment tree flattened to the top of the conversation."""

from __future__ import annotations

import httpx

from aidigest.ingest.discussion import fetch_hn_discussion


def _comment(author: str, text: str | None, points: int = 3, children: list | None = None) -> dict:
    return {"author": author, "text": text, "points": points, "children": children or []}


TREE = {
    "id": 1,
    "children": [
        _comment("a", "<p>First &amp; <i>best</i></p>", 9, [_comment("c", "reply to a", 2, [_comment("d", "deep", 1)])]),
        _comment("b", "Second", 5),
        _comment("e", None),  # deleted
        _comment("f", "Fourth", 1),
    ],
}


def _client(payload: dict) -> httpx.AsyncClient:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/v1/items/42"
        return httpx.Response(200, json=payload)

    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


async def test_flattens_breadth_first_with_html_stripped() -> None:
    async with _client(TREE) as c:
        total, comments = await fetch_hn_discussion("42", client=c)
    assert total == 5  # a, c, d, b, f; the deleted comment is not counted
    assert [(x["author"], x["depth"]) for x in comments] == [("a", 0), ("b", 0), ("f", 0), ("c", 1)]
    assert comments[0] == {"author": "a", "text": "First & best", "points": 9, "depth": 0}


async def test_limit_and_comment_length_are_bounded() -> None:
    tree = {"children": [_comment(f"u{i}", "w" * 3000) for i in range(30)]}
    async with _client(tree) as c:
        total, comments = await fetch_hn_discussion("42", limit=12, client=c)
    assert total == 30 and len(comments) == 12
    assert all(len(x["text"]) <= 1200 for x in comments)


async def test_http_failure_raises() -> None:
    client = httpx.AsyncClient(transport=httpx.MockTransport(lambda r: httpx.Response(404)))
    async with client as c:
        try:
            await fetch_hn_discussion("42", client=c)
        except httpx.HTTPStatusError:
            return
    raise AssertionError("expected an HTTP error")


async def test_top_level_comments_are_ranked_by_points_when_present() -> None:
    tree = {"children": [_comment("low", "low", 1), _comment("high", "high", 50), _comment("mid", "mid", 7)]}
    async with _client(tree) as c:
        _, comments = await fetch_hn_discussion("42", client=c)
    assert [x["author"] for x in comments] == ["high", "mid", "low"]


async def test_given_order_is_kept_when_comments_carry_no_points() -> None:
    tree = {"children": [_comment(n, n, None) for n in ("first", "second", "third")]}  # type: ignore[arg-type]
    async with _client(tree) as c:
        _, comments = await fetch_hn_discussion("42", client=c)
    assert [x["author"] for x in comments] == ["first", "second", "third"]


async def test_entities_are_decoded_once() -> None:
    tree = {"children": [_comment("a", "<p>a &amp;lt; b and 1 &lt; 2</p>", 1)]}
    async with _client(tree) as c:
        _, comments = await fetch_hn_discussion("42", client=c)
    assert comments[0]["text"] == "a &lt; b and 1 < 2"

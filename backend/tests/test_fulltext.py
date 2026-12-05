"""Full-text fetching: transport limits, extraction, and which items want it."""

from __future__ import annotations

from collections.abc import AsyncIterator

import httpx
import pytest

from aidigest.ingest._health import collecting
from aidigest.ingest.fulltext import FullText, fetch_full_text, is_private_host, wants_full_text
from aidigest.models import Family, Item


def _page(paragraphs: int = 30) -> bytes:
    body = "".join(
        f"<p>Paragraph {i} explains how the new system trains, evaluates and ships a model "
        f"to many users, with enough sentences to look like an article body.</p>"
        for i in range(paragraphs)
    )
    return f"<html><head><title>T</title></head><body><article>{body}</article></body></html>".encode()


def _client(handler: httpx.MockTransport) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=handler)


async def test_long_article_gives_text() -> None:
    transport = httpx.MockTransport(
        lambda r: httpx.Response(200, content=_page(), headers={"content-type": "text/html; charset=utf-8"})
    )
    async with _client(transport) as c:
        ft = await fetch_full_text("https://example.com/a", client=c)
    assert ft.status == "ok"
    assert "Paragraph 3 explains" in ft.text


async def test_text_is_cut_to_forty_thousand_characters() -> None:
    transport = httpx.MockTransport(
        lambda r: httpx.Response(200, content=_page(600), headers={"content-type": "text/html"})
    )
    async with _client(transport) as c:
        ft = await fetch_full_text("https://example.com/a", client=c)
    assert ft.status == "ok" and len(ft.text) == 40_000


async def test_pdf_is_skipped() -> None:
    transport = httpx.MockTransport(
        lambda r: httpx.Response(200, content=b"%PDF-1.7", headers={"content-type": "application/pdf"})
    )
    async with _client(transport) as c:
        assert await fetch_full_text("https://example.com/a", client=c) == FullText("skipped")


async def test_thin_page_is_failed() -> None:
    transport = httpx.MockTransport(
        lambda r: httpx.Response(
            200, content=b"<html><body><p>Too short.</p></body></html>", headers={"content-type": "text/html"}
        )
    )
    async with _client(transport) as c:
        assert (await fetch_full_text("https://example.com/a", client=c)).status == "failed"


async def test_body_is_not_read_past_two_megabytes() -> None:
    sent = 0
    chunk = _page(1) + b"x" * 60_000

    async def stream() -> AsyncIterator[bytes]:
        nonlocal sent
        yield _page()  # the article comes first, so extraction still succeeds
        sent += len(_page())
        while sent < 3_000_000:
            sent += len(chunk)
            yield chunk

    class _Stream(httpx.AsyncByteStream):
        async def __aiter__(self) -> AsyncIterator[bytes]:
            async for part in stream():
                yield part

    transport = httpx.MockTransport(
        lambda r: httpx.Response(200, stream=_Stream(), headers={"content-type": "text/html"})
    )
    async with _client(transport) as c:
        ft = await fetch_full_text("https://example.com/a", client=c)
    assert ft.status == "ok"
    assert sent < 2_000_000 + 2 * len(chunk)  # stopped reading shortly after the cap


async def test_timeout_is_failed_and_noted() -> None:
    def boom(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("slow", request=request)

    async with _client(httpx.MockTransport(boom)) as c:
        with collecting() as seen:
            ft = await fetch_full_text("https://example.com/a", client=c)
    assert ft.status == "failed"
    assert seen.count == 1 and "slow" in (seen.error or "")


async def test_http_error_is_failed_and_noted() -> None:
    transport = httpx.MockTransport(lambda r: httpx.Response(503))
    async with _client(transport) as c:
        with collecting() as seen:
            ft = await fetch_full_text("https://example.com/a", client=c)
    assert ft.status == "failed" and seen.http_status == 503


def _item(source: str = "rss:x", url: str | None = "https://example.com/a", raw_text: str = "") -> Item:
    return Item.create(source=source, family=Family.INDUSTRY, title="t", url=url, raw_text=raw_text)


@pytest.mark.parametrize(
    ("item", "expected"),
    [
        (_item(), True),
        (_item(source="arxiv", url="https://arxiv.org/abs/2406.01234"), False),
        (_item(source="hf_papers", url="https://huggingface.co/papers/2406.01234"), False),
        (_item(url="https://news.ycombinator.com/item?id=1"), False),
        (_item(url="https://www.youtube.com/watch?v=1"), False),
        (_item(url="https://youtu.be/1"), False),
        (_item(url="https://x.com/a/status/1"), False),
        (_item(url="https://twitter.com/a/status/1"), False),
        (_item(url="https://github.com/a/b"), False),
        (_item(url="https://www.reddit.com/r/x/comments/1/t/"), False),
        (_item(url="https://old.reddit.com/r/x/comments/1/t/"), False),
        (_item(url="https://redd.it/abc"), False),
        (_item(source="reddit:archive", url="https://example.com/x"), True),
        (_item(url="https://example.com/paper.pdf"), False),
        (_item(url=None), False),
        (_item(raw_text="y" * 3000), False),
        (_item(raw_text="y" * 2999), True),
    ],
)
def test_wants_full_text(item: Item, expected: bool) -> None:
    assert wants_full_text(item) is expected


@pytest.mark.parametrize(
    "host",
    ["localhost", "app.localhost", "printer.local", "db.internal", "127.0.0.1", "10.0.0.5",
     "192.168.1.1", "172.16.0.9", "169.254.169.254", "0.0.0.0", "::1", "[fd00::1]", "100.64.0.1"],
)
def test_private_and_local_hosts_are_recognised(host: str) -> None:
    assert is_private_host(host)


@pytest.mark.parametrize("host", ["example.com", "8.8.8.8", "www.localhost-news.com", "internal.example.org"])
def test_public_hosts_are_not_private(host: str) -> None:
    assert not is_private_host(host)


@pytest.mark.parametrize(
    "url", ["http://localhost:8000/a", "http://169.254.169.254/latest", "http://10.1.2.3/x", "http://nas.local/a"]
)
async def test_private_urls_are_skipped_without_a_request(url: str) -> None:
    def refuse(request: httpx.Request) -> httpx.Response:
        raise AssertionError("no request may be made")

    async with _client(httpx.MockTransport(refuse)) as c:
        assert await fetch_full_text(url, client=c) == FullText("skipped")


async def test_slow_extraction_fails_within_the_time_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    import time

    import aidigest.ingest.fulltext as fulltext

    def slow_extract(*args: object, **kwargs: object) -> str:
        time.sleep(0.4)
        return "x" * 1000

    monkeypatch.setattr(fulltext.trafilatura, "extract", slow_extract)
    monkeypatch.setattr(fulltext, "TIMEOUT_SECONDS", 0.05)
    transport = httpx.MockTransport(
        lambda r: httpx.Response(200, content=_page(), headers={"content-type": "text/html"})
    )
    started = time.monotonic()
    async with _client(transport) as c:
        with collecting() as seen:
            ft = await fetch_full_text("https://example.com/a", client=c)
    assert ft.status == "failed" and seen.count == 1
    assert time.monotonic() - started < 0.3

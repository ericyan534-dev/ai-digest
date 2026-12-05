"""Sitemap adapter, with synthetic sitemaps and pages."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest
from pytest_httpx import HTTPXMock

from aidigest.ingest._health import collecting
from aidigest.ingest.sitemap import MAX_TITLES_PER_RUN, SitemapAdapter
from aidigest.models import Family

SINCE = datetime(2026, 12, 1, tzinfo=UTC)
INCLUDE = r"^https://example\.com/(news|research)/[^/]+$"
retrying = pytest.mark.httpx_mock(
    assert_all_requests_were_expected=False,
    assert_all_responses_were_requested=False,
    can_send_already_matched_responses=True,
)


def _urlset(*rows: tuple[str, str | None]) -> str:
    body = "".join(
        f"<url><loc>{loc}</loc>" + (f"<lastmod>{mod}</lastmod>" if mod else "") + "</url>"
        for loc, mod in rows
    )
    return f'<?xml version="1.0"?><urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">{body}</urlset>'


def _adapter(exclude: str | None = None) -> SitemapAdapter:
    return SitemapAdapter(
        name="sitemap:example",
        family=Family.INDUSTRY,
        sitemap_url="https://example.com/sitemap.xml",
        include=INCLUDE,
        exclude=exclude,
    )


def _page(title: str) -> str:
    return f"<html><head><title>\n  {title} &amp; more\n</title></head><body></body></html>"


async def test_maps_matching_recent_urls_and_takes_the_page_title(httpx_mock: HTTPXMock) -> None:
    httpx_mock.add_response(
        url="https://example.com/sitemap.xml",
        text=_urlset(
            ("https://example.com/news/launch", "2026-12-03T10:00:00.000Z"),
            ("https://example.com/news/old", "2026-01-01T00:00:00Z"),  # before since
            ("https://example.com/careers/job", "2026-12-03T10:00:00Z"),  # not included
            ("https://example.com/news/no-date", None),
            ("https://example.com/news/deep/er", "2026-12-03T10:00:00Z"),  # pattern needs one segment
        ),
    )
    httpx_mock.add_response(url="https://example.com/news/launch", text=_page("Big launch"))
    [item] = await _adapter().fetch(SINCE)
    assert item.title == "Big launch & more"
    assert item.url == "https://example.com/news/launch"
    assert item.source == "sitemap:example" and item.family == Family.INDUSTRY
    assert item.raw_text == "" and item.published_at == datetime(2026, 12, 3, 10, tzinfo=UTC)


async def test_exclude_pattern_removes_urls(httpx_mock: HTTPXMock) -> None:
    httpx_mock.add_response(
        url="https://example.com/sitemap.xml",
        text=_urlset(
            ("https://example.com/news/keep", "2026-12-03T00:00:00Z"),
            ("https://example.com/news/skip-me", "2026-12-03T00:00:00Z"),
        ),
    )
    httpx_mock.add_response(url="https://example.com/news/keep", text=_page("Keep"))
    items = await _adapter(exclude="skip").fetch(SINCE)
    assert [i.url for i in items] == ["https://example.com/news/keep"]


async def test_follows_one_level_of_sitemap_index(httpx_mock: HTTPXMock) -> None:
    index = (
        '<sitemapindex xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">'
        "<sitemap><loc>https://example.com/s1.xml</loc></sitemap>"
        "<sitemap><loc>https://example.com/s2.xml</loc></sitemap></sitemapindex>"
    )
    httpx_mock.add_response(url="https://example.com/sitemap.xml", text=index)
    httpx_mock.add_response(
        url="https://example.com/s1.xml",
        text=_urlset(("https://example.com/news/a", "2026-12-03T00:00:00Z")),
    )
    httpx_mock.add_response(
        url="https://example.com/s2.xml",
        text=_urlset(("https://example.com/research/b", "2026-12-04T00:00:00Z")),
    )
    httpx_mock.add_response(url="https://example.com/news/a", text=_page("A"))
    httpx_mock.add_response(url="https://example.com/research/b", text=_page("B"))
    items = await _adapter().fetch(SINCE)
    assert [i.title for i in items] == ["B & more", "A & more"]  # newest first


@retrying
async def test_fetches_at_most_fifteen_titles(httpx_mock: HTTPXMock) -> None:
    rows = [(f"https://example.com/news/p{i:02d}", f"2026-12-03T10:{i:02d}:00Z") for i in range(30)]
    httpx_mock.add_response(url="https://example.com/sitemap.xml", text=_urlset(*rows))
    httpx_mock.add_response(text=_page("T"))
    items = await _adapter().fetch(SINCE)
    page_requests = [r for r in httpx_mock.get_requests() if r.url.path != "/sitemap.xml"]
    assert len(page_requests) == len(items) == MAX_TITLES_PER_RUN == 15
    assert {i.url for i in items} == {r[0] for r in rows[-15:]}  # the newest fifteen


async def test_html_error_page_instead_of_xml_gives_nothing_and_notes_an_error(
    httpx_mock: HTTPXMock,
) -> None:
    httpx_mock.add_response(
        url="https://example.com/sitemap.xml", text="<!DOCTYPE html><html><body>Blocked<br></body>"
    )
    with collecting() as seen:
        assert await _adapter().fetch(SINCE) == []
    assert seen.count == 1


@retrying
async def test_title_failure_skips_that_page_and_notes_an_error(httpx_mock: HTTPXMock) -> None:
    httpx_mock.add_response(
        url="https://example.com/sitemap.xml",
        text=_urlset(
            ("https://example.com/news/ok", "2026-12-03T00:00:00Z"),
            ("https://example.com/news/gone", "2026-12-03T00:00:01Z"),
        ),
    )
    httpx_mock.add_response(url="https://example.com/news/ok", text=_page("OK"))
    httpx_mock.add_response(url="https://example.com/news/gone", status_code=404)
    with collecting() as seen:
        items = await _adapter().fetch(SINCE)
    assert [i.title for i in items] == ["OK & more"]
    assert seen.count >= 1 and seen.http_status == 404


@retrying
async def test_titles_are_fetched_at_most_three_at_a_time(httpx_mock: HTTPXMock) -> None:
    import asyncio

    import httpx

    rows = [(f"https://example.com/news/p{i:02d}", f"2026-12-03T10:{i:02d}:00Z") for i in range(9)]
    in_flight = peak = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal in_flight, peak
        if request.url.path == "/sitemap.xml":
            return httpx.Response(200, text=_urlset(*rows))
        in_flight += 1
        peak = max(peak, in_flight)
        await asyncio.sleep(0.02)
        in_flight -= 1
        return httpx.Response(200, text=_page("T"))

    httpx_mock.add_callback(handler)
    assert len(await _adapter().fetch(SINCE)) == 9
    assert peak == 3


@retrying
async def test_pages_already_stored_are_not_fetched_and_do_not_use_the_budget(
    httpx_mock: HTTPXMock,
) -> None:
    from aidigest.models import content_hash

    rows = [(f"https://example.com/news/p{i:02d}", f"2026-12-03T10:{i:02d}:00Z") for i in range(20)]
    stored = {content_hash(url=loc, text="") for loc, _ in rows[-5:]}  # the five newest

    async def known(ids: list[str]) -> set[str]:
        return stored & set(ids)

    adapter = SitemapAdapter(
        name="s", family=Family.INDUSTRY, sitemap_url="https://example.com/sitemap.xml",
        include=INCLUDE, known_ids=known,
    )
    httpx_mock.add_response(url="https://example.com/sitemap.xml", text=_urlset(*rows))
    httpx_mock.add_response(text=_page("T"))
    items = await adapter.fetch(SINCE)
    assert {i.url for i in items} == {r[0] for r in rows[-20:-5]}  # fifteen new ones
    fetched = {str(r.url) for r in httpx_mock.get_requests() if r.url.path != "/sitemap.xml"}
    assert fetched.isdisjoint(loc for loc, _ in rows[-5:])


@pytest.mark.parametrize("title", ["Just a moment...", "Attention Required! | Cloudflare", "Access denied", ""])
async def test_interstitial_or_empty_titles_are_skipped_with_an_error(
    httpx_mock: HTTPXMock, title: str
) -> None:
    httpx_mock.add_response(
        url="https://example.com/sitemap.xml",
        text=_urlset(("https://example.com/news/a", "2026-12-03T00:00:00Z")),
    )
    httpx_mock.add_response(url="https://example.com/news/a", text=f"<html><title>{title}</title></html>")
    with collecting() as seen:
        assert await _adapter().fetch(SINCE) == []
    assert seen.count == 1


@retrying
async def test_a_run_where_every_page_is_already_stored_reports_ok_with_nothing_new(
    httpx_mock: HTTPXMock,
) -> None:
    from aidigest.ingest.registry import ingest_with_report
    from aidigest.models import content_hash

    rows = [(f"https://example.com/news/p{i}", "2026-12-03T10:00:00Z") for i in range(3)]
    stored = {content_hash(url=loc, text="") for loc, _ in rows}

    async def known(ids: list[str]) -> set[str]:
        return stored & set(ids)

    adapter = SitemapAdapter(
        name="sitemap:example", family=Family.INDUSTRY, sitemap_url="https://example.com/sitemap.xml",
        include=INCLUDE, known_ids=known,
    )
    httpx_mock.add_response(url="https://example.com/sitemap.xml", text=_urlset(*rows))
    items, runs = await ingest_with_report(SINCE, adapters=[adapter])
    assert items == []
    assert (runs[0].status, runs[0].items_fetched, runs[0].items_new) == ("ok", 3, 0)
    assert [r.url.path for r in httpx_mock.get_requests()] == ["/sitemap.xml"]  # no title fetched

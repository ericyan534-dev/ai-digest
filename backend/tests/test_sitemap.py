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


def _dated_page(published: str | None, how: str = "meta", title: str = "Dated") -> str:
    if published is None:
        return f"<html><head><title>{title}</title></head></html>"
    head = {
        "meta": f'<meta property="article:published_time" content="{published}"/>',
        "jsonld": f'<script type="application/ld+json">{{"datePublished":"{published}"}}</script>',
        "time": "",
    }[how]
    body = f'<time datetime="{published}">d</time>' if how == "time" else ""
    return f"<html><head><title>{title}</title>{head}</head><body>{body}</body></html>"


@pytest.mark.parametrize("how", ["meta", "jsonld", "time"])
async def test_items_are_dated_by_the_page_not_the_sitemap(httpx_mock: HTTPXMock, how: str) -> None:
    httpx_mock.add_response(
        url="https://example.com/sitemap.xml",
        text=_urlset(("https://example.com/news/a", "2026-12-04T00:00:00Z")),
    )
    httpx_mock.add_response(
        url="https://example.com/news/a", text=_dated_page("2026-12-02T00:00:00.000Z", how)
    )
    [item] = await _adapter().fetch(SINCE)
    assert item.published_at == datetime(2026, 12, 2, tzinfo=UTC)
    assert item.raw == {"lastmod": "2026-12-04T00:00:00+00:00", "date_source": how}


async def test_an_old_page_with_a_fresh_lastmod_is_skipped_and_counted(
    httpx_mock: HTTPXMock,
) -> None:
    from aidigest.ingest.registry import ingest_with_report

    httpx_mock.add_response(
        url="https://example.com/sitemap.xml",
        text=_urlset(
            ("https://example.com/news/old", "2026-12-04T00:00:00Z"),
            ("https://example.com/news/new", "2026-12-03T00:00:00Z"),
        ),
    )
    httpx_mock.add_response(url="https://example.com/news/old", text=_dated_page("2023-05-11T00:00:00Z", title="Old"))
    httpx_mock.add_response(url="https://example.com/news/new", text=_dated_page("2026-12-02T00:00:00Z", title="New"))
    items, runs = await ingest_with_report(SINCE, adapters=[_adapter()])
    assert [i.title for i in items] == ["New"]
    assert runs[0].detail == {"old_pages_skipped": 1}
    assert runs[0].items_fetched == 2 and runs[0].status == "ok"


async def test_a_run_with_only_old_pages_is_ok_not_empty(httpx_mock: HTTPXMock) -> None:
    from aidigest.ingest.registry import ingest_with_report

    httpx_mock.add_response(
        url="https://example.com/sitemap.xml",
        text=_urlset(("https://example.com/news/old", "2026-12-04T00:00:00Z")),
    )
    httpx_mock.add_response(url="https://example.com/news/old", text=_dated_page("2023-05-11T00:00:00Z"))
    items, runs = await ingest_with_report(SINCE, adapters=[_adapter()])
    assert items == [] and runs[0].status == "ok" and runs[0].items_new == 0


async def test_a_page_with_no_date_keeps_its_lastmod(httpx_mock: HTTPXMock) -> None:
    httpx_mock.add_response(
        url="https://example.com/sitemap.xml",
        text=_urlset(("https://example.com/news/a", "2026-12-04T09:00:00Z")),
    )
    httpx_mock.add_response(url="https://example.com/news/a", text=_dated_page(None))
    [item] = await _adapter().fetch(SINCE)
    assert item.published_at == datetime(2026, 12, 4, 9, tzinfo=UTC)
    assert item.raw["date_source"] == "lastmod"


async def test_an_undated_page_whose_lastmod_is_out_of_range_is_not_returned(
    httpx_mock: HTTPXMock,
) -> None:
    httpx_mock.add_response(
        url="https://example.com/sitemap.xml",
        text=_urlset(("https://example.com/news/a", "2026-12-04T09:00:00Z")),
    )
    httpx_mock.add_response(url="https://example.com/news/a", text=_dated_page(None))
    start, end = datetime(2026, 12, 1, tzinfo=UTC), datetime(2026, 12, 3, tzinfo=UTC)
    assert await _adapter().fetch_range(start, end) == []


async def test_range_uses_the_page_date_even_when_the_page_was_modified_after_the_range(
    httpx_mock: HTTPXMock,
) -> None:
    httpx_mock.add_response(
        url="https://example.com/sitemap.xml",
        text=_urlset(
            ("https://example.com/news/a", "2026-12-09T09:00:00Z"),  # touched long after
            ("https://example.com/news/b", "2026-12-09T08:00:00Z"),  # published long ago
        ),
    )
    httpx_mock.add_response(url="https://example.com/news/a", text=_dated_page("2026-12-02T00:00:00Z", title="A"))
    httpx_mock.add_response(url="https://example.com/news/b", text=_dated_page("2024-01-01T00:00:00Z", title="B"))
    start, end = datetime(2026, 12, 1, tzinfo=UTC), datetime(2026, 12, 3, tzinfo=UTC)
    assert [i.title for i in await _adapter().fetch_range(start, end)] == ["A"]


@retrying
async def test_an_old_page_is_remembered_so_the_next_run_does_not_fetch_it(
    httpx_mock: HTTPXMock,
) -> None:
    from aidigest.ingest.registry import ingest_with_report

    stored: list = []

    async def known(ids: list[str]) -> set[str]:
        return {it.id for it in stored} & set(ids)

    async def store(items: list) -> None:
        stored.extend(items)

    adapter = SitemapAdapter(
        name="sitemap:example", family=Family.INDUSTRY, sitemap_url="https://example.com/sitemap.xml",
        include=INCLUDE, known_ids=known, store_old=store,
    )
    httpx_mock.add_response(
        url="https://example.com/sitemap.xml",
        text=_urlset(("https://example.com/news/old", "2026-12-04T00:00:00Z")),
    )
    httpx_mock.add_response(
        url="https://example.com/news/old", text=_dated_page("2023-05-11T00:00:00Z", title="Old")
    )
    items, runs = await ingest_with_report(SINCE, adapters=[adapter])
    assert items == []  # not handed back as news
    assert [(i.title, i.published_at.year, i.raw["old_page"]) for i in stored] == [("Old", 2023, True)]
    assert runs[0].detail == {"old_pages_skipped": 1} and runs[0].items_new == 0

    httpx_mock.reset()
    httpx_mock.add_response(
        url="https://example.com/sitemap.xml",
        text=_urlset(("https://example.com/news/old", "2026-12-04T00:00:00Z")),
    )
    _, runs = await ingest_with_report(SINCE, adapters=[adapter])
    assert [r.url.path for r in httpx_mock.get_requests()] == ["/sitemap.xml"]  # page not refetched
    assert (runs[0].status, runs[0].items_fetched) == ("ok", 1)


@pytest.mark.parametrize("stated", ["2099-05-01T00:00:00Z", "0001-01-01T00:00:00Z"])
async def test_an_absurd_page_date_falls_back_to_lastmod_and_is_counted(
    httpx_mock: HTTPXMock, stated: str
) -> None:
    from aidigest.ingest.registry import ingest_with_report

    httpx_mock.add_response(
        url="https://example.com/sitemap.xml",
        text=_urlset(("https://example.com/news/a", "2026-12-04T09:00:00Z")),
    )
    httpx_mock.add_response(url="https://example.com/news/a", text=_dated_page(stated))
    items, runs = await ingest_with_report(SINCE, adapters=[_adapter()])
    [item] = items
    assert item.published_at == datetime(2026, 12, 4, 9, tzinfo=UTC)
    assert item.raw["date_source"] == "lastmod"
    assert runs[0].detail == {"bad_dates": 1}


@retrying
async def test_the_range_path_drops_pages_after_the_range_and_stores_only_earlier_ones(
    httpx_mock: HTTPXMock,
) -> None:
    stored: list = []

    async def store(items: list) -> None:
        stored.extend(items)

    adapter = SitemapAdapter(
        name="s", family=Family.INDUSTRY, sitemap_url="https://example.com/sitemap.xml",
        include=INCLUDE, store_old=store,
    )
    httpx_mock.add_response(
        url="https://example.com/sitemap.xml",
        text=_urlset(
            ("https://example.com/news/inside", "2026-12-09T00:00:00Z"),
            ("https://example.com/news/after", "2026-12-09T00:00:01Z"),
            ("https://example.com/news/before", "2026-12-09T00:00:02Z"),
            ("https://example.com/news/undated-late", "2026-12-09T00:00:03Z"),
        ),
    )
    for name, when in (("inside", "2026-12-02"), ("after", "2026-12-07"), ("before", "2025-06-01")):
        httpx_mock.add_response(
            url=f"https://example.com/news/{name}", text=_dated_page(f"{when}T00:00:00Z", title=name)
        )
    httpx_mock.add_response(url="https://example.com/news/undated-late", text=_dated_page(None))
    start, end = datetime(2026, 12, 1, tzinfo=UTC), datetime(2026, 12, 4, tzinfo=UTC)
    items = await adapter.fetch_range(start, end)
    assert [i.title for i in items] == ["inside"]
    assert [i.title for i in stored] == ["before"]
    assert stored[0].fetched_at == stored[0].published_at  # not mistaken for something fetched now

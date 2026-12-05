"""A page's own publication date, from each place it can be stated."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest

from aidigest.ingest._health import collecting
from aidigest.ingest.pagedate import PageDate, page_date

NOW = datetime(2026, 12, 5, 12, 0, tzinfo=UTC)


def _html(head: str = "", body: str = "") -> str:
    return f"<html><head><title>T</title>{head}</head><body>{body}</body></html>"


async def test_meta_property_wins_over_everything() -> None:
    page = _html(
        head=(
            '<meta property="article:modified_time" content="2026-11-30T00:00:00.000Z"/>'
            '<meta property="article:published_time" content="2023-05-11T00:00:00.000Z"/>'
            '<script type="application/ld+json">{"datePublished":"2024-01-01T00:00:00Z"}</script>'
        ),
        body='<time datetime="2025-01-01">x</time>',
    )
    assert await page_date(page, now=NOW) == PageDate(datetime(2023, 5, 11, tzinfo=UTC), "meta")


async def test_meta_with_content_before_property() -> None:
    page = _html(head='<meta content="2022-02-02T00:00:00Z" property="article:published_time">')
    assert await page_date(page, now=NOW) == PageDate(datetime(2022, 2, 2, tzinfo=UTC), "meta")


async def test_json_ld_is_second() -> None:
    page = _html(
        head='<script type="application/ld+json">{"@type":"Article","datePublished":"2024-10-22T00:00:00.000Z","dateModified":"2026-10-13T00:00:00Z"}</script>',
        body='<time datetime="2025-01-01">x</time>',
    )
    assert await page_date(page, now=NOW) == PageDate(datetime(2024, 10, 22, tzinfo=UTC), "jsonld")


async def test_time_element_is_third_including_the_camel_case_attribute() -> None:
    assert await page_date(
        _html(body='<header><time dateTime="2026-10-14">Oct 14</time></header>'), now=NOW
    ) == PageDate(datetime(2026, 10, 14, tzinfo=UTC), "time")


async def test_extractor_is_the_last_resort() -> None:
    page = _html(head='<meta name="date" content="2021-03-04"/>')
    assert await page_date(page, now=NOW) == PageDate(datetime(2021, 3, 4, tzinfo=UTC), "extractor")


@pytest.mark.parametrize("page", [_html(), _html(head='<meta property="article:published_time" content="soon"/>')])
async def test_no_discoverable_date(page: str) -> None:
    assert await page_date(page, now=NOW) == PageDate()


@pytest.mark.parametrize(
    "stated",
    ["2099-01-01T00:00:00Z", "0001-01-01T00:00:00Z", "2014-12-31T23:59:59Z", "2026-12-07T00:30:00Z"],
)
async def test_implausible_dates_are_rejected(stated: str) -> None:
    page = _html(head=f'<meta property="article:published_time" content="{stated}"/>')
    assert await page_date(page, now=NOW) == PageDate(bad=True)


async def test_the_edges_of_the_plausible_window_are_accepted() -> None:
    low = _html(head='<meta property="article:published_time" content="2015-01-01T00:00:00Z"/>')
    high = _html(head='<meta property="article:published_time" content="2026-12-06T23:59:00Z"/>')
    assert (await page_date(low, now=NOW)).date == datetime(2015, 1, 1, tzinfo=UTC)
    assert (await page_date(high, now=NOW)).date == datetime(2026, 12, 6, 23, 59, tzinfo=UTC)


async def test_a_date_only_value_is_midnight_utc() -> None:
    page = _html(head='<meta property="article:published_time" content="2026-10-14"/>')
    assert await page_date(page, now=NOW) == PageDate(datetime(2026, 10, 14, tzinfo=UTC), "meta")


async def test_an_offset_is_converted_to_utc() -> None:
    page = _html(head='<meta property="article:published_time" content="2026-10-14T08:00:00+09:00"/>')
    assert (await page_date(page, now=NOW)).date == datetime(2026, 10, 13, 23, 0, tzinfo=UTC)


@pytest.fixture
def no_extractor(monkeypatch: pytest.MonkeyPatch) -> None:
    """Leave the last-resort extractor out, which re-reads the page's own tags."""
    from aidigest.ingest import fulltext

    monkeypatch.setattr(fulltext.trafilatura, "extract_metadata", lambda page: None)


@pytest.mark.parametrize("stated", ["2026", "12", "October"])
@pytest.mark.usefixtures("no_extractor")
async def test_a_partial_date_is_not_completed_from_today(stated: str) -> None:
    page = _html(head=f'<meta property="article:published_time" content="{stated}"/>')
    assert await page_date(page, now=NOW) == PageDate()


@pytest.mark.usefixtures("no_extractor")
async def test_json_ld_is_read_only_from_ld_json_scripts() -> None:
    page = _html(
        head='<script type="application/json">{"related":{"datePublished":"2020-01-01T00:00:00Z"}}</script>'
    )
    assert await page_date(page, now=NOW) == PageDate()


async def test_an_extractor_failure_is_noted(monkeypatch: pytest.MonkeyPatch) -> None:
    from aidigest.ingest import fulltext

    def boom(page: str) -> None:
        raise RuntimeError("parser broke")

    monkeypatch.setattr(fulltext.trafilatura, "extract_metadata", boom)
    with collecting() as seen:
        assert await page_date(_html(), now=NOW) == PageDate()
    assert seen.count == 1 and "parser broke" in (seen.error or "")

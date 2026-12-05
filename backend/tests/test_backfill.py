"""Backfill: each adapter's date-range fetch, and the driver over a real database."""

from __future__ import annotations

from datetime import UTC, date, datetime
from urllib.parse import unquote_plus

import httpx
import pytest
from pytest_httpx import HTTPXMock

from aidigest.db.repo import Repo
from aidigest.ingest.arxiv import ADAPTER as ARXIV
from aidigest.ingest.backfill import RangeAdapter, backfill
from aidigest.ingest.github_releases import GithubReleasesAdapter
from aidigest.ingest.hf_papers import ADAPTER as HF_PAPERS
from aidigest.ingest.hn import ADAPTER as HN
from aidigest.ingest.sitemap import SitemapAdapter
from aidigest.models import Family, Item

START = datetime(2026, 12, 2, tzinfo=UTC)
END = datetime(2026, 12, 3, tzinfo=UTC)
reusable = pytest.mark.httpx_mock(
    assert_all_requests_were_expected=False,
    assert_all_responses_were_requested=False,
    can_send_already_matched_responses=True,
)


@pytest.fixture
def arxiv_pauses(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    calls: list[int] = []

    async def _pause() -> None:
        calls.append(1)

    monkeypatch.setattr("aidigest.ingest.arxiv.pause", _pause)
    return calls


# ------------------------------------------------------------------ fetch_range


def _hit(oid: int, created: str, points: int = 120, title: str = "New LLM release") -> dict:
    return {
        "objectID": str(oid), "title": title, "url": f"https://example.com/{oid}",
        "points": points, "num_comments": 5, "created_at": created, "author": "a",
        "created_at_i": int(datetime.fromisoformat(created.replace("Z", "+00:00")).timestamp()),
    }


async def test_hn_range_queries_the_bounds_and_keeps_ai_stories(httpx_mock: HTTPXMock) -> None:
    httpx_mock.add_response(
        json={"hits": [_hit(1, "2026-12-02T10:00:00Z"), _hit(2, "2026-12-02T11:00:00Z", title="Gardening tips")]}
    )
    items = await HN.fetch_range(START, END)
    assert [i.raw["hn_id"] for i in items] == ["1"]
    assert items[0].metrics["upvotes"] == 120
    filters = httpx_mock.get_requests()[0].url.params["numericFilters"]
    assert filters == f"created_at_i>{int(START.timestamp()) - 1},points>=50,created_at_i<{int(END.timestamp())}"
    assert httpx_mock.get_requests()[0].url.params["tags"] == "story"


@reusable
async def test_hn_range_follows_pages_until_a_short_one(httpx_mock: HTTPXMock) -> None:
    full = [_hit(n, "2026-12-02T10:00:00Z") for n in range(100)]
    httpx_mock.add_response(json={"hits": full})
    httpx_mock.add_response(json={"hits": [_hit(500, "2026-12-02T12:00:00Z")]})
    items = await HN.fetch_range(START, END)
    assert len(httpx_mock.get_requests()) == 2 and len(items) == 101


async def test_hf_papers_range_asks_for_each_day(httpx_mock: HTTPXMock) -> None:
    def day(arxiv_id: str, when: str) -> list[dict]:
        return [{"paper": {"id": arxiv_id, "title": f"Paper {arxiv_id}", "summary": "s", "upvotes": 9,
                           "submittedOnDailyAt": when}}]

    httpx_mock.add_response(url="https://huggingface.co/api/daily_papers?date=2026-12-02&limit=100", json=day("2612.00001", "2026-12-02T01:00:00Z"))
    httpx_mock.add_response(url="https://huggingface.co/api/daily_papers?date=2026-12-03&limit=100", json=day("2612.00002", "2026-12-03T01:00:00Z"))
    items = await HF_PAPERS.fetch_range(START, datetime(2026, 12, 4, tzinfo=UTC))
    assert [i.raw["arxiv_id"] for i in items] == ["2612.00001", "2612.00002"]
    assert items[0].metrics == {"hf_upvotes": 9}


def _arxiv_page(count: int, day: int = 2) -> str:
    entries = "".join(
        f"""<entry><id>http://arxiv.org/abs/2612.{day:02d}{i:03d}v1</id>
        <published>2026-12-{day:02d}T08:00:00Z</published><updated>2026-12-{day:02d}T08:00:00Z</updated>
        <title>Paper {i}</title><summary>s</summary>
        <link href="http://arxiv.org/abs/2612.{day:02d}{i:03d}v1" rel="alternate"/>
        <category term="cs.CL" scheme="http://arxiv.org/schemas/atom"/></entry>"""
        for i in range(count)
    )
    return f'<?xml version="1.0"?><feed xmlns="http://www.w3.org/2005/Atom">{entries}</feed>'


@reusable
async def test_arxiv_range_uses_a_submitted_date_window_and_pauses_before_each_request(
    httpx_mock: HTTPXMock, arxiv_pauses: list[int]
) -> None:
    httpx_mock.add_response(text=_arxiv_page(200))
    httpx_mock.add_response(text=_arxiv_page(40))
    items = await ARXIV.fetch_range(START, END)
    requests = httpx_mock.get_requests()
    assert len(items) == 240 and len(requests) == 2
    assert "submittedDate:[202612020000+TO+202612030000]" in unquote_plus(str(requests[0].url)).replace(" ", "+")
    assert arxiv_pauses == [1, 1]
    assert requests[1].url.params["start"] == "200"


def test_range_capable_adapters_satisfy_the_protocol() -> None:
    sitemap = SitemapAdapter(name="s", family=Family.INDUSTRY, sitemap_url="u", include=".")
    for adapter in (HN, HF_PAPERS, ARXIV, sitemap, GithubReleasesAdapter(name="g", repos=[])):
        assert isinstance(adapter, RangeAdapter)


async def test_sitemap_range_keeps_only_pages_dated_inside_it(httpx_mock: HTTPXMock) -> None:
    urls = "".join(
        f"<url><loc>https://example.com/news/{n}</loc><lastmod>{m}</lastmod></url>"
        for n, m in (("in", "2026-12-02T09:00:00Z"), ("later", "2026-12-09T09:00:00Z"), ("earlier", "2026-11-01T09:00:00Z"))
    )
    httpx_mock.add_response(
        url="https://example.com/sitemap.xml",
        text=f'<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">{urls}</urlset>',
    )
    httpx_mock.add_response(url="https://example.com/news/in", text="<title>Inside</title>")
    # Touched after the range and undated: its lastmod stands in for its date, so it is out.
    httpx_mock.add_response(url="https://example.com/news/later", text="<title>Later</title>")
    adapter = SitemapAdapter(
        name="s", family=Family.INDUSTRY, sitemap_url="https://example.com/sitemap.xml",
        include=r"/news/",
    )
    assert [i.title for i in await adapter.fetch_range(START, END)] == ["Inside"]


async def test_github_range_keeps_only_releases_inside_it(httpx_mock: HTTPXMock) -> None:
    def entry(tag: str, updated: str) -> str:
        return (
            f'<entry><id>x{tag}</id><updated>{updated}</updated><title>{tag}</title>'
            f'<link rel="alternate" href="https://github.com/a/b/releases/tag/{tag}"/></entry>'
        )

    httpx_mock.add_response(
        url="https://github.com/a/b/releases.atom",
        text='<feed xmlns="http://www.w3.org/2005/Atom">'
        + entry("v3", "2026-12-04T00:00:00Z")
        + entry("v2", "2026-12-02T12:00:00Z")
        + entry("v1", "2026-11-01T00:00:00Z")
        + "</feed>",
    )
    items = await GithubReleasesAdapter(name="g", repos=["a/b"]).fetch_range(START, END)
    assert [i.title for i in items] == ["a/b v2"]


# ------------------------------------------------------------------ the driver


class _Fake:
    def __init__(self, name: str, *, fail_on: date | None = None, single: bool = False) -> None:
        self.name = name
        self.fail_on = fail_on
        self.calls: list[tuple[datetime, datetime]] = []
        if single:
            self.single_range = True

    async def fetch_range(self, start: datetime, end: datetime) -> list[Item]:
        self.calls.append((start, end))
        if self.fail_on == start.date():
            raise httpx.ConnectError("down")
        return [
            Item.create(
                source=self.name, family=Family.COMMUNITY, title=f"{self.name} {start.date()}",
                url=f"https://example.com/{self.name}/{start.date()}",
                published_at=start, metrics={"upvotes": 70}, raw_text="see https://github.com/a/b",
            )
        ]


@pytest.mark.db
async def test_backfill_asks_each_adapter_per_day_and_reports_counts(repo: Repo) -> None:
    a, b = _Fake("a"), _Fake("b")
    report = await backfill(repo, start=date(2026, 12, 1), end=date(2026, 12, 2), adapters=[a, b])
    assert report == {"a": {"fetched": 2, "new": 2}, "b": {"fetched": 2, "new": 2}}
    assert [(s.day, e.day) for s, e in a.calls] == [(1, 2), (2, 3)]
    async with repo.connection() as conn:
        cur = await conn.execute("select count(*) from item_metrics")
        assert (await cur.fetchone()) == (4,)
        cur = await conn.execute("select bool_and('link:gh:a/b' = any(identity_keys)) from items")
        assert (await cur.fetchone()) == (True,)


@pytest.mark.db
async def test_second_backfill_reports_zero_new(repo: Repo) -> None:
    adapters = [_Fake("a")]
    await backfill(repo, start=date(2026, 12, 1), end=date(2026, 12, 2), adapters=adapters)
    async def counts() -> tuple[int, int]:
        async with repo.connection() as conn:
            cur = await conn.execute(
                "select (select count(*) from items), (select count(*) from item_metrics)"
            )
            return await cur.fetchone()  # type: ignore[return-value]

    before = await counts()
    again = await backfill(repo, start=date(2026, 12, 1), end=date(2026, 12, 2), adapters=adapters)
    assert again == {"a": {"fetched": 2, "new": 0}}
    assert await counts() == before == (2, 2)  # no duplicate items or snapshots


@pytest.mark.db
async def test_a_failing_day_is_reported_and_the_other_days_complete(repo: Repo) -> None:
    flaky = _Fake("flaky", fail_on=date(2026, 12, 2))
    errors: list[str] = []
    report = await backfill(
        repo, start=date(2026, 12, 1), end=date(2026, 12, 3), adapters=[flaky], errors=errors
    )
    assert report == {"flaky": {"fetched": 2, "new": 2}}
    assert len(flaky.calls) == 3
    assert len(errors) == 1 and "flaky 2026-12-02" in errors[0] and "down" in errors[0]


@pytest.mark.db
async def test_sources_filter_step_and_single_range(repo: Repo) -> None:
    a, once, other = _Fake("a"), _Fake("once", single=True), _Fake("other")
    report = await backfill(
        repo, start=date(2026, 12, 1), end=date(2026, 12, 4), sources=["a", "once"],
        step_days=2, adapters=[a, once, other],
    )
    assert set(report) == {"a", "once"} and other.calls == []
    assert [(s.day, e.day) for s, e in a.calls] == [(1, 3), (3, 5)]
    assert [(s.day, e.day) for s, e in once.calls] == [(1, 5)]


@reusable
async def test_arxiv_range_ignores_entries_at_or_after_its_end(
    httpx_mock: HTTPXMock, arxiv_pauses: list[int]
) -> None:
    def entry(i: int, when: str) -> str:
        return (
            f"<entry><id>http://arxiv.org/abs/2612.0{i}v1</id><published>{when}</published>"
            f"<updated>{when}</updated><title>P{i}</title><summary>s</summary>"
            f'<link href="http://arxiv.org/abs/2612.0{i}v1" rel="alternate"/>'
            '<category term="cs.CL"/></entry>'
        )

    httpx_mock.add_response(
        text='<feed xmlns="http://www.w3.org/2005/Atom">'
        + entry(1, "2026-12-02T23:59:30Z")  # the last minute of the day is kept
        + entry(2, "2026-12-03T00:00:00Z")  # exactly the end: belongs to the next window
        + entry(3, "2026-12-01T23:59:59Z")  # before the start
        + "</feed>"
    )
    assert [i.title for i in await ARXIV.fetch_range(START, END)] == ["P1"]


@reusable
async def test_arxiv_range_retries_keep_a_pause_before_every_request(
    httpx_mock: HTTPXMock, arxiv_pauses: list[int]
) -> None:
    from aidigest.ingest._health import collecting

    httpx_mock.add_response(status_code=503)
    with collecting() as seen:
        assert await ARXIV.fetch_range(START, END) == []
    assert len(httpx_mock.get_requests()) == 3 and arxiv_pauses == [1, 1, 1]
    assert seen.http_status == 503


@reusable
async def test_arxiv_range_429_is_not_retried(httpx_mock: HTTPXMock, arxiv_pauses: list[int]) -> None:
    from aidigest.ingest._health import collecting

    httpx_mock.add_response(status_code=429)
    with collecting() as seen:
        assert await ARXIV.fetch_range(START, END) == []
    assert len(httpx_mock.get_requests()) == 1 and seen.http_status == 429


@reusable
async def test_arxiv_range_notes_an_error_when_the_page_cap_cuts_it_off(
    httpx_mock: HTTPXMock, arxiv_pauses: list[int]
) -> None:
    from aidigest.ingest._health import collecting
    from aidigest.ingest.arxiv import MAX_RANGE_PAGES

    httpx_mock.add_response(text=_arxiv_page(200))
    with collecting() as seen:
        await ARXIV.fetch_range(START, END)
    assert len(httpx_mock.get_requests()) == MAX_RANGE_PAGES
    assert seen.count == 1 and "truncated" in (seen.error or "")


@reusable
async def test_hn_range_notes_an_error_when_the_page_cap_cuts_it_off(httpx_mock: HTTPXMock) -> None:
    from aidigest.ingest._health import collecting

    httpx_mock.add_response(json={"hits": [_hit(n, "2026-12-02T10:00:00Z") for n in range(100)]})
    with collecting() as seen:
        await HN.fetch_range(START, END)
    assert len(httpx_mock.get_requests()) == 10
    assert "truncated" in (seen.error or "")


@reusable
async def test_sitemap_range_notes_an_error_when_more_pages_match_than_it_will_title(
    httpx_mock: HTTPXMock,
) -> None:
    from aidigest.ingest._health import collecting
    from aidigest.ingest.sitemap import MAX_TITLES_PER_BACKFILL

    total = MAX_TITLES_PER_BACKFILL + 5
    urls = "".join(
        f"<url><loc>https://example.com/news/{n}</loc><lastmod>2026-12-02T09:{n % 60:02d}:00Z</lastmod></url>"
        for n in range(total)
    )
    httpx_mock.add_response(
        url="https://example.com/sitemap.xml",
        text=f'<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">{urls}</urlset>',
    )
    httpx_mock.add_response(text="<title>T</title>")
    adapter = SitemapAdapter(
        name="s", family=Family.INDUSTRY, sitemap_url="https://example.com/sitemap.xml", include="/news/"
    )
    with collecting() as seen:
        items = await adapter.fetch_range(START, END)
    assert len(items) == MAX_TITLES_PER_BACKFILL
    assert "keeping the newest" in (seen.error or "")


@reusable
async def test_hf_papers_range_notes_a_possibly_truncated_day(httpx_mock: HTTPXMock) -> None:
    from aidigest.ingest._health import collecting

    papers = [{"paper": {"id": f"2612.{n:05d}", "title": f"P{n}", "summary": "s",
                         "submittedOnDailyAt": "2026-12-02T01:00:00Z"}} for n in range(100)]
    httpx_mock.add_response(json=papers)
    with collecting() as seen:
        items = await HF_PAPERS.fetch_range(START, END)
    assert len(items) == 100 and "truncated" in (seen.error or "")


async def test_unknown_source_names_and_bad_steps_are_rejected(fake_repo) -> None:  # type: ignore[no-untyped-def]
    with pytest.raises(ValueError, match="hnn"):
        await backfill(fake_repo, start=date(2026, 12, 1), end=date(2026, 12, 1),
                       sources=["hnn"], adapters=[_Fake("hn")])
    with pytest.raises(ValueError, match="step_days"):
        await backfill(fake_repo, start=date(2026, 12, 1), end=date(2026, 12, 1),
                       step_days=0, adapters=[_Fake("hn")])

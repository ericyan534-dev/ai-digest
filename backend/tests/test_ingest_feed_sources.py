"""Tests for feed-based adapters: arXiv (Atom), RSS, HF papers.

Network is mocked with pytest-httpx by returning canned Atom/RSS XML. Verifies
entry parsing, the `since` date filter, category filtering (arXiv), metric
extraction (HF upvotes), and graceful failure.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta

import httpx
import pytest
from pytest_httpx import HTTPXMock

from aidigest.ingest.arxiv import ADAPTER as ARXIV
from aidigest.ingest.hf_papers import ADAPTER as HF
from aidigest.ingest.rss import RSSAdapter
from aidigest.models import Family

SINCE = datetime(2020, 1, 1, tzinfo=UTC)

# Failure paths retry (>=5x) and may exhaust fallback feeds, so one registered
# exception must satisfy many requests and not every registration is consumed.
retrying = pytest.mark.httpx_mock(
    assert_all_requests_were_expected=False,
    assert_all_responses_were_requested=False,
    can_send_already_matched_responses=True,
)

ARXIV_ATOM = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom">
  <entry>
    <id>http://arxiv.org/abs/2606.00001v1</id>
    <updated>2026-06-20T00:00:00Z</updated>
    <published>2026-06-20T00:00:00Z</published>
    <title>Efficient attention for long context</title>
    <summary>A new linear attention variant for scalable NLP.</summary>
    <author><name>Ada Lovelace</name></author>
    <link href="http://arxiv.org/abs/2606.00001v1" rel="alternate" type="text/html"/>
    <category term="cs.CL" scheme="http://arxiv.org/schemas/atom"/>
  </entry>
  <entry>
    <id>http://arxiv.org/abs/2606.00002v1</id>
    <published>2026-06-19T00:00:00Z</published>
    <title>Old robotics paper</title>
    <summary>Not in our categories.</summary>
    <link href="http://arxiv.org/abs/2606.00002v1" rel="alternate"/>
    <category term="cs.RO" scheme="http://arxiv.org/schemas/atom"/>
  </entry>
</feed>
"""

RSS_XML = """<?xml version="1.0"?>
<rss version="2.0"><channel>
  <title>Anthropic</title>
  <item>
    <title>Claude gets better at code</title>
    <link>https://www.anthropic.com/news/claude-code</link>
    <description>&lt;p&gt;A new model with stronger coding.&lt;/p&gt;</description>
    <pubDate>Fri, 20 Jun 2026 10:00:00 GMT</pubDate>
    <author>anthropic</author>
  </item>
  <item>
    <title>Old post</title>
    <link>https://www.anthropic.com/news/old</link>
    <description>stale</description>
    <pubDate>Mon, 01 Jan 1999 10:00:00 GMT</pubDate>
  </item>
</channel></rss>
"""

HF_RSS = """<?xml version="1.0"?>
<rss version="2.0"><channel>
  <title>HF Daily Papers</title>
  <item>
    <title>A Survey of Multi-Agent Systems</title>
    <link>https://huggingface.co/papers/2606.01234</link>
    <description>Great paper. 142 upvotes. arXiv 2606.01234</description>
    <pubDate>Fri, 20 Jun 2026 00:00:00 GMT</pubDate>
  </item>
</channel></rss>
"""

HF_JSON = """[
  {"publishedAt": "2026-06-20T00:00:00.000Z",
   "paper": {"id": "2606.01234", "title": "A Survey of Multi-Agent Systems",
             "summary": "A broad survey of multi-agent systems for LLMs.",
             "upvotes": 142, "authors": [{"name": "Ada Lovelace"}]}}
]"""

HF_API_URL = "https://huggingface.co/api/daily_papers?limit=100"


# --------------------------------------------------------------------------- #
# arXiv
# --------------------------------------------------------------------------- #


def test_arxiv_covers_multi_agent_category() -> None:
    from aidigest.ingest.arxiv import CATEGORIES, _build_query

    assert "cs.MA" in CATEGORIES
    assert "cat:cs.MA" in _build_query()


async def test_arxiv_parses_and_filters_categories(httpx_mock: HTTPXMock) -> None:
    httpx_mock.add_response(text=ARXIV_ATOM)
    items = await ARXIV.fetch(SINCE)
    titles = {i.title for i in items}
    assert "Efficient attention for long context" in titles
    assert "Old robotics paper" not in titles  # cs.RO filtered out
    it = next(i for i in items if i.title.startswith("Efficient"))
    assert it.family == Family.ACADEMIA
    assert it.raw["arxiv_id"] == "2606.00001v1"
    assert "cs.CL" in it.raw["categories"]
    assert it.author == "Ada Lovelace"


async def test_arxiv_respects_since(httpx_mock: HTTPXMock) -> None:
    httpx_mock.add_response(text=ARXIV_ATOM)
    items = await ARXIV.fetch(datetime(2026, 6, 21, tzinfo=UTC))  # after both entries
    assert items == []


@retrying
async def test_arxiv_network_failure(httpx_mock: HTTPXMock, arxiv_pauses: list[int]) -> None:
    httpx_mock.add_exception(httpx.ConnectError("down"))
    assert await ARXIV.fetch(SINCE) == []


# --------------------------------------------------------------------------- #
# Generic RSS
# --------------------------------------------------------------------------- #


async def test_rss_adapter_parses_recent_only(httpx_mock: HTTPXMock) -> None:
    httpx_mock.add_response(text=RSS_XML)
    adapter = RSSAdapter(
        name="rss:anthropic", url="https://x/feed", family=Family.INDUSTRY
    )
    assert adapter.name == "rss:anthropic"
    items = await adapter.fetch(SINCE)
    titles = {i.title for i in items}
    assert "Claude gets better at code" in titles
    assert "Old post" not in titles  # 1999 < SINCE
    it = next(iter(items))
    assert it.family == Family.INDUSTRY
    assert "stronger coding" in it.raw_text
    assert it.source == "rss:anthropic"


@retrying
async def test_rss_adapter_handles_failure(httpx_mock: HTTPXMock) -> None:
    httpx_mock.add_exception(httpx.ConnectError("down"))
    adapter = RSSAdapter(name="x", url="https://x/feed", family=Family.META)
    assert await adapter.fetch(SINCE) == []


def test_rss_name_is_used_verbatim() -> None:
    assert RSSAdapter(name="smol.ai", url="u", family=Family.META).name == "smol.ai"


# --------------------------------------------------------------------------- #
# HF papers
# --------------------------------------------------------------------------- #


async def test_hf_papers_extracts_upvotes_and_arxiv_id(httpx_mock: HTTPXMock) -> None:
    # Primary path: the HF daily-papers JSON API.
    httpx_mock.add_response(url=HF_API_URL, text=HF_JSON)
    items = await HF.fetch(SINCE)
    assert items
    it = items[0]
    assert it.family == Family.ACADEMIA
    assert it.metrics.get("hf_upvotes") == 142
    assert it.raw["arxiv_id"] == "2606.01234"


async def test_hf_paper_is_dated_by_feature_date(httpx_mock: HTTPXMock) -> None:
    # Paper written 5 days ago, featured today; since is 96h ago.
    now = datetime.now(UTC)
    five_days_ago = (now - timedelta(days=5)).strftime("%Y-%m-%d")
    featured = now.strftime("%Y-%m-%dT00:00:00.000Z")
    stale = (now - timedelta(days=9)).strftime("%Y-%m-%dT00:00:00.000Z")
    payload = [
        {"publishedAt": f"{five_days_ago}T19:00:00.000Z",
         "paper": {"id": "2606.00001", "title": "Paper", "summary": "s", "upvotes": 9,
                   "publishedAt": f"{five_days_ago}T00:00:00.000Z",
                   "submittedOnDailyAt": featured}},
        {"publishedAt": f"{stale[:10]}T19:00:00.000Z",
         "paper": {"id": "2606.00002", "title": "Old", "summary": "s",
                   "publishedAt": stale, "submittedOnDailyAt": stale}},
    ]
    httpx_mock.add_response(url=HF_API_URL, text=json.dumps(payload))
    items = await HF.fetch(now - timedelta(hours=96))
    assert [i.title for i in items] == ["Paper"]
    assert items[0].raw["paper_published_at"].startswith(five_days_ago)
    assert items[0].published_at.date() == now.date()


@retrying
async def test_hf_papers_falls_back_to_rss(httpx_mock: HTTPXMock) -> None:
    # JSON API returns junk -> adapter falls back to the RSS feed.
    httpx_mock.add_response(url=HF_API_URL, text="not json")
    httpx_mock.add_response(text=HF_RSS)
    items = await HF.fetch(SINCE)
    assert items
    assert items[0].raw["arxiv_id"] == "2606.01234"
    assert items[0].metrics.get("hf_upvotes") == 142


@retrying
async def test_hf_papers_all_feeds_fail(httpx_mock: HTTPXMock) -> None:
    httpx_mock.add_exception(httpx.ConnectError("down"))
    assert await HF.fetch(SINCE) == []


# --------------------------------------------------------------------------- #
# Source-health reporting for multi-URL / fallback adapters
# --------------------------------------------------------------------------- #



@retrying
async def test_hf_empty_json_does_not_fall_back_to_rss(httpx_mock: HTTPXMock) -> None:
    from aidigest.ingest.registry import ingest_with_report

    httpx_mock.add_response(url=HF_API_URL, text="[]")
    httpx_mock.add_response(text=HF_RSS)  # must not be requested
    items, runs = await ingest_with_report(SINCE, adapters=[HF])
    assert items == [] and runs[0].status == "empty"
    assert all("rss" not in str(r.url) for r in httpx_mock.get_requests())


# --------------------------------------------------------------------------- #
# arXiv paging
# --------------------------------------------------------------------------- #


def _arxiv_page(count: int, *, day: int) -> str:
    entries = "".join(
        f"""<entry><id>http://arxiv.org/abs/2606.{day:02d}{i:03d}v1</id>
        <published>2026-06-{day:02d}T00:00:00Z</published><updated>2026-06-{day:02d}T00:00:00Z</updated>
        <title>Paper {day}-{i}</title><summary>s</summary>
        <link href="http://arxiv.org/abs/2606.{day:02d}{i:03d}v1" rel="alternate"/>
        <category term="cs.CL" scheme="http://arxiv.org/schemas/atom"/></entry>"""
        for i in range(count)
    )
    return f'<?xml version="1.0"?><feed xmlns="http://www.w3.org/2005/Atom">{entries}</feed>'


@pytest.fixture
def arxiv_pauses(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    calls: list[int] = []

    async def _pause() -> None:
        calls.append(1)

    monkeypatch.setattr("aidigest.ingest.arxiv.pause", _pause)
    return calls


def test_arxiv_default_categories_exclude_vision_and_include_retrieval() -> None:
    from aidigest.ingest.arxiv import CATEGORIES

    assert CATEGORIES == ("cs.CL", "cs.LG", "cs.AI", "cs.MA", "cs.IR", "stat.ML")


@retrying
async def test_arxiv_pages_until_a_page_reaches_back_past_since(
    httpx_mock: HTTPXMock, arxiv_pauses: list[int]
) -> None:
    since = datetime(2026, 6, 15, tzinfo=UTC)
    httpx_mock.add_response(text=_arxiv_page(200, day=20))  # all newer than since: keep paging
    httpx_mock.add_response(text=_arxiv_page(200, day=16))  # still newer
    httpx_mock.add_response(text=_arxiv_page(200, day=10))  # oldest entry is before since: stop
    httpx_mock.add_response(text=_arxiv_page(200, day=5))  # must never be requested
    items = await ARXIV.fetch(since)
    assert len(httpx_mock.get_requests()) == 3
    assert len(items) == 400
    assert len(arxiv_pauses) == 2  # between requests, not before the first


@retrying
async def test_arxiv_stops_at_five_pages(httpx_mock: HTTPXMock, arxiv_pauses: list[int]) -> None:
    httpx_mock.add_response(text=_arxiv_page(200, day=20))
    await ARXIV.fetch(datetime(2026, 1, 1, tzinfo=UTC))
    assert len(httpx_mock.get_requests()) == 5 and len(arxiv_pauses) == 4
    starts = [r.url.params["start"] for r in httpx_mock.get_requests()]
    assert starts == ["0", "200", "400", "600", "800"]


async def test_arxiv_short_page_ends_paging(httpx_mock: HTTPXMock, arxiv_pauses: list[int]) -> None:
    httpx_mock.add_response(text=_arxiv_page(30, day=20))
    await ARXIV.fetch(datetime(2026, 1, 1, tzinfo=UTC))
    assert len(httpx_mock.get_requests()) == 1 and arxiv_pauses == []


@retrying
async def test_arxiv_later_page_failure_keeps_earlier_items(
    httpx_mock: HTTPXMock, arxiv_pauses: list[int]
) -> None:
    from aidigest.ingest._health import collecting

    httpx_mock.add_response(text=_arxiv_page(200, day=20))
    httpx_mock.add_response(status_code=500)
    with collecting() as seen:
        items = await ARXIV.fetch(datetime(2026, 1, 1, tzinfo=UTC))
    assert len(items) == 200 and seen.count >= 1


@retrying
async def test_arxiv_server_errors_are_retried_a_full_pause_apart(
    httpx_mock: HTTPXMock, arxiv_pauses: list[int]
) -> None:
    from aidigest.ingest._health import collecting

    httpx_mock.add_response(status_code=503)
    with collecting() as seen:
        assert await ARXIV.fetch(SINCE) == []
    assert len(httpx_mock.get_requests()) == 3  # three attempts, not five
    assert len(arxiv_pauses) == 2  # one full pause before each retry
    assert seen.count >= 1 and seen.http_status == 503


@retrying
async def test_arxiv_rate_limit_is_not_retried_and_stops_paging(
    httpx_mock: HTTPXMock, arxiv_pauses: list[int]
) -> None:
    from aidigest.ingest._health import collecting

    httpx_mock.add_response(text=_arxiv_page(200, day=20))
    httpx_mock.add_response(status_code=429)
    with collecting() as seen:
        items = await ARXIV.fetch(datetime(2026, 1, 1, tzinfo=UTC))
    assert len(items) == 200
    assert len(httpx_mock.get_requests()) == 2  # the 429 was asked once and left alone
    assert arxiv_pauses == [1]  # only the pause between the two pages
    assert seen.http_status == 429

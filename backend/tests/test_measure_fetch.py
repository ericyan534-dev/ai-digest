"""Reference issue fetching: extraction rules and the backfill loop (synthetic HTML)."""

from __future__ import annotations

from datetime import UTC, date, datetime
from types import SimpleNamespace

import pytest

from aidigest.measure import fetch
from aidigest.measure.fetch import (
    ReferenceFetchError,
    backfill,
    fetch_issue_text,
    is_reference_post,
    tldr_ai_url,
)
from aidigest.measure.store import get_issue, list_issues
from aidigest.models import Family, Item

URL = "https://example.test/issue"
AINEWS_URL = "https://news.example.test/issues/thursday"

_PARAGRAPHS = [
    "Acme Labs announced a fictional model called Zorblax this week, claiming large gains "
    "on a made-up reasoning benchmark and promising a public release next month.",
    "Meanwhile the invented company Globex open-sourced a toy inference engine that it says "
    "doubles throughput on commodity hardware, according to its imaginary launch post.",
    "A third pretend story covers a hypothetical funding round for Initech AI, reportedly "
    "valuing the startup at a number nobody could verify because none of this is real.",
    "Researchers at the Example Institute described a synthetic technique for compressing "
    "context windows, with a placeholder paper and a code repository that does not exist.",
]


def _page(extra: str = "") -> str:
    body = "".join(f"<p>{p}</p>" for p in _PARAGRAPHS)
    return f"<html><body><article><h1>Daily issue</h1>{body}{extra}</article></body></html>"


@pytest.fixture(autouse=True)
def sleeps(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    """Replace the module's asyncio.sleep so the suite never really waits."""
    calls: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        calls.append(seconds)

    monkeypatch.setattr(fetch, "asyncio", SimpleNamespace(sleep=fake_sleep))
    return calls


async def test_long_page_is_extracted(httpx_mock):
    httpx_mock.add_response(url=URL, html=_page())
    text = await fetch_issue_text(URL)
    assert "Zorblax" in text and len(text) >= 500


async def test_short_extraction_is_a_failed_fetch(httpx_mock):
    httpx_mock.add_response(
        url=URL,
        html="<html><body><script>app()</script><p>Sign in to continue</p></body></html>",
    )
    with pytest.raises(ReferenceFetchError):
        await fetch_issue_text(URL)


async def test_http_error_is_a_failed_fetch(httpx_mock):
    httpx_mock.add_response(url=URL, status_code=403)
    with pytest.raises(ReferenceFetchError):
        await fetch_issue_text(URL)


def test_tldr_url():
    assert tldr_ai_url(date(2026, 12, 4)) == "https://tldr.tech/ai/2026-12-04"


def _ainews_item() -> Item:
    return Item.create(
        source="smol.ai",
        family=Family.META,
        title="[AINews] A synthetic Thursday",
        url=AINEWS_URL,
        raw_text="truncated body",
        published_at=datetime(2026, 12, 3, 8, 0, tzinfo=UTC),
    )


@pytest.mark.db
async def test_backfill_stores_skips_and_counts_failures(repo, httpx_mock, sleeps):
    await repo.upsert_items(
        [
            _ainews_item(),
            Item.create(  # not an AINews issue: must be ignored
                source="smol.ai", family=Family.META, title="Other post",
                url="https://news.example.test/other", raw_text="x",
                published_at=datetime(2026, 12, 3, 9, 0, tzinfo=UTC),
            ),
        ]
    )
    httpx_mock.add_response(url=AINEWS_URL, html=_page())
    httpx_mock.add_response(url="https://tldr.tech/ai/2026-12-03", html=_page())
    httpx_mock.add_response(url="https://tldr.tech/ai/2026-12-04", status_code=404, is_reusable=True)

    counts = await backfill(repo, since=date(2026, 12, 3), until=date(2026, 12, 6))  # Thu..Sun

    assert counts == {"stored": 2, "skipped_existing": 0, "failed": 1}
    issues = await list_issues(repo, since=date(2026, 12, 1), until=date(2026, 12, 7))
    assert {i.id for i in issues} == {"ainews:2026-12-03", "tldr_ai:2026-12-03"}
    tldr = await get_issue(repo, "tldr_ai:2026-12-03")
    assert tldr is not None and tldr.published_at == datetime(2026, 12, 3, 11, tzinfo=UTC)
    assert sleeps == [1.0, 1.0]  # one wait between each of the three requests

    again = await backfill(repo, since=date(2026, 12, 3), until=date(2026, 12, 6))
    assert again["skipped_existing"] == 2


@pytest.mark.parametrize(
    ("source", "title", "expected"),
    [
        ("rss:latent-space", "[AINews] Big day", True),
        ("rss:latent-space", "  [ainews] lower case", True),
        ("rss:latent-space", "Latent Space podcast episode", False),
        ("smol.ai", "anything at all", True),
        ("hn", "[AINews] reposted on HN", False),
    ],
)
def test_is_reference_post(source: str, title: str, expected: bool) -> None:
    assert is_reference_post(source, title) is expected

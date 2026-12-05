"""Enrichment storage and the enrichment step of ingest, against the test database."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import httpx
import pytest
from pytest_httpx import HTTPXMock

from aidigest.db.repo import Repo
from aidigest.flows.pipeline import enrich_new_items
from aidigest.ingest.enrich_store import (
    items_needing_full_text,
    record_metrics,
    save_discussion,
    save_full_text,
)
from aidigest.ingest.fulltext import FullText
from aidigest.ingest.identity import with_identity
from aidigest.models import Family, Item

NOW = datetime(2026, 12, 5, 12, 0, tzinfo=UTC)
ARTICLE = "".join(
    f"<p>Paragraph {i} explains how the new system trains, evaluates and ships a model "
    "to many users, with enough sentences to look like an article body.</p>"
    for i in range(30)
)
HTML = f"<html><body><article>{ARTICLE}</article></body></html>"


def _item(n: int, *, source: str = "rss:x", upvotes: int = 0, **raw: object) -> Item:
    return Item.create(
        source=source,
        family=Family.COMMUNITY if source == "hn" else Family.INDUSTRY,
        title=f"item {n}",
        url=f"https://site{n}.example.com/post",
        published_at=NOW,
        metrics={"upvotes": upvotes} if upvotes else {},
        raw=dict(raw),
    )


@pytest.mark.db
async def test_record_metrics_writes_one_row_per_item_with_metrics(repo: Repo) -> None:
    with_metrics, without = _item(1, upvotes=40), _item(2)
    await repo.upsert_items([with_metrics, without])
    assert await record_metrics(repo, [with_metrics, without], observed_at=NOW) == 1
    # An unchanged snapshot is not stored again; a changed one is.
    assert await record_metrics(repo, [with_metrics], observed_at=NOW + timedelta(hours=1)) == 0
    grown = with_metrics.model_copy(update={"metrics": {"upvotes": 55}})
    assert await record_metrics(repo, [grown], observed_at=NOW + timedelta(hours=2)) == 1
    async with repo.connection() as conn:
        cur = await conn.execute("select item_id, metrics from item_metrics order by observed_at")
        rows = await cur.fetchall()
    assert [(r[0], r[1]) for r in rows] == [
        (with_metrics.id, {"upvotes": 40}),
        (with_metrics.id, {"upvotes": 55}),
    ]


@pytest.mark.db
async def test_save_full_text_and_needing_filter(repo: Repo) -> None:
    a = _item(1)
    a = a.model_copy(update={"raw_text": "see https://github.com/acme/tool"})
    b = _item(2)
    await repo.upsert_items([a, b])
    assert {i.id for i in await items_needing_full_text(repo, [a.id, b.id])} == {a.id, b.id}

    await save_full_text(repo, a.id, FullText("ok", "body mentions https://huggingface.co/acme/model"))
    await save_full_text(repo, b.id, FullText("skipped"))
    assert await items_needing_full_text(repo, [a.id, b.id]) == []

    [stored] = await repo.get_items_by_ids([a.id])
    assert stored.full_text.startswith("body mentions")
    assert "link:hf:acme/model" in stored.identity_keys  # keys recomputed with the text
    assert "link:gh:acme/tool" in stored.identity_keys
    async with repo.connection() as conn:
        cur = await conn.execute("select id, full_text_status, full_text from items order by title")
        rows = {r[0]: (r[1], r[2]) for r in await cur.fetchall()}
    assert rows[b.id] == ("skipped", None)


@pytest.mark.db
async def test_save_discussion_replaces_the_stored_one(repo: Repo) -> None:
    it = _item(1, source="hn", upvotes=300, hn_id="9")
    await repo.upsert_items([it])
    await save_discussion(repo, it.id, 40, [{"author": "a", "text": "x", "points": 1, "depth": 0}])
    await save_discussion(repo, it.id, 41, [])
    async with repo.connection() as conn:
        cur = await conn.execute("select n_comments, comments from item_discussions")
        assert await cur.fetchall() == [(41, [])]


@pytest.mark.db
async def test_enrich_respects_the_cap_orders_by_engagement_and_stores_statuses(
    repo: Repo, httpx_mock: HTTPXMock, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("AIDIGEST_FULL_TEXT_PER_RUN", "3")
    from aidigest.config import get_settings

    get_settings.cache_clear()
    items = [_item(n, upvotes=n * 10) for n in range(1, 6)]  # engagement rises with n
    pdf = _item(6, upvotes=1000)
    pdf = pdf.model_copy(update={"url": "https://site6.example.com/paper.pdf"})  # never wanted
    await repo.upsert_items([*items, pdf])

    for n in (5, 4):
        httpx_mock.add_response(
            url=f"https://site{n}.example.com/post",
            content=HTML.encode(),
            headers={"content-type": "text/html"},
        )
    httpx_mock.add_response(
        url="https://site3.example.com/post", content=b"%PDF", headers={"content-type": "application/pdf"}
    )
    runs: list = []
    try:
        counts = await enrich_new_items(repo, [*items, pdf], runs=runs)
    finally:
        get_settings.cache_clear()

    assert counts == {"full_text_ok": 2, "full_text_skipped": 1, "full_text_failed": 0, "discussions": 0}
    requested = {r.url.host for r in httpx_mock.get_requests()}
    assert requested == {"site5.example.com", "site4.example.com", "site3.example.com"}
    async with repo.connection() as conn:
        cur = await conn.execute(
            "select title, full_text_status from items where full_text_status is not null order by title"
        )
        assert await cur.fetchall() == [("item 3", "skipped"), ("item 4", "ok"), ("item 5", "ok")]
    by_source = {r.source: r for r in runs}
    assert by_source["fulltext"].status == "ok" and by_source["fulltext"].items_fetched == 2
    assert by_source["discussion"].status == "empty"


@pytest.mark.db
async def test_failed_fetches_are_reported_through_the_pseudo_source(
    repo: Repo, httpx_mock: HTTPXMock
) -> None:
    only = _item(1, upvotes=5)
    await repo.upsert_items([only])
    httpx_mock.add_exception(httpx.ReadTimeout("slow"))
    runs: list = []
    counts = await enrich_new_items(repo, [only], runs=runs)
    assert counts["full_text_failed"] == 1
    run = next(r for r in runs if r.source == "fulltext")
    assert run.status == "error" and "slow" in (run.error or "")
    [stored] = await repo.get_items_by_ids([only.id])
    assert stored.full_text == ""
    async with repo.connection() as conn:
        cur = await conn.execute("select full_text_status from items")
        assert await cur.fetchall() == [("failed",)]


@pytest.mark.db
async def test_hn_discussion_fetched_for_popular_new_or_stale_items_only(
    repo: Repo, httpx_mock: HTTPXMock
) -> None:
    hot = _item(1, source="hn", upvotes=250, hn_id="11")
    cold = _item(2, source="hn", upvotes=40, hn_id="12")
    fresh = _item(3, source="hn", upvotes=400, hn_id="13")
    hot, cold, fresh = (with_identity(i) for i in (hot, cold, fresh))
    await repo.upsert_items([hot, cold, fresh])
    await save_discussion(repo, fresh.id, 5, [])  # fetched moments ago
    httpx_mock.add_response(
        url="https://hn.algolia.com/api/v1/items/11",
        json={"children": [{"author": "a", "text": "hi", "points": 2, "children": []}]},
    )
    # The articles behind the stories are stubbed as non-HTML, so only discussion is stored.
    for n in (1, 2, 3):
        httpx_mock.add_response(
            url=f"https://site{n}.example.com/post", content=b"x", headers={"content-type": "text/plain"}
        )
    runs: list = []
    counts = await enrich_new_items(repo, [hot, cold, fresh], runs=runs)
    assert counts["discussions"] == 1
    async with repo.connection() as conn:
        cur = await conn.execute(
            "select i.title, d.n_comments from item_discussions d join items i on i.id = d.item_id order by 1"
        )
        assert await cur.fetchall() == [("item 1", 1), ("item 3", 5)]


@pytest.mark.db
async def test_a_discussion_older_than_six_hours_is_fetched_again(
    repo: Repo, httpx_mock: HTTPXMock
) -> None:
    it = with_identity(_item(1, source="hn", upvotes=300, hn_id="21"))
    await repo.upsert_items([it])
    await save_discussion(repo, it.id, 1, [])
    async with repo.connection() as conn:
        await conn.execute("update item_discussions set fetched_at = now() - interval '7 hours'")
    httpx_mock.add_response(url="https://hn.algolia.com/api/v1/items/21", json={"children": []})
    httpx_mock.add_response(
        url="https://site1.example.com/post", content=b"x", headers={"content-type": "text/plain"}
    )
    counts = await enrich_new_items(repo, [it])
    assert counts["discussions"] == 1


@pytest.mark.db
async def test_concurrency_is_capped_overall_and_per_host(
    repo: Repo, monkeypatch: pytest.MonkeyPatch
) -> None:
    import asyncio

    from aidigest.ingest import fulltext

    items = [
        Item.create(
            source="rss:x", family=Family.INDUSTRY, title=f"same host {n}",
            url=f"https://busy.example.com/p{n}", published_at=NOW,
        )
        for n in range(8)
    ] + [
        Item.create(
            source="rss:x", family=Family.INDUSTRY, title=f"other {n}",
            url=f"https://h{n}.example.com/p", published_at=NOW,
        )
        for n in range(8)
    ]
    await repo.upsert_items(items)
    in_flight = {"all": 0, "max_all": 0}
    per_host: dict[str, int] = {}
    max_host: dict[str, int] = {}

    async def fake_fetch(url: str, *, client: object = None) -> FullText:
        host = httpx.URL(url).host
        in_flight["all"] += 1
        per_host[host] = per_host.get(host, 0) + 1
        in_flight["max_all"] = max(in_flight["max_all"], in_flight["all"])
        max_host[host] = max(max_host.get(host, 0), per_host[host])
        await asyncio.sleep(0.02)
        in_flight["all"] -= 1
        per_host[host] -= 1
        return FullText("skipped")

    monkeypatch.setattr(fulltext, "fetch_full_text", fake_fetch)
    counts = await enrich_new_items(repo, items)
    assert counts["full_text_skipped"] == 16
    assert in_flight["max_all"] == 6
    assert max_host["busy.example.com"] == 2


@pytest.mark.db
async def test_insert_missing_items_never_changes_an_existing_row(repo: Repo) -> None:
    real = _item(1, upvotes=7)
    await repo.upsert_items([real])
    rewritten = real.model_copy(update={"title": "changed", "raw": {"old_page": True}})
    other = _item(2)
    assert await repo.insert_missing_items([rewritten, other]) == 1
    [back] = await repo.get_items_by_ids([real.id])
    assert back.title == real.title and back.raw == real.raw and back.metrics == {"upvotes": 7}
    assert len(await repo.get_items_by_ids([other.id])) == 1


async def test_get_discussions_returns_counts_and_comments(repo: Repo) -> None:
    from aidigest.ingest.enrich_store import get_discussions

    first, second = _item(1), _item(2)
    await repo.upsert_items([first, second])
    comments = [{"author": "a", "text": "A comment.", "points": 2, "depth": 0}]
    await save_discussion(repo, first.id, 40, comments)
    assert await get_discussions(repo, [first.id, second.id]) == {first.id: (40, comments)}
    assert await get_discussions(repo, []) == {}

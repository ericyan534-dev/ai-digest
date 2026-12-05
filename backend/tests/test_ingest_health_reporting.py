"""Per-adapter run reporting: statuses, HTTP codes, and run_ingest persistence."""

from __future__ import annotations

from datetime import UTC, datetime

import httpx
import pytest

from aidigest.flows.pipeline import CriticalSourceError, run_ingest
from aidigest.ingest._health import SourceRun, note_error
from aidigest.ingest.registry import ingest_with_report
from aidigest.ingest.rss import RSSAdapter
from aidigest.models import Family, Item
from aidigest.obs.health_store import recent_source_runs

SINCE = datetime(2026, 6, 1, tzinfo=UTC)
EPOCH = datetime(2000, 1, 1, tzinfo=UTC)


def _item(source: str, n: int) -> Item:
    return Item.create(
        source=source,
        family=Family.COMMUNITY,
        title=f"{source} item {n}",
        url=f"https://example.com/{source}/{n}",
        author=None,
        published_at=SINCE,
        raw_text="body",
    )


class _Fake:
    family = Family.COMMUNITY

    def __init__(self, name: str, n: int = 0, *, note: bool = False, exc: Exception | None = None):
        self.name, self.n, self.note, self.exc = name, n, note, exc

    async def fetch(self, since: datetime) -> list[Item]:
        if self.note:
            note_error("one sub-request failed")
            note_error("second error is ignored")
        if self.exc is not None:
            raise self.exc
        return [_item(self.name, i) for i in range(self.n)]


def _forbidden() -> httpx.HTTPStatusError:
    req = httpx.Request("GET", "https://example.com")
    return httpx.HTTPStatusError("403", request=req, response=httpx.Response(403, request=req))


async def test_report_statuses() -> None:
    ok, partial = _Fake("ok", 2), _Fake("partial", 1, note=True)
    empty, boom = _Fake("empty"), _Fake("boom", exc=_forbidden())
    items, runs = await ingest_with_report(SINCE, adapters=[ok, partial, empty, boom])  # type: ignore[list-item]
    assert {r.source: r.status for r in runs} == {
        "ok": "ok",
        "partial": "partial",
        "empty": "empty",
        "boom": "error",
    }
    assert next(r for r in runs if r.source == "boom").http_status == 403
    assert next(r for r in runs if r.source == "partial").error == "one sub-request failed"
    assert len(items) == 3


async def test_error_only_note_without_items_is_error() -> None:
    _, runs = await ingest_with_report(SINCE, adapters=[_Fake("n", 0, note=True)])  # type: ignore[list-item]
    assert runs[0].status == "error"


async def test_note_error_outside_a_run_is_a_noop() -> None:
    note_error("nobody is listening")
    _, runs = await ingest_with_report(SINCE, adapters=[_Fake("quiet")])  # type: ignore[list-item]
    assert (runs[0].status, runs[0].error) == ("empty", None)


@pytest.mark.httpx_mock(
    assert_all_requests_were_expected=False,
    assert_all_responses_were_requested=False,
    can_send_already_matched_responses=True,
)
async def test_rss_adapter_notes_http_errors(httpx_mock) -> None:  # type: ignore[no-untyped-def]
    url = "https://example.com/feed.xml"
    httpx_mock.add_response(url=url, status_code=429)
    _, runs = await ingest_with_report(
        SINCE, adapters=[RSSAdapter(name="rss:x", url=url, family=Family.INDUSTRY)]
    )
    assert (runs[0].status, runs[0].http_status) == ("error", 429)


@pytest.mark.db
async def test_run_ingest_records_runs_and_raises_on_critical_failure(repo, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    stored = _item("rss:x", 0)
    await repo.upsert_items([stored])
    adapters = [_Fake("hn", exc=RuntimeError("down")), _Fake("rss:x", 2)]
    monkeypatch.setattr("aidigest.ingest.registry.all_adapters", lambda: adapters)

    async def _get_repo():  # type: ignore[no-untyped-def]
        return repo

    async def _no_enrichment(repo, new_items, **kwargs):  # type: ignore[no-untyped-def]
        return {}

    monkeypatch.setattr("aidigest.flows.pipeline.get_repo", _get_repo)
    monkeypatch.setattr("aidigest.flows.pipeline.enrich_new_items", _no_enrichment)
    with pytest.raises(CriticalSourceError):
        await run_ingest()
    rows = await recent_source_runs(repo, since=EPOCH)
    assert {r.source: (r.status, r.items_fetched, r.items_new) for r in rows} == {
        "hn": ("error", 0, 0),
        "rss:x": ("ok", 2, 1),
    }


@pytest.mark.db
async def test_enrichment_failure_still_records_source_runs(repo, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    adapters = [_Fake("hn", exc=RuntimeError("down")), _Fake("rss:x", 2)]
    monkeypatch.setattr("aidigest.ingest.registry.all_adapters", lambda: adapters)

    async def _get_repo():  # type: ignore[no-untyped-def]
        return repo

    async def _database_hiccup(repo, ids):  # type: ignore[no-untyped-def]
        raise ConnectionError("pool timeout")

    monkeypatch.setattr("aidigest.flows.pipeline.get_repo", _get_repo)
    monkeypatch.setattr("aidigest.ingest.enrich_store.items_needing_full_text", _database_hiccup)
    with pytest.raises(CriticalSourceError):  # the critical-source check still runs
        await run_ingest()
    rows = {r.source: r for r in await recent_source_runs(repo, since=EPOCH)}
    assert (rows["hn"].status, rows["rss:x"].status) == ("error", "ok")
    assert rows["fulltext"].status == "error" and "pool timeout" in (rows["fulltext"].error or "")
    assert rows["discussion"].status == "empty"


@pytest.mark.db
async def test_metrics_failure_still_records_source_runs(repo, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    monkeypatch.setattr("aidigest.ingest.registry.all_adapters", lambda: [_Fake("rss:x", 1)])

    async def _get_repo():  # type: ignore[no-untyped-def]
        return repo

    async def _boom(repo, items, *, observed_at):  # type: ignore[no-untyped-def]
        raise ConnectionError("pool timeout")

    async def _no_enrichment(repo, new_items, **kwargs):  # type: ignore[no-untyped-def]
        return {}

    monkeypatch.setattr("aidigest.flows.pipeline.get_repo", _get_repo)
    monkeypatch.setattr("aidigest.ingest.enrich_store.record_metrics", _boom)
    monkeypatch.setattr("aidigest.flows.pipeline.enrich_new_items", _no_enrichment)
    await run_ingest()
    rows = {r.source: r.status for r in await recent_source_runs(repo, since=EPOCH)}
    assert rows == {"rss:x": "ok", "metrics": "error"}


async def test_entries_all_already_stored_is_ok_not_empty() -> None:
    from aidigest.ingest._health import note_known

    class _AllKnown:
        name = "rss:known"
        family = Family.INDUSTRY

        async def fetch(self, since: datetime) -> list[Item]:
            note_known(4)
            return []

    _, runs = await ingest_with_report(SINCE, adapters=[_AllKnown()])
    assert (runs[0].status, runs[0].items_fetched) == ("ok", 4)


async def test_a_quiet_source_with_nothing_at_all_is_still_empty() -> None:
    _, runs = await ingest_with_report(SINCE, adapters=[_Fake("rss:quiet", 0)])
    assert runs[0].status == "empty"


@pytest.mark.db
async def test_run_detail_round_trips_through_the_database(repo) -> None:  # type: ignore[no-untyped-def]
    from aidigest.obs.health_store import record_source_runs

    run = SourceRun(
        source="sitemap:x", started_at=SINCE, duration_ms=1, status="ok", http_status=None,
        error=None, items_fetched=3, detail={"old_pages_skipped": 3},
    )
    await record_source_runs(repo, "r1", [run])
    [back] = await recent_source_runs(repo, since=EPOCH)
    assert back.detail == {"old_pages_skipped": 3}

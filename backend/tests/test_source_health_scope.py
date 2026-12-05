"""Which sources health reporting covers: those configured and enabled now, plus the
internal enrichment rows."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from aidigest.ingest._health import SourceRun
from aidigest.ingest.config import INTERNAL_SOURCES, SourceSpec, monitored_sources
from aidigest.models import Family
from aidigest.obs.health import evaluate, monitored_runs

NOW = datetime(2026, 12, 5, 12, 0, tzinfo=UTC)


@pytest.fixture(autouse=True)
def _registry(monkeypatch: pytest.MonkeyPatch) -> None:
    specs = [
        SourceSpec(name="hn", kind="hn", family=Family.COMMUNITY, critical=True),
        SourceSpec(name="rss:blog", kind="rss", family=Family.INDUSTRY, params={"url": "u"}),
        SourceSpec(name="old", kind="openreview", family=Family.ACADEMIA, enabled=False),
    ]
    monkeypatch.setattr("aidigest.ingest.config.load_sources", lambda path=None: specs)


def _run(source: str, hours_ago: float, status: str = "error", fetched: int = 0) -> SourceRun:
    return SourceRun(
        source=source,
        started_at=NOW - timedelta(hours=hours_ago),
        duration_ms=1,
        status=status,  # type: ignore[arg-type]
        http_status=None,
        error="boom",
        items_fetched=fetched,
    )


def _failing(source: str) -> list[SourceRun]:
    return [_run(source, h) for h in (1, 4, 8)]


def test_monitored_sources_are_enabled_ones_plus_the_internal_rows() -> None:
    assert monitored_sources() == {"hn", "rss:blog"} | INTERNAL_SOURCES
    assert INTERNAL_SOURCES == {"fulltext", "discussion", "metrics"}


def test_a_disabled_source_in_old_history_raises_no_alert() -> None:
    assert evaluate(_failing("old"), now=NOW) == []


def test_a_source_that_no_longer_exists_raises_no_alert() -> None:
    assert evaluate(_failing("gone"), now=NOW) == []


def test_enabled_and_internal_sources_still_alert_and_critical_stays_critical() -> None:
    runs = _failing("hn") + _failing("fulltext") + _failing("metrics") + _failing("old")
    assert [(a.source, a.kind, a.critical) for a in evaluate(runs, now=NOW)] == [
        ("fulltext", "failing", False),
        ("hn", "failing", True),
        ("metrics", "failing", False),
    ]


def test_monitored_runs_drops_retired_sources() -> None:
    runs = _failing("hn") + _failing("gone") + _failing("old")
    assert {r.source for r in monitored_runs(runs)} == {"hn"}

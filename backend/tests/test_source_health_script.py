"""The source_health script: alert de-duplication and state persistence."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

import scripts.source_health as script
from aidigest.ingest._health import SourceRun


def _runs(*, hn_items: int) -> list[SourceRun]:
    now = datetime.now(UTC)

    def run(hours_ago: float, n: int) -> SourceRun:
        return SourceRun(
            source="hn",
            started_at=now - timedelta(hours=hours_ago),
            duration_ms=1,
            status="ok",
            http_status=None,
            error=None,
            items_fetched=n,
        )

    history = [run(36 + 24 * i, 150) for i in range(14)]
    return history + [run(1, hn_items), run(4, hn_items)]


class _FakeRepo:
    def __init__(self) -> None:
        self.state: dict[str, dict] = {}

    async def get_app_state(self, key: str) -> dict | None:
        return self.state.get(key)

    async def save_app_state(self, key: str, value: dict) -> None:
        self.state[key] = value


@pytest.fixture
def wired(monkeypatch: pytest.MonkeyPatch) -> dict:
    repo = _FakeRepo()
    box: dict = {"repo": repo, "runs": _runs(hn_items=0), "sent": [], "ok": True}

    async def _get_repo() -> _FakeRepo:
        return repo

    async def _recent(_repo: object, *, since: datetime) -> list[SourceRun]:
        return box["runs"]

    async def _send(text: str) -> bool:
        box["sent"].append(text)
        return box["ok"]

    monkeypatch.setattr(script, "get_repo", _get_repo)
    monkeypatch.setattr(script, "recent_source_runs", _recent)
    monkeypatch.setattr(script, "send_message", _send)
    return box


async def test_alert_is_sent_once_and_clearing_resets(wired: dict) -> None:
    repo = wired["repo"]
    assert await script._main(24, True) == 0  # critical alert, but --alert exits 0
    assert len(wired["sent"]) == 1
    assert repo.state["health_alert_state"]["alerts"] == [["hn", "silent"]]

    await script._main(24, True)  # same alerts again: no second message
    assert len(wired["sent"]) == 1
    assert repo.state["health_alert_state"]["alerts"] == [["hn", "silent"]]

    wired["runs"] = _runs(hn_items=150)  # recovered
    await script._main(24, True)
    assert len(wired["sent"]) == 1
    assert repo.state["health_alert_state"]["alerts"] == []

    wired["runs"] = _runs(hn_items=0)  # recurrence is announced again
    await script._main(24, True)
    assert len(wired["sent"]) == 2


async def test_failed_send_is_not_recorded_as_sent(wired: dict) -> None:
    wired["ok"] = False
    await script._main(24, True)
    assert len(wired["sent"]) == 1
    assert "health_alert_state" not in wired["repo"].state
    wired["ok"] = True
    await script._main(24, True)  # retried because nothing was recorded
    assert len(wired["sent"]) == 2
    assert wired["repo"].state["health_alert_state"]["alerts"] == [["hn", "silent"]]


async def test_without_alert_flag_critical_exits_two_and_sends_nothing(wired: dict) -> None:
    assert await script._main(24, False) == 2
    assert wired["sent"] == []


def test_report_lists_only_monitored_sources(monkeypatch: pytest.MonkeyPatch) -> None:
    from aidigest.ingest.config import SourceSpec
    from aidigest.models import Family

    specs = [SourceSpec(name="hn", kind="hn", family=Family.COMMUNITY)]
    monkeypatch.setattr("aidigest.ingest.config.load_sources", lambda path=None: specs)
    monkeypatch.setattr("scripts.source_health.load_sources", lambda path=None: specs)
    now = datetime.now(UTC)

    def run(source: str) -> SourceRun:
        return SourceRun(
            source=source, started_at=now - timedelta(hours=1), duration_ms=1, status="error",
            http_status=None, error="boom", items_fetched=0,
        )

    lines = script.report_lines([run("hn"), run("openreview"), run("reddit"), run("discussion")],
                                now=now, hours=24)
    assert [line.split()[0] for line in lines] == ["discussion", "hn"]


def test_report_shows_enabled_sources_with_no_history_as_never_run(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from aidigest.ingest.config import SourceSpec
    from aidigest.models import Family

    specs = [
        SourceSpec(name="hn", kind="hn", family=Family.COMMUNITY),
        SourceSpec(name="rss:new", kind="rss", family=Family.INDUSTRY, params={"url": "u"}),
        SourceSpec(name="off", kind="openreview", family=Family.ACADEMIA, enabled=False),
    ]
    monkeypatch.setattr("aidigest.ingest.config.load_sources", lambda path=None: specs)
    monkeypatch.setattr("scripts.source_health.load_sources", lambda path=None: specs)
    now = datetime.now(UTC)
    run = SourceRun(source="hn", started_at=now - timedelta(hours=1), duration_ms=1, status="ok",
                    http_status=None, error=None, items_fetched=3)
    lines = script.report_lines([run], now=now, hours=24)
    assert [line.split()[0] for line in lines] == ["hn", "rss:new"]
    assert lines[1].endswith("last=never run")
    assert script.report_lines([], now=now, hours=24) == []


def test_report_shows_run_details() -> None:
    now = datetime.now(UTC)
    run = SourceRun(source="hn", started_at=now - timedelta(hours=1), duration_ms=1, status="ok",
                    http_status=None, error=None, items_fetched=3, detail={"old_pages_skipped": 2})
    [line, *_] = script.report_lines([run], now=now, hours=24)
    assert line.endswith("old_pages_skipped=2")

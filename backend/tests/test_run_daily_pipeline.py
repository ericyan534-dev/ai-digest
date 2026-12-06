"""run_daily chooses the pipeline from the flag or the setting, and says which one produced the day."""

from __future__ import annotations

from typing import Any

import pytest

import scripts.run_daily as cli
from aidigest.config import Settings
from aidigest.flows.daily_events import DailyEventsResult
from aidigest.flows.shadow import StageResult
from aidigest.models import DailyDigest, ImportanceTier


def _digest() -> DailyDigest:
    return DailyDigest(
        id="daily-2026-12-05", date="2026-12-05", tldr="t", overall_tier=ImportanceTier.MINOR
    )


def test_the_setting_defaults_to_the_current_pipeline() -> None:
    assert Settings(_env_file=None).daily_pipeline == "legacy"  # type: ignore[call-arg]


async def test_the_events_path_runs_the_event_flow_and_exits_by_its_verdict(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    seen: dict[str, Any] = {}

    async def fake(**kwargs: Any) -> DailyEventsResult:
        seen.update(kwargs)
        return DailyEventsResult(
            path="events",
            date="2026-12-05",
            digest=_digest(),
            stages=[StageResult(name="rank", ok=True, seconds=1.2, cost_usd=0.05)],
            delivered=True,
        )

    async def legacy(**_: Any) -> None:
        raise AssertionError("the current pipeline must not run")

    monkeypatch.setattr(cli, "run_daily_events", fake)
    monkeypatch.setattr(cli, "run_daily", legacy)
    code = await cli._main("2026-12-05", True, True, "events")
    assert code == 0 and seen == {
        "date": "2026-12-05",
        "deliver": True,
        "if_missing": True,
        "allow_past": False,
    }
    out = capsys.readouterr().out
    assert "pipeline: events (2026-12-05)" in out and "rank" in out and "delivered: True" in out


async def test_a_delivery_problem_gives_a_failing_exit_code(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    async def fake(**_: Any) -> DailyEventsResult:
        return DailyEventsResult(
            path="events",
            date="2026-12-05",
            digest=_digest(),
            delivered=False,
            delivery_error="email: HTTPError",
        )

    monkeypatch.setattr(cli, "run_daily_events", fake)
    assert await cli._main("2026-12-05", True, False, "events") == 1
    assert "delivery problem: email: HTTPError" in capsys.readouterr().out


async def test_a_fallback_says_why(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    async def fake(**_: Any) -> DailyEventsResult:
        return DailyEventsResult(
            path="legacy", date="2026-12-05", digest=_digest(), fallback_reason="rank failed"
        )

    monkeypatch.setattr(cli, "run_daily_events", fake)
    assert await cli._main(None, False, False, "events") == 0
    out = capsys.readouterr().out
    assert "pipeline: legacy" in out and "fell back to the current pipeline: rank failed" in out


async def test_the_legacy_path_never_touches_the_event_flow(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def fake_events(**_: Any) -> DailyEventsResult:
        raise AssertionError("the event flow must not run")

    async def fake_daily(*, date: str | None = None, deliver: bool = False) -> DailyDigest:
        return _digest()

    monkeypatch.setattr(cli, "run_daily_events", fake_events)
    monkeypatch.setattr(cli, "run_daily", fake_daily)
    assert await cli._main("2026-12-05", False, False, "legacy") == 0
    assert await cli._main("2026-12-05", False, False) == 0

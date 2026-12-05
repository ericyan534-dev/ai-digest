"""Pure-function tests for the source-health alert rules."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from aidigest.ingest._health import SourceRun
from aidigest.obs.health import HealthAlert, evaluate, should_send

NOW = datetime(2026, 12, 5, 12, 0, tzinfo=UTC)


class _EverySource:
    def __contains__(self, name: object) -> bool:
        return True


@pytest.fixture(autouse=True)
def _monitor_every_source(monkeypatch: pytest.MonkeyPatch) -> None:
    """These rules are tested on made-up source names; which sources are monitored is
    covered in test_source_health_scope.py."""
    monkeypatch.setattr("aidigest.obs.health.monitored_sources", lambda: _EverySource())


def run(source: str, hours_ago: float, fetched: int, status: str = "ok") -> SourceRun:
    return SourceRun(
        source=source,
        started_at=NOW - timedelta(hours=hours_ago),
        duration_ms=10,
        status=status,  # type: ignore[arg-type]
        http_status=None,
        error=None,
        items_fetched=fetched,
    )


def history(source: str, per_day: list[int]) -> list[SourceRun]:
    """One run per day, on each of the 14 days before the 24h window."""
    return [run(source, 36 + 24 * i, n) for i, n in enumerate(per_day)]


def window(source: str, fetched: list[int], status: str = "ok") -> list[SourceRun]:
    return [run(source, 1 + 3 * i, n, status) for i, n in enumerate(fetched)]


def test_quiet_low_volume_source_does_not_alert() -> None:
    runs = history("rss:deepmind", per_day=[0, 2, 0, 0, 1, 0, 0, 0, 3, 0, 0, 0, 1, 0]) + window(
        "rss:deepmind", fetched=[0, 0, 0]
    )
    assert evaluate(runs, now=NOW) == []


def test_high_volume_source_gone_silent_alerts() -> None:
    runs = history("hn", per_day=[150] * 14) + window("hn", fetched=[0, 0, 0])
    assert [(a.source, a.kind, a.critical) for a in evaluate(runs, now=NOW)] == [
        ("hn", "silent", True)
    ]


def test_all_runs_erroring_is_failing_even_without_history() -> None:
    runs = window("openreview", fetched=[0, 0, 0], status="error")
    assert [(a.source, a.kind) for a in evaluate(runs, now=NOW)] == [("openreview", "failing")]


def test_degraded_below_thirty_percent_of_median() -> None:
    runs = history("arxiv", per_day=[200] * 14) + window("arxiv", fetched=[20, 20, 10])
    assert [a.kind for a in evaluate(runs, now=NOW)] == ["degraded"]


def test_never_produced_anything_is_stale() -> None:
    runs = history("rss:nvidia-ai", per_day=[0] * 14) + window(
        "rss:nvidia-ai", fetched=[0, 0, 0]
    )
    assert [a.kind for a in evaluate(runs, now=NOW)] == ["stale"]


def test_two_failed_runs_is_not_failing() -> None:
    runs = window("openreview", fetched=[0, 0], status="error")
    assert evaluate(runs, now=NOW) == []


def test_failing_suppresses_stale() -> None:
    runs = history("x", per_day=[0] * 14) + window("x", fetched=[0, 0, 0], status="error")
    assert [a.kind for a in evaluate(runs, now=NOW)] == ["failing"]


def test_silent_wins_over_degraded() -> None:
    runs = history("rss:x", per_day=[40] * 14) + window("rss:x", fetched=[0])
    assert [a.kind for a in evaluate(runs, now=NOW)] == ["silent"]


def test_healthy_source_and_non_critical_flag() -> None:
    runs = history("rss:x", per_day=[10] * 14) + window("rss:x", fetched=[4, 4, 4])
    assert evaluate(runs, now=NOW) == []
    runs = history("reddit", per_day=[50] * 14) + window("reddit", fetched=[0])
    assert [a.critical for a in evaluate(runs, now=NOW)] == [False]


def _alert(source: str, kind: str = "silent") -> HealthAlert:
    return HealthAlert(source=source, kind=kind, detail="d", critical=False)  # type: ignore[arg-type]


def _state(*pairs: tuple[str, str], hours_ago: float = 1) -> dict:
    return {
        "alerts": [list(p) for p in pairs],
        "sent_at": (NOW - timedelta(hours=hours_ago)).isoformat(),
    }


def test_should_send_first_alerts() -> None:
    assert should_send(None, [_alert("hn")], now=NOW)


def test_should_not_resend_same_set_within_a_day() -> None:
    assert not should_send(_state(("hn", "silent")), [_alert("hn")], now=NOW)


def test_should_resend_same_set_after_a_day() -> None:
    assert should_send(_state(("hn", "silent"), hours_ago=25), [_alert("hn")], now=NOW)


def test_should_send_when_set_changes() -> None:
    previous = _state(("hn", "silent"))
    assert should_send(previous, [_alert("hn"), _alert("arxiv", "degraded")], now=NOW)
    assert should_send(previous, [_alert("hn", "failing")], now=NOW)


def test_should_never_send_empty_set() -> None:
    assert not should_send(None, [], now=NOW)
    assert not should_send(_state(("hn", "silent"), hours_ago=99), [], now=NOW)


def test_new_source_with_only_recent_empty_runs_is_not_stale() -> None:
    assert evaluate(window("rss:new", fetched=[0, 0, 0]), now=NOW) == []


def test_stale_needs_a_week_of_observation() -> None:
    six_days = history("rss:x", per_day=[0] * 5) + window("rss:x", fetched=[0, 0, 0])
    assert evaluate(six_days, now=NOW) == []  # observed ~5.5 days
    eight_days = history("rss:x", per_day=[0] * 7) + window("rss:x", fetched=[0, 0, 0])
    assert [a.kind for a in evaluate(eight_days, now=NOW)] == ["stale"]


def test_enrichment_pseudo_sources_do_not_alert_on_mostly_empty_runs() -> None:
    runs: list[SourceRun] = []
    for source in ("discussion", "fulltext"):
        for day in range(14):
            # Four runs a day, nearly all "empty"; a handful fetch something.
            fetched = 2 if day in (2, 6, 11) else 0
            for slot in range(4):
                runs.append(
                    run(source, 1 + 24 * day + 5 * slot, fetched if slot == 0 else 0,
                        "ok" if fetched and slot == 0 else "empty")
                )
    assert evaluate(runs, now=NOW) == []

"""scripts.ingest: look-back handling."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

import scripts.ingest as script


@pytest.fixture
def calls(monkeypatch: pytest.MonkeyPatch) -> list[datetime | None]:
    seen: list[datetime | None] = []

    async def _run_ingest(*, since: datetime | None = None) -> int:
        seen.append(since)
        return 0

    monkeypatch.setattr(script, "run_ingest", _run_ingest)
    return seen


async def test_default_leaves_the_look_back_to_run_ingest(calls: list[datetime | None]) -> None:
    assert await script._main(None) == 0
    assert calls == [None]


async def test_explicit_hours_pass_a_datetime_that_far_back(calls: list[datetime | None]) -> None:
    await script._main(72)
    since = calls[0]
    assert since is not None
    assert abs((datetime.now(UTC) - since) - timedelta(hours=72)) < timedelta(seconds=30)

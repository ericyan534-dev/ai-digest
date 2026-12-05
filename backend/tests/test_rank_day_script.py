"""rank_day does not erase a written issue unless told to."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta

import pytest

from aidigest.db.repo import Repo
from aidigest.ranking import memory
from aidigest.ranking.models import RankedDay
from scripts import rank_day
from tests.events_fakes import FakeLLM
from tests.ranking_fakes import save_written

DAY = date(2026, 12, 5)
ISSUE = "daily-2026-12-05"


def _day() -> RankedDay:
    end = datetime(2026, 12, 5, 15, 0, tzinfo=UTC)
    return RankedDay(window_start=end - timedelta(hours=36), window_end=end, tier="quiet", slots=[])


@pytest.mark.db
async def test_saving_over_a_written_issue_is_refused(
    repo: Repo, capsys: pytest.CaptureFixture[str]
) -> None:
    await save_written(repo, ISSUE, "daily", _day())
    code = await rank_day.run(repo, FakeLLM({}), DAY, run_model=False, save=True)
    assert code == 2
    assert "--force" in capsys.readouterr().err
    assert await memory.is_written(repo, ISSUE)


@pytest.mark.db
async def test_no_save_and_force_and_unwritten_days_proceed(repo: Repo) -> None:
    await save_written(repo, ISSUE, "daily", _day())
    assert await rank_day.run(repo, FakeLLM({}), DAY, run_model=False, save=False) == 0
    assert await memory.is_written(repo, ISSUE)
    assert await rank_day.run(repo, FakeLLM({}), DAY, run_model=False, save=True, force=True) == 0
    assert not await memory.is_written(repo, ISSUE)
    assert await rank_day.run(repo, FakeLLM({}), DAY, run_model=False, save=True) == 0

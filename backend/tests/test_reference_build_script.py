"""Exit status of scripts/reference_build.py (scripted LLM, test database)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from aidigest.measure.models import ReferenceIssue
from aidigest.measure.store import save_issue
from scripts import reference_build
from tests.measure_fakes import FakeLLM

pytestmark = pytest.mark.db


async def _store_issue(repo, curator: str, days_ago: int) -> None:
    at = datetime.now(UTC).replace(hour=11, minute=0, second=0, microsecond=0) - timedelta(
        days=days_ago
    )
    await save_issue(
        repo,
        ReferenceIssue(
            id=f"{curator}:{at.date().isoformat()}", curator=curator,  # type: ignore[arg-type]
            published_at=at, url=f"https://example.test/{curator}", title=f"{curator} issue",
            raw_text="synthetic body",
        ),
    )


def _wire(monkeypatch, repo, llm: FakeLLM) -> None:
    async def get_repo():
        return repo

    monkeypatch.setattr(reference_build, "get_repo", get_repo)
    monkeypatch.setattr(reference_build, "get_llm", lambda: llm)


_EVENTS = {"events": [{"what": "Lab A shipped a model", "who": [], "url": None, "is_lead": True}]}


async def test_clean_run_exits_zero(repo, monkeypatch, capsys):
    await _store_issue(repo, "ainews", 3)
    await _store_issue(repo, "tldr_ai", 3)
    _wire(monkeypatch, repo, FakeLLM({"reference_extract": _EVENTS,
                                      "reference_group": {"groups": [[0, 1]]}}))
    assert await reference_build._main(2) == 0
    out = capsys.readouterr().out
    assert "FAILED" not in out and "issues ainews=1 tldr_ai=1" in out


async def test_failed_extraction_exits_one(repo, monkeypatch, capsys):
    await _store_issue(repo, "ainews", 3)
    _wire(monkeypatch, repo, FakeLLM({"reference_extract": "not json"}))
    assert await reference_build._main(2) == 1
    out = capsys.readouterr().out
    assert "{'extracted': 0, 'failed': 1}" in out
    assert "FAILED: 1 issue(s) failed extraction" in out


async def test_stopped_window_is_named_and_exits_one(repo, monkeypatch, capsys):
    await _store_issue(repo, "ainews", 3)
    await _store_issue(repo, "tldr_ai", 3)
    _wire(monkeypatch, repo, FakeLLM({"reference_extract": _EVENTS,
                                      "reference_group": "not json"}))
    assert await reference_build._main(2) == 1
    failed_day = (datetime.now(UTC) - timedelta(days=4)).date()  # first window with lines
    out = capsys.readouterr().out
    assert f"FAILED: window {failed_day.isoformat()} could not be built" in out

"""Reference issue persistence against the local test database."""

from __future__ import annotations

from datetime import UTC, date, datetime

import pytest

from aidigest.measure.models import ReferenceEvent, ReferenceIssue
from aidigest.measure.store import (
    get_issue,
    issues_needing_extraction,
    list_events,
    list_issues,
    mark_extract_failed,
    save_events,
    save_issue,
)

pytestmark = pytest.mark.db


def _issue(curator: str, day: int, hour: int = 11) -> ReferenceIssue:
    return ReferenceIssue(
        id=f"{curator}:2026-12-{day:02d}",
        curator=curator,  # type: ignore[arg-type]
        published_at=datetime(2026, 12, day, hour, tzinfo=UTC),
        url=f"https://example.test/{curator}/{day}",
        title=f"Issue {day}",
        raw_text="synthetic body " * 50,
    )


def _event(pos: int, what: str, lead: bool = False) -> ReferenceEvent:
    return ReferenceEvent(
        issue_id="ignored", position=pos, is_lead=lead, what=what, who=["Acme"], url=None
    )


async def test_save_get_and_range(repo):
    await save_issue(repo, _issue("tldr_ai", 3))
    await save_issue(repo, _issue("tldr_ai", 8))
    got = await get_issue(repo, "tldr_ai:2026-12-03")
    assert got is not None and got.title == "Issue 3"
    assert await get_issue(repo, "tldr_ai:2026-12-09") is None
    ids = [i.id for i in await list_issues(repo, since=date(2026, 12, 3), until=date(2026, 12, 3))]
    assert ids == ["tldr_ai:2026-12-03"]


async def test_save_issue_keeps_existing(repo):
    await save_issue(repo, _issue("ainews", 3))
    await save_issue(repo, _issue("ainews", 3).model_copy(update={"title": "changed"}))
    got = await get_issue(repo, "ainews:2026-12-03")
    assert got is not None and got.title == "Issue 3"


async def test_save_events_replaces_and_stamps(repo):
    await save_issue(repo, _issue("tldr_ai", 3))
    await save_issue(repo, _issue("ainews", 3))
    assert {i.id for i in await issues_needing_extraction(repo)} == {
        "tldr_ai:2026-12-03",
        "ainews:2026-12-03",
    }

    first = await save_events(
        repo, "tldr_ai:2026-12-03", [_event(0, "old a", True), _event(1, "old b")]
    )
    assert all(e.id is not None for e in first)
    second = await save_events(repo, "tldr_ai:2026-12-03", [_event(0, "new a", True)])

    events = await list_events(repo, since=date(2026, 12, 3), until=date(2026, 12, 3))
    assert [e.what for e in events] == ["new a"]
    assert events[0].id == second[0].id and events[0].issue_id == "tldr_ai:2026-12-03"
    assert events[0].who == ["Acme"] and events[0].is_lead
    assert [i.id for i in await issues_needing_extraction(repo)] == ["ainews:2026-12-03"]


async def test_failed_extraction_is_not_retried_but_success_clears_it(repo):
    await save_issue(repo, _issue("ainews", 3))
    await mark_extract_failed(repo, "ainews:2026-12-03")
    assert await issues_needing_extraction(repo) == []
    await save_events(repo, "ainews:2026-12-03", [_event(0, "x")])
    assert await issues_needing_extraction(repo) == []

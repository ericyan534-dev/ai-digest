"""Issue memory: what each issue carried and the daily top scores."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta

import pytest

from aidigest.db.repo import Repo
from aidigest.events.models import Event, new_event_id
from aidigest.events.store import create_event
from aidigest.models import Family, Item
from aidigest.ranking import memory
from aidigest.ranking.models import RankedDay, Slot
from tests.ranking_fakes import save_written

NOW = datetime(2026, 12, 1, 9, 0, tzinfo=UTC)


async def _seed_event(repo: Repo, n: int) -> str:
    item = Item(
        id=f"it{n}",
        source="blog:acme",
        family=Family.INDUSTRY,
        url=f"https://example.com/{n}",
        title=f"Title {n}",
        published_at=NOW,
    )
    await repo.upsert_items([item])
    event = Event(
        id=new_event_id(),
        title=f"Event {n}",
        event_type="product",
        topic="agents_tools",
        entities=[],
        event_date=date(2026, 12, 1),
        first_seen_at=NOW,
        last_update_at=NOW,
        primary_item_id=None,
    )
    await create_event(repo, event, item_id=item.id, role="primary", keys=[])
    return event.id


def _day(end: datetime, slots: list[Slot], tier: str = "notable") -> RankedDay:
    return RankedDay(
        window_start=end - timedelta(days=1),
        window_end=end,
        tier=tier,  # type: ignore[arg-type]
        slots=slots,
    )


async def _issue_event_rows(repo: Repo, issue_id: str) -> list[tuple[str, str, int]]:
    async with repo.connection() as conn:
        cur = await conn.execute(
            "SELECT event_id, placement, rank FROM issue_events WHERE issue_id=%s ORDER BY rank",
            (issue_id,),
        )
        return [(r[0], r[1], r[2]) for r in await cur.fetchall()]


@pytest.mark.db
async def test_save_writes_issue_and_slots_and_replaces(repo: Repo) -> None:
    a, b, c = [await _seed_event(repo, i) for i in range(3)]
    day = _day(
        NOW, [Slot(event_id=a, placement="lead", rank=1), Slot(event_id=b, placement="top", rank=2)]
    )
    await memory.save_ranked_day(repo, "daily-2026-12-01", "daily", day)
    assert await _issue_event_rows(repo, "daily-2026-12-01") == [(a, "lead", 1), (b, "top", 2)]
    assert await memory.get_ranked_day(repo, "daily-2026-12-01") == day

    again = _day(NOW, [Slot(event_id=c, placement="lead", rank=1)], tier="quiet")
    await memory.save_ranked_day(repo, "daily-2026-12-01", "daily", again)
    assert await _issue_event_rows(repo, "daily-2026-12-01") == [(c, "lead", 1)]
    assert await memory.get_ranked_day(repo, "daily-2026-12-01") == again


@pytest.mark.db
async def test_get_ranked_day_missing(repo: Repo) -> None:
    assert await memory.get_ranked_day(repo, "daily-2000-01-01") is None


@pytest.mark.db
async def test_last_cutoff(repo: Repo) -> None:
    assert await memory.last_cutoff(repo) is None
    await memory.save_ranked_day(repo, "daily-a", "daily", _day(NOW, []))
    await memory.save_ranked_day(repo, "daily-b", "daily", _day(NOW + timedelta(days=1), []))
    await memory.save_ranked_day(repo, "weekly-a", "weekly", _day(NOW + timedelta(days=9), []))
    assert await memory.last_cutoff(repo) == NOW + timedelta(days=1)
    assert await memory.last_cutoff(repo, "weekly") == NOW + timedelta(days=9)


@pytest.mark.db
async def test_carried_returns_most_recent_placement(repo: Repo) -> None:
    a, b, c = [await _seed_event(repo, i) for i in range(3)]
    d1, d2 = NOW, NOW + timedelta(days=1)
    await save_written(
        repo,
        "daily-1",
        "daily",
        _day(
            d1,
            [Slot(event_id=a, placement="lead", rank=1), Slot(event_id=b, placement="top", rank=2)],
        ),
    )
    await save_written(
        repo, "daily-2", "daily", _day(d2, [Slot(event_id=a, placement="update", rank=1)])
    )
    got = await memory.carried(repo, [a, b, c])
    assert set(got) == {a, b}
    assert (got[a].issue_id, got[a].placement, got[a].at) == ("daily-2", "update", d2)
    assert (got[b].issue_id, got[b].placement) == ("daily-1", "top")
    assert await memory.carried(repo, []) == {}


@pytest.mark.db
async def test_daily_lead_strengths_in_date_order_from_since(repo: Repo) -> None:
    await memory.record_lead_strength(repo, date(2026, 12, 3), 0.7, "notable")
    await memory.record_lead_strength(repo, date(2026, 12, 1), 0.5, "quiet")
    await memory.record_lead_strength(repo, date(2026, 11, 20), 0.9, "breakthrough")
    await memory.record_lead_strength(repo, date(2026, 12, 3), 0.8, "breakthrough")
    got = await memory.daily_lead_strengths(repo, since=date(2026, 12, 1))
    assert got == pytest.approx([0.5, 0.8])


@pytest.mark.db
async def test_before_filters_ignore_later_issues_and_scores(repo: Repo) -> None:
    a = await _seed_event(repo, 0)
    early, late = NOW, NOW + timedelta(days=1)
    await save_written(
        repo, "daily-early", "daily", _day(early, [Slot(event_id=a, placement="lead", rank=1)])
    )
    await save_written(
        repo, "daily-late", "daily", _day(late, [Slot(event_id=a, placement="brief", rank=1)])
    )
    assert (await memory.carried(repo, [a]))[a].issue_id == "daily-late"
    assert (await memory.carried(repo, [a], before=early))[a].issue_id == "daily-early"
    assert await memory.carried(repo, [a], before=early - timedelta(hours=1)) == {}
    assert await memory.last_cutoff(repo) == late
    assert await memory.last_cutoff(repo, before=late) == early
    assert await memory.last_cutoff(repo, before=early) is None

    await memory.record_lead_strength(repo, date(2026, 12, 1), 0.4, "notable")
    await memory.record_lead_strength(repo, date(2026, 12, 2), 0.9, "notable")
    assert await memory.daily_lead_strengths(repo, since=date(2026, 12, 1)) == [
        pytest.approx(0.4), pytest.approx(0.9)
    ]  # fmt: skip
    assert await memory.daily_lead_strengths(
        repo, since=date(2026, 12, 1), before=date(2026, 12, 2)
    ) == [pytest.approx(0.4)]


@pytest.mark.db
async def test_an_event_in_two_slots_is_stored_once_at_its_best_rank(repo: Repo) -> None:
    a = await _seed_event(repo, 0)
    day = _day(
        NOW,
        [Slot(event_id=a, placement="paper", rank=2), Slot(event_id=a, placement="top", rank=1)],
    )
    await save_written(repo, "daily-x", "daily", day)
    assert await _issue_event_rows(repo, "daily-x") == [(a, "top", 1)]
    assert await memory.get_ranked_day(repo, "daily-x") == day


@pytest.mark.db
async def test_issues_never_written_are_not_earlier_coverage(repo: Repo) -> None:
    a = await _seed_event(repo, 0)
    await memory.save_ranked_day(
        repo, "daily-r", "daily", _day(NOW, [Slot(event_id=a, placement="lead", rank=1)])
    )
    assert await memory.carried(repo, [a]) == {}
    assert await memory.placements(repo, [a]) == {}
    assert (await memory.carried(repo, [a], written_only=False))[a].issue_id == "daily-r"
    assert await memory.placements(repo, [a], written_only=False) == {a: {"lead"}}
    await save_written(
        repo, "daily-r", "daily", _day(NOW, [Slot(event_id=a, placement="lead", rank=1)])
    )
    assert (await memory.carried(repo, [a]))[a].issue_id == "daily-r"
    assert await memory.placements(repo, [a]) == {a: {"lead"}}


@pytest.mark.db
async def test_ranking_a_day_again_clears_its_document(repo: Repo) -> None:
    a = await _seed_event(repo, 0)
    day = _day(NOW, [Slot(event_id=a, placement="top", rank=1)])
    await save_written(repo, "daily-r", "daily", day)
    assert (await memory.carried(repo, [a]))[a].issue_id == "daily-r"
    await memory.save_ranked_day(repo, "daily-r", "daily", day)
    async with repo.connection() as conn:
        cur = await conn.execute("SELECT document IS NULL FROM issues WHERE id = 'daily-r'")
        assert await cur.fetchone() == (True,)
    assert await memory.carried(repo, [a]) == {}

"""The events and ranked views leave the reference newsletters' own posts out."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import pytest

from aidigest.events import store
from aidigest.events.models import Event, ItemFacts, Role
from aidigest.measure.models import ConsensusEvent
from aidigest.measure.replay import evaluate
from aidigest.measure.store import save_consensus
from aidigest.measure.views import EventsView, PipelineView, RankedView
from aidigest.models import Family, Item
from aidigest.ranking import memory
from aidigest.ranking.models import RankedDay, Slot
from scripts import baseline_report
from tests.measure_fakes import FakeLLM, match_by_marker

pytestmark = pytest.mark.db

THU = date(2026, 12, 3)
FRI = date(2026, 12, 4)


def _at(d: date, hour: int) -> datetime:
    return datetime(d.year, d.month, d.day, hour, tzinfo=UTC)


async def _consensus(repo, what: str) -> None:
    await save_consensus(
        repo,
        ConsensusEvent(
            id=None, news_date=THU, what=what, curators=["ainews", "tldr_ai"], n_curators=2,
            lead_votes=2, is_consensus_lead=True, first_reference_at=_at(THU, 20),
            member_ids=[], embedding=[1.0] + [0.0] * 1535,
        ),
    )  # fmt: skip


async def _event(repo, eid: str, members: list[tuple[str, str, str, Role]]) -> None:
    """An event from (source, title, fact, role) members, all published Thursday 21:00."""
    items = [
        Item(id=f"{eid}-{k}", source=source, family=Family.COMMUNITY,
             url=f"https://example.test/{eid}/{k}", title=title, published_at=_at(THU, 21),
             fetched_at=_at(THU, 21), raw_text=f"body {eid} {k}")
        for k, (source, title, _, _) in enumerate(members)
    ]  # fmt: skip
    await repo.upsert_items(items)
    await store.save_facts(
        repo,
        [
            ItemFacts(item_id=it.id, relevant=True, kind="report", what=what)
            for it, (_, _, what, _) in zip(items, members, strict=True)
        ],
    )
    event = Event(
        id=eid, title=members[0][2], event_type="funding", topic="business", entities=[],
        event_date=THU, first_seen_at=_at(THU, 21), last_update_at=_at(THU, 21),
        primary_item_id=None,
    )  # fmt: skip
    await store.create_event(repo, event, item_id=items[0].id, role=members[0][3], keys=[])
    for it, (_, _, _, role) in zip(items[1:], members[1:], strict=True):
        await store.attach_item(repo, eid, it.id, role, keys=[])


async def _issue(repo, eid: str) -> None:
    await memory.save_ranked_day(
        repo, "daily-2026-12-04", "daily",
        RankedDay(window_start=_at(THU, 15), window_end=_at(FRI, 15), tier="notable",
                  slots=[Slot(event_id=eid, placement="lead", rank=1)]),
    )  # fmt: skip


def _view(name: str, repo) -> PipelineView:
    return EventsView(repo) if name == "events" else RankedView(repo)


@pytest.mark.parametrize("name", ["events", "ranked"])
async def test_an_event_made_only_of_a_reference_post_is_a_miss(repo, name: str) -> None:
    await _consensus(repo, "Startup raised money #emm")
    await _event(repo, "ev-ref", [
        ("rss:latent-space", "[AINews] Startup raised money #emm",
         "Startup raised money #emm", "primary"),
    ])  # fmt: skip
    await _issue(repo, "ev-ref")
    view = _view(name, repo)
    assert await view.pool(start=_at(THU, 0), end=_at(THU, 23)) == []
    assert view.excluded_reference_posts == 1
    stages = await view.stages(start=_at(THU, 0), end=_at(THU, 23))
    assert stages == {"relevant": [], "in_event": [], "event": []}
    if name == "ranked":
        [issue] = await view.issues(start=_at(THU, 0), end=_at(FRI, 23))
        assert [(c.key, c.matchable) for c in issue.ranked] == [("ev-ref", False)]
        llm = FakeLLM({"match_confirm": match_by_marker})
        [thu] = await evaluate(view, repo, since=THU, until=THU, llm=llm)
        assert (thu.pool_hits, thu.issue_hits, thu.lead_hit) == (0, 0, False)
        assert thu.stage_hits == {"relevant": 0, "in_event": 0, "event": 0}
        assert "match_confirm" not in llm.calls


@pytest.mark.parametrize("name", ["events", "ranked"])
async def test_an_event_with_a_reference_post_counts_through_its_article(repo, name: str) -> None:
    await _consensus(repo, "Startup raised money #emm")
    await _event(repo, "ev-mix", [
        ("rss:latent-space", "[AINews] Busy day", "AINews recap of a busy day", "primary"),
        ("hn", "Startup funding round #emm", "Startup funding round #emm", "report"),
    ])  # fmt: skip
    await _issue(repo, "ev-mix")
    view = _view(name, repo)
    pool = await view.pool(start=_at(THU, 0), end=_at(THU, 23))
    assert [c.title for c in pool] == ["Startup funding round #emm"]
    stages = await view.stages(start=_at(THU, 0), end=_at(THU, 23))
    assert [c.key for c in stages["in_event"]] == ["ev-mix-1"]
    [candidate] = stages["event"]
    if name == "ranked":
        [issue] = await view.issues(start=_at(THU, 0), end=_at(FRI, 23))
        [candidate] = issue.ranked
        assert candidate.matchable
        llm = FakeLLM({"match_confirm": match_by_marker})
        [thu] = await evaluate(view, repo, since=THU, until=THU, llm=llm)
        assert (thu.pool_hits, thu.stage_hits["event"], thu.issue_hits, thu.lead_hit) == (
            1, 1, 1, True
        )  # fmt: skip
    assert candidate.text == "Startup funding round #emm"
    assert "AINews" not in candidate.title + candidate.text
    assert view.mixed_reference_stories == 1
    assert view.excluded_reference_posts == 1


@pytest.mark.parametrize("name", ["events", "ranked"])
async def test_the_report_script_runs_for_the_event_views(
    repo, monkeypatch, tmp_path: Path, capsys, name: str
) -> None:
    await _consensus(repo, "Startup raised money #emm")
    await _event(repo, "ev-mix", [
        ("rss:latent-space", "[AINews] Busy day", "AINews recap of a busy day", "primary"),
        ("hn", "Startup funding round #emm", "Startup funding round #emm", "report"),
    ])  # fmt: skip
    await _issue(repo, "ev-mix")

    async def get_repo():
        return repo

    monkeypatch.setattr(baseline_report, "get_repo", get_repo)
    monkeypatch.setattr(baseline_report, "get_llm",
                        lambda: FakeLLM({"match_confirm": match_by_marker}))  # fmt: skip
    monkeypatch.setattr(baseline_report, "OUT_DIR", tmp_path)
    await baseline_report._main(2, name, FRI + timedelta(days=1))
    written = tmp_path / f"{(FRI + timedelta(days=1)).isoformat()}-{name}.json"
    assert written.is_file()
    payload = written.read_text(encoding="utf-8")
    assert '"excluded_reference_posts"' in payload and '"mixed_reference_stories"' in payload
    if name == "ranked":
        assert '"excluded_reference_posts": 1' in payload
        assert '"mixed_reference_stories": 1' in payload
    assert "wrote" in capsys.readouterr().out


@pytest.mark.parametrize("name", ["events", "ranked"])
async def test_an_event_made_only_of_a_reference_recap_is_not_a_candidate(repo, name: str) -> None:
    await _event(repo, "ev-recap", [
        ("smol.ai", "Busy day in AI #emm", "Startup raised money #emm", "recap"),
    ])  # fmt: skip
    await _issue(repo, "ev-recap")
    view = _view(name, repo)
    stages = await view.stages(start=_at(THU, 0), end=_at(THU, 23))
    assert stages["event"] == []
    if name == "ranked":
        [issue] = await view.issues(start=_at(THU, 0), end=_at(FRI, 23))
        assert [(c.key, c.matchable) for c in issue.ranked] == [("ev-recap", False)]

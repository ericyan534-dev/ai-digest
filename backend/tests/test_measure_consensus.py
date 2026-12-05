"""Consensus windows: grouping reference events across curators and days."""

from __future__ import annotations

from datetime import UTC, date, datetime

import pytest

from aidigest.measure import store
from aidigest.measure.consensus import GROUP_SCHEMA, build_range, build_window
from aidigest.measure.models import ReferenceEvent, ReferenceIssue
from aidigest.measure.store import (
    built_windows,
    list_consensus,
    save_events,
    save_issue,
    unassigned_events,
)
from tests.measure_fakes import FakeLLM, grouping, replies, schema_limits

pytestmark = pytest.mark.db


def test_group_schema_has_no_limits_the_api_rejects():
    assert schema_limits(GROUP_SCHEMA) == []

_HOURS = {"ainews": 6, "tldr_ai": 11}


async def _issue(repo, curator: str, day: int, events: list[tuple[str, bool]]) -> list[int]:
    """Store an extracted issue with events ``(what, is_lead)``; return their ids."""
    issue = ReferenceIssue(
        id=f"{curator}:2026-12-{day:02d}",
        curator=curator,  # type: ignore[arg-type]
        published_at=datetime(2026, 12, day, _HOURS[curator], tzinfo=UTC),
        url=f"https://example.test/{curator}/{day}",
        title=f"{curator} {day}",
        raw_text="synthetic body",
    )
    await save_issue(repo, issue)
    saved = await save_events(
        repo,
        issue.id,
        [
            ReferenceEvent(issue_id=issue.id, position=i, is_lead=lead, what=what)
            for i, (what, lead) in enumerate(events)
        ],
    )
    return [e.id for e in saved if e.id is not None]


async def test_window_groups_across_curators_and_days(repo):
    # ainews:12-04 lead "Qwen 4 released", item "Molmo 3 released";
    # tldr_ai:12-05 lead "Qwen 4 open weights", item "Brave raises"
    a = await _issue(repo, "ainews", 4, [("Qwen 4 released", True), ("Molmo 3 released", False)])
    t = await _issue(repo, "tldr_ai", 5, [("Qwen 4 open weights", True), ("Brave raises", False)])
    llm = FakeLLM({"reference_group": grouping(("Qwen",))})
    events = await build_window(repo, news_date=date(2026, 12, 4), llm=llm)
    qwen = next(e for e in events if e.n_curators == 2)
    assert qwen.news_date == date(2026, 12, 4) and qwen.lead_votes == 2 and qwen.is_consensus_lead
    assert sorted(e.n_curators for e in events) == [2]  # non-lead singletons are not stored
    assert qwen.what == "Qwen 4 released"
    assert qwen.curators == ["ainews", "tldr_ai"]
    assert qwen.first_reference_at == datetime(2026, 12, 4, 6, tzinfo=UTC)
    assert sorted(qwen.member_ids) == sorted([a[0], t[0]])
    assert qwen.embedding is not None and len(qwen.embedding) == 1536
    assert llm.embedded == [("Qwen 4 released", "SEMANTIC_SIMILARITY")]
    assert llm.calls["reference_group"] == 1
    prompt = llm.prompts["reference_group"][0]
    assert "(ainews, 2026-12-04) Qwen 4 released" in prompt
    assert "(tldr_ai, 2026-12-05) Brave raises" in prompt
    # the unstored singletons stay available to later windows
    left = await unassigned_events(repo, since=date(2026, 12, 4), until=date(2026, 12, 5))
    assert sorted(e.what for e in left) == ["Brave raises", "Molmo 3 released"]


async def test_disagreeing_leads_are_both_stored_and_ainews_wins(repo):
    await _issue(repo, "tldr_ai", 4, [("Brave raises $50M", True), ("Other news", False)])
    await _issue(repo, "ainews", 4, [("Gemma 5 released", True), ("Some paper", False)])
    llm = FakeLLM({"reference_group": {"groups": []}})
    events = await build_window(repo, news_date=date(2026, 12, 4), llm=llm)
    assert sorted((e.what, e.n_curators, e.lead_votes) for e in events) == [
        ("Brave raises $50M", 1, 1),
        ("Gemma 5 released", 1, 1),
    ]
    leads = [e.what for e in events if e.is_consensus_lead]
    assert leads == ["Gemma 5 released"]


async def test_lead_prefers_votes_then_curators(repo):
    # "Event one": two curators, one lead vote (TLDR's). "Event two": AINews's lead, alone.
    await _issue(repo, "ainews", 4, [("Event one", False), ("Event two", True)])
    await _issue(repo, "tldr_ai", 4, [("Event one again", True), ("Event three", False)])
    llm = FakeLLM({"reference_group": grouping(("Event one",))})
    events = await build_window(repo, news_date=date(2026, 12, 4), llm=llm)
    # equal lead votes, so more curators wins over the AINews tie-break
    lead = next(e for e in events if e.is_consensus_lead)
    assert lead.what == "Event one" and lead.lead_votes == 1 and lead.n_curators == 2
    assert sum(e.is_consensus_lead for e in events) == 1


async def test_later_report_joins_anchor(repo):
    await _issue(repo, "tldr_ai", 4, [("Kimi K3 released", True)])
    await build_window(repo, news_date=date(2026, 12, 4), llm=FakeLLM())  # one line: no call
    await _issue(repo, "ainews", 5, [("Moonshot ships Kimi K3", False), ("Unrelated", False)])
    llm = FakeLLM({"reference_group": grouping(("Kimi",))})
    events = await build_window(repo, news_date=date(2026, 12, 5), llm=llm)
    assert len(events) == 1
    kimi = events[0]
    assert kimi.news_date == date(2026, 12, 4)
    assert kimi.n_curators == 2 and kimi.curators == ["ainews", "tldr_ai"]
    assert kimi.lead_votes == 1 and kimi.what == "Kimi K3 released"
    assert "(tldr_ai, 2026-12-04) Kimi K3 released" in llm.prompts["reference_group"][0]
    stored = await list_consensus(repo, since=date(2026, 12, 1), until=date(2026, 12, 9))
    assert [e.id for e in stored] == [kimi.id]
    assert await list_consensus(
        repo, since=date(2026, 12, 1), until=date(2026, 12, 9), min_curators=3
    ) == []
    # the anchor's text did not change, so it was not embedded again
    assert llm.embedded == []


async def test_out_of_range_and_repeated_indices_are_ignored(repo):
    await _issue(repo, "ainews", 4, [("Alpha released", True)])
    await _issue(repo, "tldr_ai", 4, [("Alpha shipped", True)])
    llm = FakeLLM({"reference_group": {"groups": [[0, 1, 99, -1, 1], [1, 0], ["x"]]}})
    events = await build_window(repo, news_date=date(2026, 12, 4), llm=llm)
    assert [(e.n_curators, e.lead_votes) for e in events] == [(2, 2)]


async def test_build_range_skips_built_windows(repo):
    await _issue(repo, "ainews", 4, [("Qwen 4 released", True), ("Molmo 3", False)])
    await _issue(repo, "tldr_ai", 5, [("Qwen 4 weights", True), ("Brave raises", False)])
    await _issue(repo, "ainews", 5, [("Brave raised money", True)])
    llm = FakeLLM({"reference_group": grouping(("Qwen",), ("Brave",))})
    assert await build_range(repo, since=date(2026, 12, 4), until=date(2026, 12, 5), llm=llm) == 2
    calls = sum(llm.calls.values())
    assert calls == 1  # the 12-05 window has only anchors left: nothing to group
    events = await list_consensus(repo, since=date(2026, 12, 4), until=date(2026, 12, 5))
    assert sorted((e.news_date.day, e.what, e.n_curators) for e in events) == [
        (4, "Qwen 4 released", 2),
        (5, "Brave raised money", 2),
    ]
    assert [e.what for e in events if e.is_consensus_lead] == [
        "Qwen 4 released", "Brave raised money"
    ]
    assert await build_range(repo, since=date(2026, 12, 4), until=date(2026, 12, 5), llm=llm) == 0
    assert sum(llm.calls.values()) == calls


async def test_build_range_stops_at_a_failed_window_and_resumes_in_order(repo):
    await _issue(repo, "ainews", 4, [("Alpha released", True)])
    await _issue(repo, "tldr_ai", 5, [("Alpha shipped", True), ("Beta shipped", False)])
    await _issue(repo, "ainews", 6, [("Beta released", True)])
    llm = FakeLLM({"reference_group": replies("not json")})
    built = await build_range(repo, since=date(2026, 12, 4), until=date(2026, 12, 6), llm=llm)
    # 12-04 fails, and the later windows are not built: building 12-05 now would
    # consume TLDR's 12-05 Alpha line before the 12-04 window could pair it
    assert built == 0 and llm.calls["reference_group"] == 1
    assert await built_windows(repo, since=date(2026, 12, 1), until=date(2026, 12, 9)) == set()
    assert await list_consensus(repo, since=date(2026, 12, 1), until=date(2026, 12, 9)) == []

    llm.scripts["reference_group"] = grouping(("Alpha",), ("Beta",))
    built = await build_range(repo, since=date(2026, 12, 4), until=date(2026, 12, 6), llm=llm)
    assert built == 3
    events = await list_consensus(repo, since=date(2026, 12, 1), until=date(2026, 12, 9))
    assert sorted((e.news_date.day, e.what, e.n_curators, e.is_consensus_lead) for e in events) == [
        (4, "Alpha released", 2, True),
        (5, "Beta shipped", 2, True),
    ]


async def test_a_failure_while_saving_a_window_stores_nothing(repo, monkeypatch):
    await _issue(repo, "ainews", 4, [("Alpha released", True), ("Gamma", True)])
    await _issue(repo, "tldr_ai", 4, [("Alpha shipped", True), ("Delta", True)])
    real = store._add_members
    calls = {"n": 0}

    async def failing_add_members(conn, consensus_id, member_ids):
        calls["n"] += 1
        if calls["n"] == 2:
            raise RuntimeError("connection lost")
        await real(conn, consensus_id, member_ids)

    monkeypatch.setattr(store, "_add_members", failing_add_members)
    llm = FakeLLM({"reference_group": grouping(("Alpha",))})
    with pytest.raises(RuntimeError, match="connection lost"):
        await build_window(repo, news_date=date(2026, 12, 4), llm=llm)
    assert calls["n"] == 2  # the first event and its members were written, then rolled back
    assert await list_consensus(repo, since=date(2026, 12, 1), until=date(2026, 12, 9)) == []
    assert await built_windows(repo, since=date(2026, 12, 1), until=date(2026, 12, 9)) == set()
    left = await unassigned_events(repo, since=date(2026, 12, 4), until=date(2026, 12, 5))
    assert len(left) == 4


async def test_window_stores_next_day_groups_and_leads_under_their_own_date(repo):
    await _issue(repo, "ainews", 4, [("Alpha released", True)])
    await _issue(repo, "ainews", 5, [("Gamma one", False)])
    await _issue(repo, "tldr_ai", 5, [("Delta lead", True), ("Gamma two", False)])
    llm = FakeLLM({"reference_group": grouping(("Gamma",))})
    events = await build_window(repo, news_date=date(2026, 12, 4), llm=llm)
    got = sorted((e.news_date.day, e.what, e.n_curators, e.lead_votes, e.is_consensus_lead)
                 for e in events)
    assert got == [
        (4, "Alpha released", 1, 1, True),
        (5, "Delta lead", 1, 1, True),  # more lead votes than the Gamma pair
        (5, "Gamma one", 2, 0, False),
    ]
    # the next window sees them as anchors and does not store them again
    llm2 = FakeLLM({"reference_group": {"groups": []}})
    assert await build_window(repo, news_date=date(2026, 12, 5), llm=llm2) == []
    assert llm2.calls["reference_group"] == 0


async def test_anchor_is_re_embedded_when_its_text_changes(repo):
    await _issue(repo, "tldr_ai", 4, [("Kimi K3 now available", True)])
    first = FakeLLM()
    [anchor] = await build_window(repo, news_date=date(2026, 12, 3), llm=first)
    assert anchor.news_date == date(2026, 12, 4) and anchor.what == "Kimi K3 now available"
    # AINews's earlier issue of the same day arrives late; it now comes first
    await _issue(repo, "ainews", 4, [("Moonshot released Kimi K3", True)])
    llm = FakeLLM({"reference_group": grouping(("Kimi",))})
    [kimi] = await build_window(repo, news_date=date(2026, 12, 4), llm=llm)
    assert kimi.id == anchor.id and kimi.what == "Moonshot released Kimi K3"
    assert kimi.n_curators == 2 and kimi.lead_votes == 2
    assert llm.embedded == [("Moonshot released Kimi K3", "SEMANTIC_SIMILARITY")]
    assert kimi.embedding != anchor.embedding

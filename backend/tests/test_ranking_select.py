"""Assembling the ranked day from the events store, with issue memory."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from typing import Any

import pytest
from psycopg.types.json import Jsonb

from aidigest.db.repo import Repo
from aidigest.events import store
from aidigest.events.models import Event, EventType, ItemFacts, Role
from aidigest.llm.ledger import BudgetExceeded
from aidigest.measure.views import RankedView
from aidigest.models import Family, Item
from aidigest.ranking import memory, select, tuning
from aidigest.ranking.models import RankedDay, Slot
from aidigest.ranking.personal import Interests
from aidigest.ranking.signals import Member as SigMember
from tests.ranking_fakes import FakeLLM, event, save_written, shown

END = datetime(2026, 12, 2, 15, 0, tzinfo=UTC)
START = END - timedelta(hours=24)
READER = Interests(
    queries=["reinforcement learning for language models"], mutes=["crypto"], profile_text="R."
)

Member = tuple[str, Role]  # (source, role)


async def _seed(
    repo: Repo,
    eid: str,
    *,
    title: str | None = None,
    at: datetime = START + timedelta(hours=2),
    published: datetime | None = None,
    event_type: EventType = "product",
    members: list[Member] | None = None,
    what: str = "",
    metrics: dict[str, Any] | None = None,
    abstract: str = "",
    types: list[EventType] | None = None,
) -> str:
    """An event first seen at ``at`` with one item per member, all published at ``published``.

    Every member's facts carry ``event_type`` unless ``types`` gives one per member.
    """
    members = members or [("src-a", "primary")]
    when = published or at
    items = [
        Item(
            id=f"{eid}-i{k}",
            source=source,
            family=Family.INDUSTRY,
            url=f"https://example.com/{eid}/{k}",
            title=title or eid,
            published_at=when,
            raw_text=abstract,
            metrics=dict(metrics or {}) if k == 0 else {},
        )
        for k, (source, _) in enumerate(members)
    ]
    await repo.upsert_items(items)
    await store.save_facts(
        repo,
        [
            ItemFacts(
                item_id=it.id,
                relevant=True,
                kind="announcement",
                event_type=types[k] if types else event_type,
                what=what or title or eid,
            )
            for k, it in enumerate(items)
        ],
    )
    event = Event(
        id=eid,
        title=title or eid,
        event_type=event_type,
        topic="other",
        entities=[],
        event_date=when.date(),
        first_seen_at=at,
        last_update_at=at,
        primary_item_id=None,
    )
    await store.create_event(repo, event, item_id=items[0].id, role=members[0][1], keys=[])
    for it, (_, role) in zip(items[1:], members[1:], strict=True):
        await store.attach_item(repo, eid, it.id, role, keys=[])
    return eid


async def _attach(repo: Repo, eid: str, n: int, role: Role, published: datetime) -> None:
    item = Item(
        id=f"{eid}-late{n}",
        source=f"late-{n}",
        family=Family.INDUSTRY,
        url=f"https://example.com/{eid}/late{n}",
        title=f"{eid} later",
        published_at=published,
    )
    await repo.upsert_items([item])
    await store.attach_item(repo, eid, item.id, role, keys=[])


def _wide(n: int) -> list[Member]:
    return [("src-a", "primary"), *[(f"src-{k}", "report") for k in range(1, n)]]


def _paper(n: int) -> list[Member]:
    """A paper from a paper source, reported by ``n - 1`` other sources."""
    return [("arxiv", "primary"), *[(f"src-{k}", "report") for k in range(1, n)]]


def _alphabetical(prompt: str) -> dict[str, Any]:
    titles = shown(prompt)
    return {"order": [titles.index(t) + 1 for t in sorted(titles)], "quiet": False}


def _scripts(**over: Any) -> dict[str, Any]:
    def papers(prompt: str) -> dict[str, Any]:
        titles = shown(prompt, tag="paper", heading="# Papers")
        picks = [{"n": n, "reason": f"Reason {t}."} for n, t in enumerate(titles, start=1)]
        return {"picks": picks, "trend": "A trend.", "trend_papers": [1]}

    base: dict[str, Any] = {
        "event_checklist": {"events": []},
        "rank_list": _alphabetical,
        "personal_rerank": lambda p: {"order": list(range(1, len(shown(p)) + 1))},
        "paper_read": papers,
    }
    base.update(over)
    return base


async def _rank(repo: Repo, llm: FakeLLM | None = None, **kw: Any) -> RankedDay:
    kw.setdefault("interests", READER)
    return await select.rank_window(
        repo, llm=llm or FakeLLM(_scripts()), window_start=START, window_end=END, **kw
    )


def _placements(day: RankedDay, eid: str) -> list[str]:
    return [s.placement for s in day.slots if s.event_id == eid]


# ------------------------------------------------------------------ window
@pytest.mark.db
async def test_empty_window_is_quiet_with_no_model_call(repo: Repo) -> None:
    await _seed(repo, "old", at=START - timedelta(days=3))
    llm = FakeLLM({})
    day = await _rank(repo, llm)
    assert day.tier == "quiet"
    assert day.slots == []
    assert day.status == {"reason": "no events in window"}
    assert sum(llm.calls.values()) == 0
    assert llm.embedded == []


@pytest.mark.db
async def test_carried_lead_returns_only_as_an_update_on_new_primary(repo: Repo) -> None:
    await _seed(repo, "yest", at=START - timedelta(hours=10), members=_wide(3))
    await _seed(repo, "fresh")
    prev = RankedDay(
        window_start=START - timedelta(hours=24),
        window_end=START,
        tier="notable",
        slots=[Slot(event_id="yest", placement="lead", rank=1)],
    )
    await save_written(repo, "daily-2026-12-01", "daily", prev)

    await _attach(repo, "yest", 1, "report", START + timedelta(hours=3))
    await _attach(repo, "yest", 2, "report", START + timedelta(hours=4))
    day = await _rank(repo, run_model=False)
    assert _placements(day, "yest") == []

    await _attach(repo, "yest", 3, "primary", START + timedelta(hours=5))
    day = await _rank(repo, run_model=False)
    assert _placements(day, "yest") == ["update"]
    assert _placements(day, "fresh") == ["lead"]


@pytest.mark.db
async def test_mutes_remove_a_brief_but_never_the_lead(repo: Repo) -> None:
    await _seed(repo, "big", title="Crypto exchange lists a frontier model", members=_wide(6))
    for k in range(6):
        await _seed(repo, f"mid{k}", members=_wide(3))
    await _seed(repo, "weak-muted", title="Crypto agents everywhere")
    await _seed(repo, "weak-kept", title="A small tool update")
    day = await _rank(repo, run_model=False)
    assert _placements(day, "big") == ["lead"]
    assert _placements(day, "weak-muted") == []
    assert _placements(day, "weak-kept") == ["brief"]
    assert day.status["mutes"] == {"crypto": 1}


@pytest.mark.db
async def test_a_widely_covered_paper_is_news_and_a_paper(repo: Repo) -> None:
    await _seed(repo, "wide-paper", event_type="paper", members=_paper(5), abstract="Result.")
    await _seed(
        repo, "narrow-paper", event_type="paper", members=_paper(1), abstract="Another result."
    )
    for k in range(3):
        await _seed(repo, f"news{k}", members=_wide(2))
    llm = FakeLLM(_scripts())
    day = await _rank(repo, llm)

    assert _placements(day, "wide-paper")[0] in ("lead", "top")
    assert "paper" in _placements(day, "wide-paper")
    assert _placements(day, "narrow-paper") == ["paper"]
    notes = {s.event_id: s.note for s in day.slots if s.placement == "paper"}
    assert notes == {"wide-paper": "Reason wide-paper.", "narrow-paper": "Reason narrow-paper."}
    assert sorted(day.papers_trend_ids) == ["narrow-paper", "wide-paper"]
    assert day.status["papers_trend"] == "A trend."
    assert day.status["papers_degraded"] is False
    assert [s.rank for s in day.slots] == list(range(1, len(day.slots) + 1))
    assert day.degraded == []


@pytest.mark.db
async def test_slot_order_and_continuous_ranks(repo: Repo) -> None:
    for k in range(9):
        await _seed(repo, f"e{k}", members=_wide(9 - k))
    day = await _rank(repo, run_model=False)
    order = ["lead", "top", "brief", "paper", "pulse", "update"]
    places = [order.index(s.placement) for s in day.slots]
    assert places == sorted(places)
    assert [s.rank for s in day.slots] == list(range(1, len(day.slots) + 1))
    assert _placements(day, "e0") == ["lead"]
    assert [s.event_id for s in day.slots if s.placement == "top"] == [f"e{k}" for k in range(1, 6)]


async def _fill_lead_top_and_briefs(repo: Repo) -> None:
    for k in range(1 + tuning.TOP_STORIES):
        await _seed(repo, f"news{k}", members=_wide(6))
    for k in range(tuning.BRIEFS):
        await _seed(repo, f"filler{k:02d}", members=_wide(3))


@pytest.mark.db
async def test_pulse_takes_the_most_discussed_unplaced_unmuted_events(repo: Repo) -> None:
    await _fill_lead_top_and_briefs(repo)
    await _seed(repo, "thread", members=[("forum", "discussion")], metrics={"comments": 400})
    await _seed(repo, "quiet-thread", members=[("forum", "discussion")], metrics={"comments": 2})
    await _seed(repo, "crypto-thread", title="Crypto thread", members=[("forum", "discussion")],
                metrics={"comments": 999})  # fmt: skip
    day = await _rank(repo, run_model=False)
    assert [s.event_id for s in day.slots if s.placement == "pulse"] == ["thread", "quiet-thread"]
    assert _placements(day, "crypto-thread") == []
    assert day.status["mutes"] == {"crypto": 1}


@pytest.mark.db
async def test_a_stale_event_cannot_lead(repo: Repo) -> None:
    await _seed(repo, "stale", members=_wide(6),
                published=START - timedelta(hours=tuning.STALE_LEAD_HOURS + 1))  # fmt: skip
    await _seed(repo, "fresh")
    day = await _rank(repo, run_model=False)
    assert _placements(day, "fresh") == ["lead"]
    assert _placements(day, "stale") == ["brief"]
    assert day.status["stale_dropped"] == 1


# ---------------------------------------------------------------- degraded
@pytest.mark.db
async def test_unusable_model_replies_still_give_a_full_day(repo: Repo) -> None:
    await _seed(repo, "paper", event_type="paper", members=_paper(1), abstract="Result.")
    # Enough events to fill the lead, the top stories and the editorial briefs
    # and still leave some for the personal rerank.
    n = 1 + tuning.TOP_STORIES + tuning.BRIEF_EDITORIAL + 2
    for k in range(n):
        await _seed(repo, f"e{k:02d}", members=_wide(n - k))
    llm = FakeLLM(
        {
            "event_checklist": "not json",
            "rank_list": "not json",
            "personal_rerank": "not json",
            "paper_read": "not json",
        }
    )
    day = await _rank(repo, llm)
    assert _placements(day, "e00") == ["lead"]
    assert len([s for s in day.slots if s.placement == "top"]) == tuning.TOP_STORIES
    assert _placements(day, "paper") == ["paper"]
    assert set(day.degraded) == {"checklist", "rank_list", "personal_rerank", "papers"}
    assert day.status["degraded"] == day.degraded
    assert day.status["papers_degraded"] is True


@pytest.mark.db
async def test_budget_errors_propagate_and_nothing_is_saved(repo: Repo) -> None:
    await _seed(repo, "e0")
    llm = FakeLLM(_scripts(event_checklist=BudgetExceeded("spent")))
    with pytest.raises(BudgetExceeded):
        await select.rank_and_save(repo, llm=llm, issue_id="daily-2026-12-02", window_end=END)
    assert await memory.get_ranked_day(repo, "daily-2026-12-02") is None


# ----------------------------------------------------------- model inputs
@pytest.mark.db
async def test_rank_list_is_seeded_by_the_issue_date(repo: Repo) -> None:
    for k in range(5):
        await _seed(repo, f"e{k}")
    first, second = FakeLLM(_scripts()), FakeLLM(_scripts())
    await _rank(repo, first)
    await _rank(repo, second)
    assert first.prompts["rank_list"] == second.prompts["rank_list"]
    assert first.calls["rank_list"] == tuning.RANK_SHUFFLES
    assert {t for _, t in first.embedded} == {tuning.EMBED_TASK_TYPE}
    assert first.embed_batches == [len(READER.queries) + len(READER.mutes)]


@pytest.mark.db
async def test_trailing_reference_excludes_the_scored_events(repo: Repo) -> None:
    await _seed(repo, "old", at=START - timedelta(days=5), members=[("hn", "discussion")],
                metrics={"upvotes": 10})  # fmt: skip
    await _seed(repo, "older", at=START - timedelta(days=tuning.REFERENCE_DAYS + 1),
                members=[("hn", "discussion")], metrics={"upvotes": 7})  # fmt: skip
    # Scored now, but its item was published before the window.
    await _seed(repo, "scored", published=START - timedelta(hours=2),
                members=[("hn", "discussion")], metrics={"upvotes": 999})  # fmt: skip
    ref, fallbacks = await select.trailing_reference(
        repo, window_start=START, as_of=END, exclude_items=["scored-i0"]
    )
    assert ref == {"hn": [10.0]}
    assert fallbacks == 1  # "old" has stored metrics and no snapshot


# ------------------------------------------------------------------ status
@pytest.mark.db
async def test_status_counts_events_sources_and_failures(repo: Repo) -> None:
    await _seed(repo, "a", members=[("src-a", "primary"), ("src-b", "report")])
    await _seed(repo, "b", members=[("src-b", "primary")])
    async with repo.connection() as conn:
        await conn.execute(
            "INSERT INTO source_runs (run_id, source, started_at, status) VALUES "
            "('r', 'broken', %s, 'error'), ('r', 'fine', %s, 'ok'), "
            "('r', 'earlier', %s, 'error')",
            (START + timedelta(hours=1), START + timedelta(hours=1), START - timedelta(days=2)),
        )
    day = await _rank(repo, run_model=False)
    assert day.status["events_considered"] == 2
    assert day.status["sources_contributing"] == 2
    assert day.status["sources_failed"] == ["broken"]


# --------------------------------------------------------- save and view
@pytest.mark.db
async def test_rank_and_save_uses_the_last_cutoff_and_reruns_the_same_day(repo: Repo) -> None:
    cutoff = START + timedelta(hours=1)
    await save_written(
        repo, "daily-2026-12-01", "daily",
        RankedDay(window_start=cutoff - timedelta(days=1), window_end=cutoff, tier="quiet",
                  slots=[]),
    )  # fmt: skip
    await _seed(repo, "before-cutoff", at=START + timedelta(minutes=30))
    await _seed(repo, "after-cutoff", at=START + timedelta(hours=3))
    llm = FakeLLM(_scripts())
    first = await select.rank_and_save(repo, llm=llm, issue_id="daily-2026-12-02", window_end=END)
    assert first.window_start == cutoff
    assert _placements(first, "after-cutoff") == ["lead"]
    assert _placements(first, "before-cutoff") == []

    again = await select.rank_and_save(repo, llm=llm, issue_id="daily-2026-12-02", window_end=END)
    assert [(s.event_id, s.placement) for s in again.slots] == [
        (s.event_id, s.placement) for s in first.slots
    ]
    assert await memory.get_ranked_day(repo, "daily-2026-12-02") == again
    assert await memory.daily_lead_strengths(repo, since=date(2026, 12, 2)) == [
        pytest.approx(again.status["lead_strength"])
    ]
    lead = next(s.event_id for s in again.slots if s.placement == "lead")
    assert again.status["lead_strength"] == pytest.approx(
        again.status["slot_scores"][lead]["strength"], abs=1e-4
    )


@pytest.mark.db
async def test_rank_and_save_defaults_to_a_36_hour_window(repo: Repo) -> None:
    await _seed(repo, "e0")
    day = await select.rank_and_save(
        repo, llm=FakeLLM(_scripts()), issue_id="daily-2026-12-02", window_end=END
    )
    assert day.window_start == END - timedelta(hours=tuning.DEFAULT_WINDOW_HOURS)


@pytest.mark.db
async def test_ranked_view_returns_candidates_in_rank_order(repo: Repo) -> None:
    await _seed(repo, "wide-paper", event_type="paper", members=_paper(5), abstract="Result.")
    for k in range(4):
        await _seed(repo, f"news{k}", members=_wide(4 - k), what=f"Fact {k}.")
    day = await select.rank_and_save(
        repo, llm=FakeLLM(_scripts()), issue_id="daily-2026-12-02", window_end=END
    )
    [issue] = await RankedView(repo).issues(start=START, end=END)
    assert issue.issue_id == "daily-2026-12-02"
    assert issue.created_at == END
    expected = list(dict.fromkeys(s.event_id for s in day.slots))
    assert [c.key for c in issue.ranked] == expected
    news0 = next(c for c in issue.ranked if c.key == "news0")
    assert news0.title == "Fact 0."  # the event's title is its primary item's fact
    assert news0.text == "Fact 0."
    assert RankedView.name == "ranked"


# ------------------------------------------------------------------ as of
async def _snapshot(repo: Repo, item_id: str, at: datetime, metrics: dict[str, Any]) -> None:
    async with repo.connection() as conn:
        await conn.execute(
            "INSERT INTO item_metrics (item_id, observed_at, metrics) VALUES (%s, %s, %s)",
            (item_id, at, Jsonb(metrics)),
        )


@pytest.mark.db
async def test_members_published_after_the_cutoff_do_not_count(repo: Repo) -> None:
    await _seed(repo, "a")
    for k in range(4):
        await _attach(repo, "a", k, "report", END + timedelta(hours=1))
    day = await _rank(repo, run_model=False)
    assert day.status["sources_contributing"] == 1
    breadth = tuning.DEFAULT_AUTHORITY / (tuning.DEFAULT_AUTHORITY + tuning.BREADTH_HALF)
    expected = sum(
        w * v
        for w, v in zip(
            tuning.FUSION_WEIGHTS.values(),
            [breadth, 0.0, 0.0, tuning.DEFAULT_AUTHORITY, tuning.TYPE_PRIOR["product"], 1.0],
            strict=True,
        )
    ) / sum(tuning.FUSION_WEIGHTS.values())
    assert day.status["slot_scores"]["a"]["strength"] == pytest.approx(expected, abs=1e-4)


@pytest.mark.db
async def test_metrics_and_discussions_are_read_as_of_the_cutoff(repo: Repo) -> None:
    await _fill_lead_top_and_briefs(repo)
    await _seed(repo, "late-talk", members=[("forum", "discussion")], metrics={"comments": 900})
    await _snapshot(repo, "late-talk-i0", START + timedelta(hours=1), {"comments": 3})
    await _snapshot(repo, "late-talk-i0", END + timedelta(hours=1), {"comments": 900})
    async with repo.connection() as conn:
        await conn.execute(
            "INSERT INTO item_discussions (item_id, fetched_at, n_comments) VALUES (%s, %s, %s)",
            ("late-talk-i0", END + timedelta(hours=2), 900),
        )
    await _seed(repo, "steady", members=[("forum", "discussion")], metrics={"comments": 10})
    day = await _rank(repo, run_model=False)
    assert [s.event_id for s in day.slots if s.placement == "pulse"] == ["steady", "late-talk"]
    assert day.status["metrics_asof_fallback"] == 1


# ---------------------------------------------------------------- strength
@pytest.mark.db
async def test_top_stories_need_strength_not_just_an_order_place(repo: Repo) -> None:
    await _seed(repo, "lead", members=_wide(6))
    await _seed(repo, "strong", members=_wide(4))
    await _seed(repo, "weak", members=[("src-a", "primary")])
    day = await _rank(repo, run_model=False)
    scores = day.status["slot_scores"]
    assert scores["weak"]["strength"] < tuning.TOP_MIN_STRENGTH <= scores["strong"]["strength"]
    assert _placements(day, "strong") == ["top"]
    assert _placements(day, "weak") == ["brief"]


@pytest.mark.db
async def test_runs_without_the_model_record_no_day_strength(repo: Repo) -> None:
    await _seed(repo, "e0")
    await select.rank_and_save(
        repo, llm=FakeLLM(_scripts()), issue_id="daily-2026-12-02", window_end=END, run_model=False
    )
    assert await memory.daily_lead_strengths(repo, since=date(2026, 1, 1)) == []
    assert await memory.get_ranked_day(repo, "daily-2026-12-02") is not None


# ------------------------------------------------------------ memory edges
async def _merge_yesterdays_lead_into_today(repo: Repo) -> None:
    await _seed(repo, "yest", at=START - timedelta(hours=10))
    await _seed(repo, "today", members=_wide(4))
    await _seed(repo, "other")
    prev = RankedDay(
        window_start=START - timedelta(hours=24),
        window_end=START,
        tier="notable",
        slots=[Slot(event_id="yest", placement="lead", rank=1)],
    )
    await save_written(repo, "daily-2026-12-01", "daily", prev)
    # The merged event keeps one primary, the older one from yesterday.
    await store.merge_events(repo, "today", "yest")


@pytest.mark.db
async def test_a_lead_merged_into_a_new_event_still_counts_as_carried(repo: Repo) -> None:
    await _merge_yesterdays_lead_into_today(repo)
    day = await _rank(repo, run_model=False)
    assert _placements(day, "today") == []
    assert _placements(day, "other") == ["lead"]


@pytest.mark.db
async def test_a_merged_lead_with_a_new_primary_in_the_window_is_an_update(repo: Repo) -> None:
    await _merge_yesterdays_lead_into_today(repo)
    await _attach(repo, "today", 1, "primary", START + timedelta(hours=5))
    day = await _rank(repo, run_model=False)
    assert _placements(day, "today") == ["update"]
    assert _placements(day, "other") == ["lead"]


@pytest.mark.db
async def test_a_mute_hit_on_a_wide_paper_counts_once(repo: Repo) -> None:
    for k in range(1 + tuning.TOP_STORIES):
        await _seed(repo, f"news{k}", members=_wide(8))
    await _seed(repo, "wide", title="Crypto paper", event_type="paper", members=_paper(5))
    day = await _rank(repo, run_model=False)
    assert _placements(day, "wide") == []
    assert day.status["mutes"] == {"crypto": 1}


def test_only_a_paper_may_hold_two_slots() -> None:
    select._check_slots([("a", "top", ""), ("a", "paper", "r")])
    with pytest.raises(RuntimeError):
        select._check_slots([("a", "brief", ""), ("a", "pulse", "")])
    with pytest.raises(RuntimeError):
        select._check_slots([("a", "paper", ""), ("a", "paper", "")])


# -------------------------------------------------------------------- view
@pytest.mark.db
async def test_ranked_view_reads_daily_issues_as_of_their_cutoff(repo: Repo) -> None:
    await _seed(repo, "e", members=[("src-a", "report")], what="Early fact.")
    late = Item(id="e-late", source="src-b", family=Family.INDUSTRY, url="https://example.com/l",
                title="later", published_at=END + timedelta(hours=1))  # fmt: skip
    await repo.upsert_items([late])
    await store.save_facts(
        repo, [ItemFacts(item_id="e-late", relevant=True, kind="announcement", what="Late fact.")]
    )
    await store.attach_item(repo, "e", "e-late", "primary", keys=[])
    one = Slot(event_id="e", placement="lead", rank=1)
    await save_written(
        repo, "daily-2026-12-02", "daily",
        RankedDay(window_start=START, window_end=END, tier="notable", slots=[one]),
    )  # fmt: skip
    await save_written(
        repo, "daily-2026-12-01", "daily",
        RankedDay(window_start=START - timedelta(days=1), window_end=START, tier="quiet",
                  slots=[]),
    )  # fmt: skip
    await save_written(
        repo, "weekly-2026-W49", "weekly",
        RankedDay(window_start=START, window_end=END, tier="notable", slots=[one]),
    )  # fmt: skip
    issues = await RankedView(repo).issues(start=START - timedelta(days=1), end=END)
    assert [i.issue_id for i in issues] == ["daily-2026-12-01", "daily-2026-12-02"]
    assert issues[0].ranked == []
    assert [(c.key, c.title, c.text) for c in issues[1].ranked] == [
        ("e", "Early fact.", "Early fact.")
    ]


@pytest.mark.db
async def test_a_story_that_led_then_updated_cannot_lead_again(repo: Repo) -> None:
    await _seed(repo, "story", at=START - timedelta(hours=40), members=_wide(6))
    await _seed(repo, "fresh")
    for issue_id, end, placement in (
        ("daily-2026-11-30", START - timedelta(hours=24), "lead"),
        ("daily-2026-12-01", START, "update"),
    ):
        await save_written(
            repo, issue_id, "daily",
            RankedDay(window_start=end - timedelta(hours=24), window_end=end, tier="notable",
                      slots=[Slot(event_id="story", placement=placement, rank=1)]),
        )  # fmt: skip
    await _attach(repo, "story", 1, "primary", START + timedelta(hours=5))
    day = await _rank(repo, run_model=False)
    assert _placements(day, "story") == ["update"]
    assert _placements(day, "fresh") == ["lead"]


@pytest.mark.db
async def test_a_past_day_takes_title_type_and_primary_from_its_own_members(repo: Repo) -> None:
    await _seed(repo, "e", title="Early headline", members=[("src-a", "report")])
    late = Item(id="e-late", source="src-b", family=Family.INDUSTRY, url="https://example.com/l",
                title="Later headline", published_at=END + timedelta(hours=1))  # fmt: skip
    await repo.upsert_items([late])
    await store.save_facts(
        repo,
        [ItemFacts(item_id="e-late", relevant=True, kind="announcement",
                   event_type="model_release", what="Later headline")],
    )  # fmt: skip
    await store.attach_item(repo, "e", "e-late", "primary", keys=[])
    async with repo.connection() as conn:
        await conn.execute(
            "UPDATE events SET title = 'Later headline', event_type = 'model_release' "
            "WHERE id = 'e'"
        )
    llm = FakeLLM(_scripts())
    day = await _rank(repo, llm)
    assert _placements(day, "e") == ["lead"]
    [prompt] = llm.prompts["event_checklist"]
    assert shown(prompt) == ["Early headline"]
    assert "type: product" in prompt.rsplit("# Events", 1)[-1]
    assert "Later headline" not in prompt.rsplit("# Events", 1)[-1]


@pytest.mark.db
async def test_rank_window_ignores_unwritten_days_unless_asked(repo: Repo) -> None:
    from aidigest.ranking import select as select_module

    inspected: list[bool] = []
    real = select_module._carried

    async def spy(repo: Repo, ids: list[str], before: Any, *, written_only: bool = True) -> Any:
        inspected.append(written_only)
        return await real(repo, ids, before, written_only=written_only)

    original = select_module._carried
    select_module._carried = spy  # type: ignore[assignment]
    try:
        start = datetime(2026, 12, 1, 9, 0, tzinfo=UTC)
        end = start + timedelta(days=1)
        await select_module.rank_window(
            repo, llm=FakeLLM({}), window_start=start, window_end=end, run_model=False
        )
        await select_module.rank_window(
            repo,
            llm=FakeLLM({}),
            window_start=start,
            window_end=end,
            run_model=False,
            memory_written_only=False,
        )
    finally:
        select_module._carried = original
    assert inspected == [True, False]


# ------------------------------------------------------- types and offering
def _typed(source: str, role: Role, event_type: EventType, hour: int = 0) -> SigMember:
    item = Item(id=f"{source}-{hour}", source=source, family=Family.INDUSTRY,
                url=f"https://example.com/{source}/{hour}", title="t",
                published_at=START + timedelta(hours=hour))  # fmt: skip
    facts = ItemFacts(item_id=item.id, relevant=True, kind="report", event_type=event_type)
    return SigMember(item=item, facts=facts, role=role)


def test_event_type_comes_from_all_members() -> None:
    as_of = select._as_of_type
    essay_and_reports = [
        _typed("src-a", "primary", "opinion"),
        _typed("src-b", "report", "policy", 1),
        _typed("src-c", "report", "policy", 2),
    ]
    assert as_of(essay_and_reports, "opinion") == "policy"
    # Two outlets make it news: never opinion, other when nothing concrete.
    assert as_of([_typed("src-a", "primary", "opinion"), _typed("src-b", "report", "opinion")],
                 "other") == "other"  # fmt: skip
    # One outlet, however many of its items or discussions, stays an opinion.
    one_outlet = [_typed("src-a", "primary", "opinion"), _typed("src-a", "report", "opinion", 1),
                  _typed("forum", "discussion", "opinion", 2)]  # fmt: skip
    assert as_of(one_outlet, "other") == "opinion"
    assert as_of([_typed("src-a", "primary", "opinion"), _typed("src-b", "report", "other")],
                 "opinion") == "other"  # fmt: skip
    # An even split leaves the primary's type standing.
    tie = [_typed("src-a", "primary", "funding", 2), _typed("src-b", "report", "product", 1)]
    assert as_of(tie, "other") == "funding"
    # With no concrete primary, an even split goes to the earliest outlet.
    essay = _typed("src-a", "primary", "opinion")
    split = [
        essay,
        _typed("src-b", "report", "funding", 2),
        _typed("src-c", "report", "product", 1),
    ]
    assert as_of(split, "other") == "product"
    # Recaps do not vote; with no facts at all the stored type stands.
    recap = _typed("digest", "recap", "model_release")
    assert as_of([recap, _typed("src-a", "primary", "funding")], "other") == "funding"
    assert as_of([SigMember(item=recap.item, facts=None, role="primary")], "incident") == "incident"


def test_event_type_ties_go_to_the_higher_authority_source(monkeypatch) -> None:
    monkeypatch.setattr(select, "configured_authority", lambda s: 0.9 if s == "lab" else 0.5)
    tie = [_typed("src-a", "report", "product", 1), _typed("lab", "primary", "funding", 2)]
    assert select._as_of_type(tie, "other") == "funding"


@pytest.mark.db
async def test_an_essay_led_event_with_policy_reports_is_policy(repo: Repo) -> None:
    await _seed(repo, "essay", title="Founder proposes rules",
                members=[("src-a", "primary"), ("src-b", "report"), ("src-c", "report")],
                types=["opinion", "policy", "policy"])  # fmt: skip
    llm = FakeLLM(_scripts())
    await _rank(repo, llm)
    body = llm.prompts["rank_list"][0].rsplit("# Events", 1)[-1]
    assert "title: Founder proposes rules\ntype: policy" in body
    assert "sources carrying it: 3" in body
    assert "independent outlets besides the primary: 2" in body


@pytest.mark.db
async def test_a_paper_from_a_blog_stays_in_the_main_list(repo: Repo) -> None:
    await _seed(repo, "blog-paper", event_type="paper", members=_wide(3), abstract="Result.")
    llm = FakeLLM(_scripts())
    day = await _rank(repo, llm)
    assert _placements(day, "blog-paper") == ["lead"]
    assert llm.calls["paper_read"] == 0
    assert day.papers_trend_ids == []


@pytest.mark.db
async def test_widely_carried_news_outside_the_fused_top_is_offered(repo: Repo) -> None:
    # Single-source releases, each picked up by a recap, outrank the two-source
    # event on fusion; it is offered anyway.
    for k in range(tuning.RANK_LIST_SIZE):
        await _seed(repo, f"single{k:02d}", event_type="model_release",
                    members=[("src-a", "primary"), ("digest", "recap")])  # fmt: skip
    await _seed(repo, "pair", members=[("src-a", "primary"), ("src-b", "report")])
    llm = FakeLLM(_scripts())
    day = await _rank(repo, llm)
    prompt = llm.prompts["rank_list"][0]
    assert "pair" in shown(prompt)
    assert len(shown(prompt)) == tuning.RANK_LIST_SIZE + 1
    assert any("pair" in shown(p) for p in llm.prompts["event_checklist"])
    assert day.status["forced_candidates"] == 1


@pytest.mark.db
async def test_briefs_take_the_model_order_first_then_the_reader(repo: Repo) -> None:
    n = 1 + tuning.TOP_STORIES + tuning.BRIEF_EDITORIAL + 3
    names = [f"a{k:02d}" for k in range(n)]
    for k, name in enumerate(names):
        title = f"{name} crypto" if name == "a07" else name
        # fused order is the reverse of the alphabetical order the model returns
        await _seed(repo, name, title=title, members=_wide(3 + k))
    llm = FakeLLM(_scripts())
    day = await _rank(repo, llm)
    briefs = [s.event_id for s in day.slots if s.placement == "brief"]
    editorial = [x for x in names[1 + tuning.TOP_STORIES :] if x != "a07"]
    assert briefs[: tuning.BRIEF_EDITORIAL] == editorial[: tuning.BRIEF_EDITORIAL]
    assert sorted(briefs[tuning.BRIEF_EDITORIAL :]) == editorial[tuning.BRIEF_EDITORIAL :]
    assert "a07" not in briefs and day.status["mutes"] == {"crypto": 1}
    assert [s.event_id for s in day.slots if s.placement == "lead"] == ["a00"]


def test_type_votes_once_per_outlet_and_discussions_do_not_vote(monkeypatch) -> None:
    monkeypatch.setattr(select, "configured_authority", lambda s: 0.9 if s == "lab" else 0.5)
    as_of = select._as_of_type
    release = _typed("lab", "primary", "model_release")
    threads = [_typed("forum", "discussion", "product", k) for k in range(1, 6)]
    assert as_of([release, *threads], "other") == "model_release"
    one_outlet = [_typed("news", "report", "product", k) for k in range(1, 4)]
    assert as_of([release, *one_outlet], "other") == "model_release"
    # Two outlets (1.0) outweigh the primary (0.9); one (0.5) does not.
    two = [_typed("news", "report", "policy", 1), _typed("wire", "report", "policy", 2)]
    assert as_of([release, *two], "other") == "policy"
    assert as_of([release, two[0]], "other") == "model_release"
    # An event made only of discussion still gets a type from it.
    assert as_of(threads, "other") == "product"


def test_discussions_do_not_force_an_event_onto_the_list() -> None:
    event = Event(id="e", title="t", event_type="product", topic="other", entities=[],
                  event_date=START.date(), first_seen_at=START, last_update_at=START,
                  primary_item_id=None)  # fmt: skip
    talk = [_typed("src-a", "primary", "product"), _typed("forum", "discussion", "product", 1)]
    assert not select._forced(event, talk)
    carried = [_typed("src-a", "primary", "product"), _typed("src-b", "report", "product", 1)]
    assert select._forced(event, carried)


def _discovered(url: str, event_type: EventType, hour: int) -> SigMember:
    item = Item(id=f"d-{hour}", source="rss:techmeme", family=Family.META, url=url, title="t",
                published_at=START + timedelta(hours=hour),
                raw={"via": f"https://www.techmeme.com/p{hour}"})  # fmt: skip
    facts = ItemFacts(item_id=item.id, relevant=True, kind="report", event_type=event_type)
    return SigMember(item=item, facts=facts, role="report")


def test_two_discovered_articles_from_one_publisher_cast_one_type_vote(monkeypatch) -> None:
    monkeypatch.setattr(select, "configured_authority", lambda s: 0.9 if s == "lab" else 0.5)
    as_of = select._as_of_type
    release = _typed("lab", "primary", "model_release")
    same_publisher = [
        _discovered("https://www.bloomberg.com/news/a", "policy", 1),
        _discovered("https://bloomberg.com/news/b", "policy", 2),
    ]
    # One outlet at the discovered-publisher authority (0.6) does not outweigh the primary (0.9).
    assert as_of([release, *same_publisher], "other") == "model_release"
    # Two different publishers (1.2) do.
    two_publishers = [same_publisher[0], _discovered("https://www.reuters.com/x", "policy", 3)]
    assert as_of([release, *two_publishers], "other") == "policy"
    assert select.independent_sources([release, *same_publisher]) == 2
    assert select.independent_sources([release, *two_publishers]) == 3


# ----------------------------------------------------------- news by outlets
def test_type_prior_has_a_floor_by_independent_outlets() -> None:
    from aidigest.ranking.signals import type_prior

    essay = event("e", event_type="opinion")
    one = [_typed("src-a", "primary", "opinion")]
    two = [*one, _typed("src-b", "report", "opinion", 1)]
    three = [*two, _typed("src-c", "report", "opinion", 2)]
    talk = [*one, _typed("forum", "discussion", "opinion", 3)]
    assert type_prior(essay, one) == tuning.TYPE_PRIOR["opinion"]
    assert type_prior(essay, talk) == tuning.TYPE_PRIOR["opinion"]
    assert type_prior(essay, two) >= tuning.TYPE_PRIOR_FLOOR_2 == 0.7
    assert type_prior(essay, three) >= tuning.TYPE_PRIOR_FLOOR_3 == 0.9
    release = event("r", event_type="model_release")
    assert type_prior(release, two) == tuning.TYPE_PRIOR["model_release"]


@pytest.mark.db
async def test_an_all_opinion_event_with_two_outlets_is_other_in_the_day(repo: Repo) -> None:
    await _seed(repo, "proposal", event_type="opinion",
                members=[("src-a", "primary"), ("src-b", "report")])  # fmt: skip
    await _seed(repo, "essay", event_type="opinion")
    llm = FakeLLM(_scripts())
    await _rank(repo, llm)
    body = llm.prompts["rank_list"][0].rsplit("# Events", 1)[-1]
    assert "title: proposal\ntype: other" in body
    assert "title: essay\ntype: opinion" in body


# --------------------------------------------------------- developing stories
async def _old_story(repo: Repo) -> None:
    await _seed(repo, "a-old", at=START - timedelta(days=10), members=[("src-a", "primary")])
    await _seed(repo, "b-fresh")


async def _carry(repo: Repo, eid: str, placement: str) -> None:
    await save_written(
        repo, "daily-2026-11-25", "daily",
        RankedDay(window_start=START - timedelta(days=8), window_end=START - timedelta(days=7),
                  tier="notable", slots=[Slot(event_id=eid, placement=placement, rank=1)]),
    )  # fmt: skip


@pytest.mark.db
async def test_an_old_story_with_new_reports_is_a_developing_candidate(repo: Repo) -> None:
    await _old_story(repo)
    await _attach(repo, "a-old", 1, "report", START + timedelta(hours=3))
    await _attach(repo, "a-old", 2, "report", START + timedelta(hours=4))
    llm = FakeLLM(_scripts())
    day = await _rank(repo, llm)
    assert _placements(day, "a-old") == ["lead"]
    assert day.status["developing"] == 1
    assert day.status["stale_dropped"] == 0
    prompt = llm.prompts["rank_list"][0]
    assert "a-old" in shown(prompt)
    body = prompt.rsplit("# Events", 1)[-1]
    assert "developing: yes, 2 new items in this window" in body
    assert f"date: {(START + timedelta(hours=4)).date().isoformat()}" in body
    assert "A major event at a frontier lab or a key supplier" in prompt
    assert "Judge an event by what happened" in prompt
    assert "An event marked as developing ranks on what is new" in prompt


@pytest.mark.db
async def test_discussion_alone_does_not_bring_an_old_story_back(repo: Repo) -> None:
    await _old_story(repo)
    await _attach(repo, "a-old", 1, "discussion", START + timedelta(hours=3))
    day = await _rank(repo, run_model=False)
    assert _placements(day, "a-old") == []
    assert day.status["developing"] == 0


@pytest.mark.db
async def test_an_old_story_carried_as_a_brief_can_develop(repo: Repo) -> None:
    await _old_story(repo)
    await _carry(repo, "a-old", "brief")
    await _attach(repo, "a-old", 1, "report", START + timedelta(hours=3))
    day = await _rank(repo, run_model=False)
    assert _placements(day, "a-old") != []
    assert day.status["developing"] == 1


@pytest.mark.db
async def test_an_old_lead_comes_back_only_as_an_update_with_a_new_primary(repo: Repo) -> None:
    await _old_story(repo)
    await _carry(repo, "a-old", "lead")
    await _attach(repo, "a-old", 1, "report", START + timedelta(hours=3))
    await _attach(repo, "a-old", 2, "report", START + timedelta(hours=4))
    day = await _rank(repo, run_model=False)
    assert _placements(day, "a-old") == []
    assert day.status["developing"] == 0
    await _attach(repo, "a-old", 3, "primary", START + timedelta(hours=5))
    day = await _rank(repo, run_model=False)
    assert _placements(day, "a-old") == ["update"]
    assert _placements(day, "b-fresh") == ["lead"]

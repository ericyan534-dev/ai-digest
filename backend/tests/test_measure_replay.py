"""Scoring a pipeline against consensus events: the time rule, the funnel, the views."""

from __future__ import annotations

import math
from datetime import UTC, date, datetime, timedelta

import pytest

from aidigest.measure.match import MatchError
from aidigest.measure.metrics import summarize
from aidigest.measure.models import ConsensusEvent
from aidigest.measure.replay import evaluate, render_markdown
from aidigest.measure.store import save_consensus
from aidigest.measure.views import Candidate, IssueView, LegacyView
from aidigest.models import (
    DailyDigest,
    DigestSection,
    Family,
    ImportanceTier,
    Item,
    Story,
    StorySummary,
)
from tests.measure_fakes import FakeLLM, match_by_marker

pytestmark = pytest.mark.db

THU = date(2026, 12, 3)
FRI = date(2026, 12, 4)
SAT = date(2026, 12, 5)


def _at(d: date, hour: int) -> datetime:
    return datetime(d.year, d.month, d.day, hour, tzinfo=UTC)


def _c(key: str, title: str, at: datetime) -> Candidate:
    return Candidate(key=key, title=title, at=at)


class StubView:
    name = "stub"

    def __init__(
        self,
        issues: list[IssueView],
        pool: list[Candidate],
        stages: dict[str, list[Candidate]] | None = None,
    ) -> None:
        self._issues, self._pool, self._stages = issues, pool, stages or {}
        self.asked: list[tuple[datetime, datetime]] = []

    async def issues(self, *, start: datetime, end: datetime) -> list[IssueView]:
        self.asked.append((start, end))
        return [i for i in self._issues if start <= i.created_at <= end]

    async def pool(self, *, start: datetime, end: datetime) -> list[Candidate]:
        return [c for c in self._pool if start <= c.at <= end]

    async def stages(self, *, start: datetime, end: datetime) -> dict[str, list[Candidate]]:
        return {k: [c for c in v if start <= c.at <= end] for k, v in self._stages.items()}


async def _consensus(
    repo, what: str, first: datetime, *, lead: bool = False, n: int = 2
) -> ConsensusEvent:
    return await save_consensus(
        repo,
        ConsensusEvent(
            id=None, news_date=first.date(), what=what,
            curators=["ainews", "tldr_ai"][:n], n_curators=n, lead_votes=n if lead else 0,
            is_consensus_lead=lead, first_reference_at=first, member_ids=[],
            embedding=[1.0] + [0.0] * 1535,
        ),
    )


async def _scenario(repo) -> StubView:
    # consensus lead L first reported Thu 20:00; our issues: Thu 15:00 (L at rank 2),
    # Fri 15:00 (L absent). Consensus event M first reported Thu 20:00; in pool
    # Thu 10:00, in no issue. Consensus event P first reported Sat 20:00, no later issue.
    await _consensus(repo, "Lab released model #ell", _at(THU, 20), lead=True)
    await _consensus(repo, "Startup raised money #emm", _at(THU, 20))
    await _consensus(repo, "Agency issued rule #pee", _at(SAT, 20), lead=True)
    issues = [
        IssueView(issue_id="thu", created_at=_at(THU, 15), ranked=[
            _c("s1", "Other story", _at(THU, 15)),
            _c("s2", "Model release #ell", _at(THU, 15)),
            _c("s3", "Third story", _at(THU, 15)),
        ]),
        IssueView(issue_id="fri", created_at=_at(FRI, 15), ranked=[
            _c("s4", "Friday story", _at(FRI, 15)),
        ]),
    ]
    pool = [
        _c("i1", "Startup funding #emm", _at(THU, 10)),
        _c("i2", "Lab model #ell", _at(THU, 9)),
        _c("i3", "Rule item #pee", _at(SAT, 21)),
    ]
    return StubView(issues, pool, {"in_story": [pool[1]]})


async def test_time_rule_and_funnel(repo):
    llm = FakeLLM({"match_confirm": match_by_marker})
    [thu, *_] = await evaluate(await _scenario(repo), repo, since=THU, until=SAT, llm=llm)
    assert (thu.n_consensus, thu.pool_hits, thu.issue_hits, thu.lead_hit, thu.pending) == (
        2, 2, 1, True, 0
    )
    assert thu.news_date == THU and thu.lead == "Lab released model #ell"
    assert thu.lead_in_pool is True and thu.stage_hits == {"in_story": 1}


async def test_event_with_no_later_issue_is_pending(repo):
    llm = FakeLLM({"match_confirm": match_by_marker})
    days = await evaluate(await _scenario(repo), repo, since=THU, until=SAT, llm=llm)
    assert [d.news_date for d in days] == [THU, FRI, SAT]
    sat = days[2]
    assert (sat.n_consensus, sat.pending, sat.pool_hits) == (0, 1, 0)
    assert sat.lead == "Agency issued rule #pee"
    assert sat.lead_hit is None and sat.lead_in_pool is None
    fri = days[1]
    assert (fri.n_consensus, fri.lead, fri.lead_hit, fri.pending) == (0, None, None, 0)
    s = summarize(days)
    assert (s.days_with_data, s.lead_days, s.coverage, s.lead_hit_rate) == (1, 1, 0.5, 1.0)


async def test_lead_outside_top_k_is_covered_but_not_hit(repo):
    await _consensus(repo, "Lab released model #ell", _at(THU, 20), lead=True)
    ranked = [_c(f"s{i}", f"Story {i}", _at(FRI, 15)) for i in range(3)]
    ranked.append(_c("lead", "Model release #ell", _at(FRI, 15)))
    view = StubView([IssueView(issue_id="fri", created_at=_at(FRI, 15), ranked=ranked)], [])
    llm = FakeLLM({"match_confirm": match_by_marker})
    [thu] = await evaluate(view, repo, since=THU, until=THU, llm=llm)
    assert (thu.issue_hits, thu.lead_hit, thu.lead_in_pool) == (1, False, False)
    assert thu.stage_hits == {}


async def test_only_issues_up_to_the_first_later_issue_are_eligible(repo):
    await _consensus(repo, "Startup raised money #emm", _at(THU, 20))
    early = _at(THU, 20) - timedelta(days=4)  # before the three-day lookback
    view = StubView(
        [
            IssueView(issue_id="early", created_at=early,
                      ranked=[_c("e", "Startup money #emm", early)]),
            IssueView(issue_id="fri", created_at=_at(FRI, 15),
                      ranked=[_c("f", "Something else", _at(FRI, 15))]),
            IssueView(issue_id="sat", created_at=_at(SAT, 15),
                      ranked=[_c("g", "Startup raised #emm", _at(SAT, 15))]),
        ],
        [
            _c("p-late", "Startup #emm", _at(FRI, 16)),  # after I*: outside the interval
        ],
    )
    llm = FakeLLM({"match_confirm": match_by_marker})
    [thu] = await evaluate(view, repo, since=THU, until=THU, llm=llm)
    assert (thu.n_consensus, thu.issue_hits, thu.pool_hits) == (1, 0, 0)
    assert thu.lead is None and thu.lead_hit is None
    # the matcher was never shown the ineligible candidates
    shown = "\n".join(llm.prompts.get("match_confirm", []))
    assert "Startup money" not in shown and "Startup raised #emm" not in shown


async def test_single_curator_events_count_only_as_leads(repo):
    await _consensus(repo, "Lone story #solo", _at(THU, 20), n=1)
    await _consensus(repo, "Lone lead #lone", _at(THU, 8), lead=True, n=1)
    view = StubView(
        [IssueView(issue_id="fri", created_at=_at(FRI, 15),
                   ranked=[_c("x", "Lone lead #lone", _at(FRI, 15)),
                           _c("y", "Lone story #solo", _at(FRI, 15))])],
        [],
    )
    llm = FakeLLM({"match_confirm": match_by_marker})
    [thu] = await evaluate(view, repo, since=THU, until=THU, llm=llm)
    assert (thu.n_consensus, thu.issue_hits, thu.lead_hit) == (0, 0, True)


async def test_render_markdown_has_summary_funnel_days_and_missed_leads(repo):
    await _consensus(repo, "Lab released model #ell", _at(THU, 20), lead=True)
    view = StubView(
        [IssueView(issue_id="fri", created_at=_at(FRI, 15),
                   ranked=[_c("s", "Unrelated", _at(FRI, 15))])],
        [],
        {"in_story": []},
    )
    llm = FakeLLM({"match_confirm": match_by_marker})
    days = await evaluate(view, repo, since=THU, until=FRI, llm=llm)
    md = render_markdown("stub", days, summarize(days))
    assert "stub" in md
    for label in ("Pool", "in_story", "In issue", "Lead in top 3"):
        assert label in md
    assert "Lead in top 5" in render_markdown("stub", days, summarize(days), top_k=5)
    assert "2026-12-03" in md and "2026-12-04" in md
    assert "Missed leads" in md and "Lab released model #ell" in md


def _angled(key: str, title: str, at: datetime, degrees: float) -> Candidate:
    vec = [0.0] * 1536
    vec[0], vec[1] = math.cos(math.radians(degrees)), math.sin(math.radians(degrees))
    return Candidate(key=key, title=title, at=at, embedding=vec)


async def test_a_stage_hit_counts_as_a_pool_hit(repo):
    # "#q7" gives no 3-letter token, so only cosine can shortlist the target in the pool
    await _consensus(repo, "Startup raised money #q7", _at(THU, 20), lead=True)
    near = [_angled(f"n{i}", f"Near story {i}", _at(THU, 10), i) for i in range(10)]
    target = _angled("t", "Seed deal closes #q7", _at(THU, 11), 89)
    view = StubView(
        [IssueView(issue_id="fri", created_at=_at(FRI, 15),
                   ranked=[_c("s", "Unrelated", _at(FRI, 15))])],
        [*near, target],
        {"in_story": [target]},
    )
    llm = FakeLLM({"match_confirm": match_by_marker})
    [thu] = await evaluate(view, repo, since=THU, until=THU, llm=llm)
    assert "Seed deal closes" not in llm.prompts["match_confirm"][0]  # crowded out of the pool
    assert thu.stage_hits == {"in_story": 1}
    assert (thu.pool_hits, thu.lead_in_pool, thu.issue_hits) == (1, True, 0)
    s = summarize([thu])
    assert s.pool_recall == s.stage_recall["in_story"] == 1.0


async def test_inclusive_window_boundaries(repo):
    first = _at(THU, 20)
    await _consensus(repo, "Startup raised money #emm", first)
    view = StubView(
        [
            # created exactly at the first reference: eligible, but not I* (not after it)
            IssueView(issue_id="at", created_at=first,
                      ranked=[_c("a", "Startup money #emm", first)]),
            IssueView(issue_id="fri", created_at=_at(FRI, 15),
                      ranked=[_c("f", "Something else", _at(FRI, 15))]),
        ],
        [_c("p", "Startup #emm", _at(FRI, 15))],  # at == I*.created_at: eligible
    )
    llm = FakeLLM({"match_confirm": match_by_marker})
    [thu] = await evaluate(view, repo, since=THU, until=THU, llm=llm)
    assert (thu.n_consensus, thu.issue_hits, thu.pool_hits, thu.pending) == (1, 1, 1, 0)


async def test_issues_are_fetched_from_the_earliest_first_reference(repo):
    # news date THU, but first reported late on the day before (UTC)
    first = _at(THU, 0) - timedelta(hours=1)
    event = await _consensus(repo, "Startup raised money #emm", first)
    await save_consensus(repo, event.model_copy(update={"news_date": THU}))
    early = first - timedelta(days=3) + timedelta(minutes=30)  # inside the lookback
    view = StubView(
        [
            IssueView(issue_id="early", created_at=early,
                      ranked=[_c("e", "Startup money #emm", early)]),
            IssueView(issue_id="thu", created_at=_at(THU, 15),
                      ranked=[_c("x", "Other", _at(THU, 15))]),
        ],
        [],
    )
    llm = FakeLLM({"match_confirm": match_by_marker})
    [thu] = await evaluate(view, repo, since=THU, until=THU, llm=llm)
    assert view.asked[0][0] <= early
    assert (thu.n_consensus, thu.issue_hits) == (1, 1)


async def test_failed_match_without_an_error_list_raises(repo):
    view = await _scenario(repo)
    llm = FakeLLM({"match_confirm": "not json"})
    with pytest.raises(MatchError):
        await evaluate(view, repo, since=THU, until=THU, llm=llm)
    errors: list[str] = []
    [thu] = await evaluate(view, repo, since=THU, until=THU, llm=llm, errors=errors)
    assert errors and (thu.n_consensus, thu.issue_hits, thu.pool_hits) == (2, 0, 0)


# --------------------------------------------------------------------------- #
# LegacyView
# --------------------------------------------------------------------------- #


def _vec(i: int) -> list[float]:
    v = [0.0] * 1536
    v[i] = 1.0
    return v


def _item(n: int, fetched: datetime, *, embedding: list[float] | None = None) -> Item:
    return Item(
        id=f"item-{n}", source="hn", family=Family.COMMUNITY, url=f"https://example.test/{n}",
        title=f"Item title {n}", published_at=fetched, fetched_at=fetched,
        raw_text="y" * 800 if n == 1 else f"body {n}", embedding=embedding,
    )


def _summary(story_id: str, title: str) -> StorySummary:
    return StorySummary(
        story_id=story_id, title=title, family=Family.INDUSTRY, tier=ImportanceTier.NOTABLE,
        takeaway=f"Takeaway of {title}.", why_it_matters="",
    )


async def test_legacy_view_orders_candidates_by_section_then_summary(repo):
    t = _at(THU, 6)
    await repo.upsert_items([
        _item(1, t, embedding=_vec(3)), _item(2, t + timedelta(hours=1)),
        _item(3, t + timedelta(hours=2)), _item(4, _at(SAT, 6)),
    ])
    await repo.upsert_stories([
        Story(id="s-a", title="A", family=Family.INDUSTRY, item_ids=["item-1", "item-2"]),
        Story(id="s-b", title="B", family=Family.INDUSTRY, item_ids=[]),
        Story(id="s-c", title="C", family=Family.INDUSTRY, item_ids=["item-4"]),
    ])
    await repo.save_daily(DailyDigest(
        id="daily-2026-12-03", date="2026-12-03", tldr="t", overall_tier=ImportanceTier.NOTABLE,
        sections=[
            DigestSection(family=Family.INDUSTRY, heading="One",
                          summaries=[_summary("s-b", "Story B"), _summary("s-a", "Story A")]),
            DigestSection(family=Family.COMMUNITY, heading="Two",
                          summaries=[_summary("s-c", "Story C")]),
        ],
        story_ids=["s-a", "s-b", "s-c"], created_at=_at(THU, 15),
    ))
    await repo.save_daily(DailyDigest(
        id="daily-2026-12-07", date="2026-12-07", tldr="t", overall_tier=ImportanceTier.MINOR,
        created_at=_at(date(2026, 12, 7), 15),
    ))
    view = LegacyView(repo)
    assert view.name == "legacy"
    [issue] = await view.issues(start=_at(THU, 0), end=_at(SAT, 23))
    assert issue.issue_id == "daily-2026-12-03" and issue.created_at == _at(THU, 15)
    assert [c.key for c in issue.ranked] == ["s-b", "s-a", "s-c"]
    a = issue.ranked[1]
    assert a.title == "Story A"
    assert "Takeaway of Story A." in a.text
    assert "Item title 1" in a.text and "Item title 2" in a.text

    pool = await view.pool(start=_at(THU, 0), end=_at(THU, 23))
    assert [c.key for c in pool] == ["item-1", "item-2", "item-3"]
    assert pool[0].text == "y" * 500 and pool[0].at == t
    assert pool[0].embedding is not None and math.isclose(pool[0].embedding[3], 1.0)
    assert pool[1].embedding is None
    stages = await view.stages(start=_at(THU, 0), end=_at(THU, 23))
    assert {k: [c.key for c in v] for k, v in stages.items()} == {
        "in_story": ["item-1", "item-2"]
    }


async def test_evaluate_runs_matches_concurrently_within_the_bound(repo):
    # five news dates, each its own window group; one date's matching fails
    days = [THU + timedelta(days=n) for n in range(5)]
    issues, pool = [], []
    for n, d in enumerate(days):
        marker = "#bad" if n == 2 else f"#d{n}x"
        await _consensus(repo, f"Event of day {n} {marker}", _at(d, 20), lead=True)
        nxt = d + timedelta(days=1)
        issues.append(IssueView(issue_id=f"i{n}", created_at=_at(nxt, 15),
                                ranked=[_c(f"s{n}", f"Story {n} {marker}", _at(nxt, 15))]))
        pool.append(_c(f"p{n}", f"Item {n} {marker}", _at(d, 10)))

    def script(prompt: str) -> object:
        # fail only the calls about day 2's event (its story is also a candidate for
        # later days, which are within the lookback)
        return "not json" if "Event of day 2 #bad" in prompt else match_by_marker(prompt)

    async def run(concurrency: int) -> tuple[list, list[str], FakeLLM]:
        llm = FakeLLM({"match_confirm": script}, delay=0.02)
        errors: list[str] = []
        result = await evaluate(
            StubView(issues, pool), repo, since=days[0], until=days[-1], llm=llm,
            errors=errors, concurrency=concurrency,
        )
        return result, errors, llm

    concurrent, errors, llm = await run(3)
    assert llm.max_in_flight == 3
    assert [(d.issue_hits, d.lead_hit) for d in concurrent] == [
        (1, True), (1, True), (0, False), (1, True), (1, True)
    ]
    assert len(errors) == 2  # day 2's issue and pool calls
    # a strictly sequential run from an empty cache gives the same answer
    async with repo.connection() as conn:
        await conn.execute("DELETE FROM match_cache")
    sequential, errors_seq, llm_seq = await run(1)
    assert llm_seq.max_in_flight == 1
    assert llm_seq.calls["match_confirm"] == llm.calls["match_confirm"]
    assert sequential == concurrent and errors_seq == errors


async def test_a_pair_shared_by_pool_and_stage_is_asked_once(repo):
    await _consensus(repo, "Startup raised money #emm", _at(THU, 20), lead=True)
    item = _c("p", "Startup funding #emm", _at(THU, 10))
    other = _c("o", "Unrelated item", _at(THU, 11))
    view = StubView(
        [IssueView(issue_id="fri", created_at=_at(FRI, 15),
                   ranked=[_c("s", "Unrelated story", _at(FRI, 15))])],
        [item, other],
        {"in_story": [item, other]},
    )
    llm = FakeLLM({"match_confirm": match_by_marker}, delay=0.02)
    [thu] = await evaluate(view, repo, since=THU, until=THU, llm=llm)
    assert (thu.pool_hits, thu.stage_hits, thu.lead_in_pool) == (1, {"in_story": 1}, True)
    shown = [p for p in llm.prompts["match_confirm"] if "Startup funding #emm" in p]
    assert len(shown) == 1  # the stage job found the pool's decision in the cache
    assert llm.calls["match_confirm"] == 2  # the issue call and the pool call

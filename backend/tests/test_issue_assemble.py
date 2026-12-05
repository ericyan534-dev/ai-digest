"""Assembling a ranked day into a stored issue document."""

from __future__ import annotations

import json
from collections.abc import Iterator
from datetime import UTC, date, datetime, timedelta
from itertools import count
from pathlib import Path
from typing import Any

import jsonschema
import pytest

from aidigest.db.repo import Repo
from aidigest.events.models import Event, Role, new_event_id
from aidigest.events.store import create_event
from aidigest.ingest.enrich_store import save_discussion, save_full_text
from aidigest.ingest.fulltext import FullText
from aidigest.issue import assemble, document
from aidigest.issue.document import IssueDocument
from aidigest.llm.ledger import (
    BudgetExceeded,
    DbLedger,
    LLMCall,
    MemoryLedger,
    get_ledger,
    set_ledger,
)
from aidigest.models import Family, Item
from aidigest.ranking import memory
from aidigest.ranking.models import Placement, RankedDay, Slot
from tests.events_fakes import FakeLLM

NOW = datetime(2026, 12, 5, 12, 0, tzinfo=UTC)
ISSUE = "daily-2026-12-05"
_seq = count(1)

TEMPLATES = [
    "{a} released {t} today for everyone to use.",
    "{a} says {t} is fast and cheap to run.",
    "The model ships with open weights and a technical report.",
    "Early testers report that {t} handles long documents well.",
    "{a} published the weights and the training recipe.",
    "Independent benchmark results have not been published yet.",
    "The release follows several months of quiet testing.",
    "Developers can try {t} in the hosted demo right away.",
]


class CostLLM(FakeLLM):
    """A scripted client that records a small cost in the ledger for every call."""

    async def generate_detailed(self, prompt: Any, **kw: Any) -> Any:
        stage = kw.get("stage") or ""
        await get_ledger().record(
            LLMCall(at=datetime.now(UTC), model="fake", stage=stage, cost_usd=0.01)
        )
        return await super().generate_detailed(prompt, **kw)


def _data(prompt: str) -> Any:
    return json.loads(prompt.split("DATA\n", 1)[1].split("\n", 1)[0])


def story(prompt: str) -> dict[str, Any]:
    data = _data(prompt)
    s = data["sentences"]
    return {
        "title": data["event"],
        "points": [
            {"label": "Claim", "text": s[0]["text"], "cites": [s[0]["n"]]},
            {"label": "Numbers", "text": s[1]["text"], "cites": [s[1]["n"]]},
        ],
    }


def lead(prompt: str) -> dict[str, Any]:
    data = _data(prompt)
    s = data["sentences"]
    return {
        "headline": data["event"],
        "title": data["event"],
        "paragraphs": [
            {"text": " ".join([s[0]["text"]] * 8), "cites": [s[0]["n"]]},
            {"text": " ".join([s[3]["text"]] * 8), "cites": [s[3]["n"]]},
        ],
        "caveat": {"text": s[5]["text"], "cites": [s[5]["n"]]},
    }


def briefs(prompt: str) -> dict[str, Any]:
    rows = _data(prompt)
    return {
        "items": [
            {"n": r["n"], "title": r["event"], "cites": [r["sentences"][0]["n"]]} for r in rows
        ]
    }


def scripts(**override: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "story_write": story,
        "lead_candidates": lead,
        "brief_write": briefs,
        "judge": {"best": 1},
        "claim_verify": {"unsupported": []},
    }
    return {**base, **override}


@pytest.fixture(autouse=True)
def ledger() -> Iterator[MemoryLedger]:
    previous = get_ledger()
    fresh = MemoryLedger()
    set_ledger(fresh)
    yield fresh
    set_ledger(previous)


# ------------------------------------------------------------------ seeding
async def seed(
    repo: Repo,
    actor: str,
    thing: str,
    *,
    topic: str = "models",
    sentences: int = 8,
    source: str = "rss:acme",
    role: Role = "primary",
    **item_kw: Any,
) -> Event:
    n = next(_seq)
    item = Item(
        id=f"it{n}",
        source=source,
        family=Family.INDUSTRY,
        url=f"https://site{n}.example.com/post",
        title=f"{actor} {thing}",
        published_at=NOW - timedelta(hours=1),
        **item_kw,
    )
    await repo.upsert_items([item])
    event = Event(
        id=new_event_id(),
        title=f"{actor} releases {thing}",
        event_type="product",
        topic=topic,  # type: ignore[arg-type]
        entities=[actor],
        event_date=date(2026, 12, 5),
        first_seen_at=NOW,
        last_update_at=NOW,
        primary_item_id=item.id,
    )
    await create_event(repo, event, item_id=item.id, role=role, keys=[])
    if sentences:
        text = " ".join(t.format(a=actor, t=thing) for t in TEMPLATES[:sentences])
        await save_full_text(repo, item.id, FullText("ok", text))
    return event


async def save_day(
    repo: Repo,
    slots: list[tuple[Event, Placement]],
    *,
    tier: str = "notable",
    status: dict[str, Any] | None = None,
    notes: dict[str, str] | None = None,
    issue_id: str = ISSUE,
    end: datetime = NOW,
    written: bool = False,
) -> None:
    day = RankedDay(
        window_start=end - timedelta(days=1),
        window_end=end,
        tier=tier,  # type: ignore[arg-type]
        slots=[
            Slot(event_id=e.id, placement=p, rank=n, note=(notes or {}).get(e.id, ""))
            for n, (e, p) in enumerate(slots, start=1)
        ],
        status=status or {},
    )
    await memory.save_ranked_day(repo, issue_id, "daily", day)
    if written:
        async with repo.connection() as conn:
            await conn.execute(
                "UPDATE issues SET document = '{}'::jsonb WHERE id = %s", (issue_id,)
            )


def validate_against_schema(doc: IssueDocument) -> None:
    schema = json.loads(
        Path(document.__file__)
        .parent.joinpath("schema", "issue.v2.json")
        .read_text(encoding="utf-8")
    )
    jsonschema.validate(doc.to_dict(), schema)


# -------------------------------------------------------------------- tests
@pytest.mark.db
async def test_full_day_is_assembled_in_display_order(repo: Repo) -> None:
    lead_ev = await seed(repo, "Acme", "Orion")
    top1 = await seed(repo, "Zento", "Kite", topic="models")
    top2 = await seed(repo, "Bolt", "Flux", topic="agents_tools")
    brief1 = await seed(repo, "Cobalt", "Prism", topic="models")
    brief2 = await seed(repo, "Delta", "Quill", topic="research")
    paper1 = await seed(
        repo,
        "Skipping softmax",
        "tokens",
        source="arxiv",
        sentences=0,
        raw={"arxiv_id": "2612.00001"},
        raw_text="We skip the softmax step for most tokens in the model. Training cost drops sharply as a result.",
    )
    paper2 = await seed(
        repo,
        "Learning to learn",
        "agents",
        source="arxiv",
        sentences=0,
        raw={"arxiv_id": "2612.00002"},
        raw_text="We study experiential knowledge in agents that learn from feedback over time.",
    )
    pulse = await seed(
        repo,
        "Hacker",
        "thread",
        source="hn",
        sentences=0,
        metrics={"upvotes": 979, "comments": 240},
    )
    assert pulse.primary_item_id is not None
    await save_discussion(
        repo,
        pulse.primary_item_id,
        240,
        [
            {
                "author": "a",
                "text": "This is the most useful release in months for local use.",
                "points": 5,
                "depth": 0,
            }
        ],
    )
    upd = await seed(repo, "Echo", "Lyra", topic="infrastructure")
    notes = {
        paper1.id: "Cuts compute by skipping the softmax step for most tokens.",
        paper2.id: "Matches your interest in Quasar benchmarks.",
    }
    await save_day(
        repo,
        [
            (lead_ev, "lead"),
            (top1, "top"),
            (top2, "top"),
            (brief1, "brief"),
            (brief2, "brief"),
            (paper1, "paper"),
            (paper2, "paper"),
            (pulse, "pulse"),
            (upd, "update"),
        ],
        status={
            "events_considered": 40,
            "sources_used": 9,
            "sources_failed": ["rss:x"],
            "papers_trend": "Several papers cut compute by skipping softmax for most tokens. Quasar proved everything.",
            "papers_degraded": True,
        },
        notes=notes,
    )
    llm = CostLLM(scripts())
    doc = await assemble.build_issue(repo, llm=llm, issue_id=ISSUE)

    assert doc.lead is not None and doc.lead.title == "Acme releases Orion" and doc.lead.rank == 1
    assert doc.headline == "Acme releases Orion" and doc.lead.kind == "lead"
    assert [s.key for s in doc.sections] == [
        "top",
        "models",
        "research",
        "papers",
        "community",
        "updates",
    ]
    assert [i.title for i in document.all_items(doc)] == [
        "Acme releases Orion",
        "Zento releases Kite",
        "Bolt releases Flux",
        "Cobalt releases Prism",
        "Delta releases Quill",
        "Skipping softmax releases tokens",
        "Learning to learn releases agents",
        "Hacker releases thread",
        "Echo releases Lyra",
    ]
    document.validate_ranks(doc)
    by_key = {s.key: s for s in doc.sections}
    assert [i.kind for i in by_key["top"].items] == ["top", "top"]
    assert all(len(i.points) == 2 and i.points[0].cites for i in by_key["top"].items)
    assert (
        by_key["models"].items[0].kind == "brief"
        and by_key["research"].items[0].topic == "research"
    )
    papers = by_key["papers"]
    assert papers.intro == "Several papers cut compute by skipping softmax for most tokens."
    assert [i.reason for i in papers.items] == [notes[paper1.id], ""]
    assert papers.items[0].meta == "arXiv 2612.00001"
    pulse_item = by_key["community"].items[0]
    assert pulse_item.points[0].label == "Top comment" and pulse_item.caveat == ""
    assert pulse_item.meta == "979 points, 240 comments on Hacker News"
    assert by_key["updates"].items[0].kind == "update"

    assert doc.id == ISSUE and doc.date == date(2026, 12, 5) and doc.number == 1
    assert doc.tier == "notable" and doc.quiet is False and doc.published_at is None
    assert doc.preheader == "Zento releases Kite; Bolt releases Flux"
    assert doc.status.events_considered == 40 and doc.status.sources_used == 9
    assert doc.status.sources_failed == ["rss:x"] and "papers_degraded" in doc.status.degraded
    assert doc.model == "fake"
    assert doc.cost_usd == pytest.approx(0.01 * sum(llm.calls.values()))
    validate_against_schema(doc)


@pytest.mark.db
async def test_all_lead_candidates_failing_promotes_the_first_top_story(repo: Repo) -> None:
    lead_ev = await seed(repo, "Acme", "Orion")
    top1 = await seed(repo, "Zento", "Kite")
    top2 = await seed(repo, "Bolt", "Flux")
    await save_day(repo, [(lead_ev, "lead"), (top1, "top"), (top2, "top")])

    def bad_lead(prompt: str) -> dict[str, Any]:
        return {**lead(prompt), "paragraphs": [{"text": "Nothing.", "cites": [99]}] * 2}

    doc = await assemble.build_issue(
        repo,
        llm=FakeLLM(scripts(lead_candidates=bad_lead, story_write=story_except("Acme"))),
        issue_id=ISSUE,
    )
    assert doc.lead is not None and doc.lead.title == "Zento releases Kite"
    assert doc.headline == "Zento releases Kite" and doc.lead.rank == 1 and doc.lead.kind == "lead"
    assert len(doc.lead.paragraphs) == 2 and doc.lead.points == []
    assert "lead_promoted" in doc.status.degraded
    titles = [i.title for i in document.all_items(doc)]
    assert titles == ["Zento releases Kite", "Bolt releases Flux", "Acme releases Orion"]
    assert [i.kind for i in document.all_items(doc)] == ["lead", "top", "brief"]
    document.validate_ranks(doc)


@pytest.mark.db
async def test_a_thin_pack_becomes_a_brief(repo: Repo) -> None:
    lead_ev = await seed(repo, "Acme", "Orion")
    thin = await seed(repo, "Zento", "Kite", sentences=2)
    await save_day(repo, [(lead_ev, "lead"), (thin, "top")])
    doc = await assemble.build_issue(repo, llm=FakeLLM(scripts()), issue_id=ISSUE)
    assert f"thin:{thin.id}" in doc.status.degraded
    kinds = {i.title: i.kind for i in document.all_items(doc)}
    assert kinds == {"Acme releases Orion": "lead", "Zento releases Kite": "brief"}


@pytest.mark.db
async def test_a_thin_lead_is_not_written_as_lead(repo: Repo) -> None:
    thin = await seed(repo, "Acme", "Orion", sentences=2)
    top = await seed(repo, "Zento", "Kite")
    await save_day(repo, [(thin, "lead"), (top, "top")])
    doc = await assemble.build_issue(repo, llm=FakeLLM(scripts()), issue_id=ISSUE)
    assert f"thin:{thin.id}" in doc.status.degraded and "lead_promoted" in doc.status.degraded
    assert doc.lead is not None and doc.lead.title == "Zento releases Kite"


@pytest.mark.db
async def test_quiet_day_has_no_lead_and_a_quiet_headline(repo: Repo) -> None:
    a = await seed(repo, "Acme", "Orion")
    b = await seed(repo, "Zento", "Kite")
    await save_day(repo, [(a, "lead"), (b, "brief")], tier="quiet")
    llm = FakeLLM(scripts())
    doc = await assemble.build_issue(repo, llm=llm, issue_id=ISSUE)
    assert doc.lead is None and doc.quiet is True and doc.tier == "quiet"
    assert llm.calls["lead_candidates"] == 0
    assert doc.headline == "Quiet day: " + document.all_items(doc)[0].title
    document.validate_ranks(doc)
    validate_against_schema(doc)


@pytest.mark.db
async def test_empty_ranked_day_is_a_valid_empty_document(repo: Repo) -> None:
    await save_day(repo, [], tier="quiet", status={"events_considered": 3, "sources_used": 2})
    llm = FakeLLM(scripts())
    doc = await assemble.build_issue(repo, llm=llm, issue_id=ISSUE)
    assert doc.headline == "Quiet day" and doc.lead is None and doc.sections == []
    assert doc.preheader == "" and doc.status.events_considered == 3
    assert sum(llm.calls.values()) == 0
    validate_against_schema(doc)


@pytest.mark.db
async def test_ranks_are_renumbered_after_drops(repo: Repo) -> None:
    a = await seed(repo, "Acme", "Orion")
    b = await seed(repo, "Zento", "Kite", topic="research")
    c = await seed(repo, "Bolt", "Flux", topic="models")
    await save_day(repo, [(a, "brief"), (b, "brief"), (c, "brief")])

    def partial(prompt: str) -> dict[str, Any]:
        rows = [r for r in _data(prompt) if r["event"] != "Zento releases Kite"]
        return briefs_from(rows)

    def briefs_from(rows: list[dict[str, Any]]) -> dict[str, Any]:
        return {
            "items": [
                {"n": r["n"], "title": r["event"], "cites": [r["sentences"][0]["n"]]} for r in rows
            ]
        }

    doc = await assemble.build_issue(
        repo, llm=FakeLLM(scripts(brief_write=partial)), issue_id=ISSUE
    )
    assert f"brief_dropped:{b.id}" in doc.status.degraded
    assert [i.rank for i in document.all_items(doc)] == [1, 2]
    assert [i.title for i in document.all_items(doc)] == [
        "Acme releases Orion",
        "Bolt releases Flux",
    ]
    document.validate_ranks(doc)


@pytest.mark.db
async def test_unusable_support_check_is_recorded_once(repo: Repo) -> None:
    a = await seed(repo, "Acme", "Orion")
    b = await seed(repo, "Zento", "Kite")
    await save_day(repo, [(a, "lead"), (b, "top")])
    doc = await assemble.build_issue(
        repo, llm=FakeLLM(scripts(claim_verify="nope")), issue_id=ISSUE
    )
    assert doc.status.degraded.count("verify_unavailable") == 1
    assert doc.lead is not None


@pytest.mark.db
async def test_saved_document_round_trips_from_the_database(repo: Repo) -> None:
    a = await seed(repo, "Acme", "Orion")
    b = await seed(repo, "Zento", "Kite")
    await save_day(repo, [(a, "lead"), (b, "top")])
    doc = await assemble.build_issue(repo, llm=FakeLLM(scripts()), issue_id=ISSUE)
    assert await assemble.load_document(repo, ISSUE) is None
    await assemble.save_document(repo, doc)
    assert await assemble.load_document(repo, ISSUE) == doc
    async with repo.connection() as conn:
        cur = await conn.execute(
            "SELECT document->>'schema', document->>'id' FROM issues WHERE id = %s", (ISSUE,)
        )
        assert await cur.fetchone() == ("aidigest.issue/2", ISSUE)
    with pytest.raises(LookupError):
        await assemble.save_document(repo, doc.model_copy(update={"id": "daily-2000-01-01"}))


@pytest.mark.db
async def test_issue_number_counts_earlier_daily_issues(repo: Repo) -> None:
    a = await seed(repo, "Acme", "Orion")
    await save_day(repo, [], issue_id="daily-2026-12-03", end=NOW - timedelta(days=2))
    await save_day(repo, [], issue_id="daily-2026-12-04", end=NOW - timedelta(days=1))
    await save_day(repo, [(a, "brief")])
    doc = await assemble.build_issue(repo, llm=FakeLLM(scripts()), issue_id=ISSUE)
    assert doc.number == 3


@pytest.mark.db
async def test_missing_day_and_bad_id(repo: Repo) -> None:
    with pytest.raises(LookupError):
        await assemble.build_issue(repo, llm=FakeLLM(scripts()), issue_id="daily-2000-01-01")
    with pytest.raises(ValueError):
        await assemble.build_issue(repo, llm=FakeLLM(scripts()), issue_id="weekly-2026-W49")


@pytest.mark.db
async def test_budget_errors_propagate_and_nothing_is_saved(repo: Repo) -> None:
    a = await seed(repo, "Acme", "Orion")
    b = await seed(repo, "Zento", "Kite")
    await save_day(repo, [(a, "lead"), (b, "top")])
    llm = FakeLLM(scripts(story_write=BudgetExceeded("limit")))
    with pytest.raises(BudgetExceeded):
        await assemble.build_issue(repo, llm=llm, issue_id=ISSUE)
    assert await assemble.load_document(repo, ISSUE) is None


@pytest.mark.db
async def test_writer_failures_fall_back_to_briefs(repo: Repo) -> None:
    a = await seed(repo, "Acme", "Orion")
    b = await seed(repo, "Zento", "Kite")
    await save_day(repo, [(a, "lead"), (b, "top")])
    llm = FakeLLM(scripts(story_write="not json", lead_candidates="not json"))
    doc = await assemble.build_issue(repo, llm=llm, issue_id=ISSUE)
    assert doc.lead is None and [i.kind for i in document.all_items(doc)] == ["brief", "brief"]
    assert doc.headline == document.all_items(doc)[0].title


@pytest.mark.db
async def test_script_summary_lists_headline_items_and_degraded_steps(repo: Repo) -> None:
    from scripts import write_issue

    a = await seed(repo, "Acme", "Orion")
    b = await seed(repo, "Zento", "Kite")
    await save_day(repo, [(a, "lead"), (b, "top")])
    doc = await assemble.build_issue(repo, llm=FakeLLM(scripts()), issue_id=ISSUE)
    text = write_issue.summary(doc)
    assert "headline: Acme releases Orion" in text and "Top stories:" in text
    assert "  02 Zento releases Kite" in text and "degraded: none" in text


@pytest.mark.db
async def test_db_ledger_sums_spend_for_one_run(repo: Repo) -> None:
    from aidigest.llm.ledger import run_scope

    db = DbLedger(repo)
    with run_scope("run-a"):
        await db.record(LLMCall(at=NOW, model="m", cost_usd=0.25))
        await db.record(LLMCall(at=NOW, model="m", cost_usd=0.5))
    with run_scope("run-b"):
        await db.record(LLMCall(at=NOW, model="m", cost_usd=1.0))
    assert await db.spent_in_run("run-a") == pytest.approx(0.75)
    assert await db.spent_in_run("run-c") == 0.0


def caveat_story(prompt: str) -> dict[str, Any]:
    data = _data(prompt)
    s = data["sentences"]
    return {
        "title": data["event"],
        "points": [
            {"label": "Claim", "text": s[0]["text"], "cites": [s[0]["n"]]},
            {"label": "Caveat", "text": s[5]["text"], "cites": [s[5]["n"]]},
        ],
    }


def story_except(*caveat_only: str) -> Any:
    """A story script that gives the named events only one real point, so they cannot be leads."""

    def reply(prompt: str) -> dict[str, Any]:
        event = _data(prompt)["event"]
        return caveat_story(prompt) if event.startswith(caveat_only) else story(prompt)

    return reply


def no_lead(prompt: str) -> dict[str, Any]:
    return {**lead(prompt), "paragraphs": [{"text": "Nothing.", "cites": [99]}] * 2}


@pytest.mark.db
async def test_a_top_with_one_point_besides_the_caveat_is_not_promoted(repo: Repo) -> None:
    lead_ev = await seed(repo, "Acme", "Orion")
    thin_top = await seed(repo, "Zento", "Kite")
    full_top = await seed(repo, "Bolt", "Flux")
    await save_day(repo, [(lead_ev, "lead"), (thin_top, "top"), (full_top, "top")])

    llm = FakeLLM(scripts(lead_candidates=no_lead, story_write=story_except("Acme", "Zento")))
    doc = await assemble.build_issue(repo, llm=llm, issue_id=ISSUE)
    assert doc.lead is not None and doc.lead.title == "Bolt releases Flux"
    assert len(doc.lead.paragraphs) == 2 and "lead_promoted" in doc.status.degraded
    kinds = {i.title: i.kind for i in document.all_items(doc)}
    assert kinds["Zento releases Kite"] == "top"
    assert [
        p.label
        for p in next(i for i in document.all_items(doc) if i.title == "Zento releases Kite").points
    ] == ["Claim", "Caveat"]


@pytest.mark.db
async def test_no_story_to_promote_means_no_lead(repo: Repo) -> None:
    lead_ev = await seed(repo, "Acme", "Orion")
    thin_top = await seed(repo, "Zento", "Kite")
    await save_day(repo, [(lead_ev, "lead"), (thin_top, "top")])
    llm = FakeLLM(scripts(lead_candidates=no_lead, story_write=caveat_story))
    doc = await assemble.build_issue(repo, llm=llm, issue_id=ISSUE)
    assert doc.lead is None and "lead_promoted" not in doc.status.degraded
    assert doc.headline == document.all_items(doc)[0].title
    document.validate_ranks(doc)


@pytest.mark.db
async def test_earlier_coverage_is_carried_by_lead_and_update_items(repo: Repo) -> None:
    lead_ev = await seed(repo, "Acme", "Orion")
    upd = await seed(repo, "Echo", "Lyra")
    earlier = NOW - timedelta(days=1)
    await save_day(
        repo,
        [(lead_ev, "top"), (upd, "top")],
        issue_id="daily-2026-12-04",
        end=earlier,
        written=True,
    )
    await save_day(repo, [(lead_ev, "lead"), (upd, "update")])
    doc = await assemble.build_issue(repo, llm=FakeLLM(scripts()), issue_id=ISSUE)
    assert doc.lead is not None
    assert doc.lead.reason == 'Earlier: "Acme releases Orion", 4 December issue.'
    update = next(i for i in document.all_items(doc) if i.kind == "update")
    assert update.reason == 'Earlier: "Echo releases Lyra", 4 December issue.'


@pytest.mark.db
async def test_promoted_lead_carries_earlier_coverage(repo: Repo) -> None:
    lead_ev = await seed(repo, "Acme", "Orion")
    top = await seed(repo, "Zento", "Kite")
    await save_day(
        repo, [(top, "top")], issue_id="daily-2026-12-04", end=NOW - timedelta(days=1), written=True
    )
    await save_day(repo, [(lead_ev, "lead"), (top, "top")])
    doc = await assemble.build_issue(
        repo,
        llm=FakeLLM(scripts(lead_candidates=no_lead, story_write=story_except("Acme"))),
        issue_id=ISSUE,
    )
    assert doc.lead is not None and doc.lead.title == "Zento releases Kite"
    assert doc.lead.reason == 'Earlier: "Zento releases Kite", 4 December issue.'


@pytest.mark.db
async def test_paper_reasons_skip_the_model_support_check(repo: Repo) -> None:
    paper = await seed(
        repo,
        "Skipping softmax",
        "tokens",
        source="arxiv",
        sentences=0,
        raw={"arxiv_id": "2612.00001"},
        raw_text="We skip the softmax step for most tokens in the model. Training cost drops sharply as a result.",
    )
    await save_day(
        repo, [(paper, "paper")], notes={paper.id: "Cuts compute by skipping the softmax step."}
    )
    llm = FakeLLM(scripts(claim_verify={"unsupported": [1]}))
    doc = await assemble.build_issue(repo, llm=llm, issue_id=ISSUE)
    assert llm.calls["claim_verify"] == 0
    assert document.all_items(doc)[0].reason == "Cuts compute by skipping the softmax step."


@pytest.mark.db
async def test_the_ranked_lead_stays_the_lead_when_its_story_is_written_from_points(
    repo: Repo,
) -> None:
    lead_ev = await seed(repo, "Acme", "Orion")
    top = await seed(repo, "Zento", "Kite")
    await save_day(repo, [(lead_ev, "lead"), (top, "top")])
    doc = await assemble.build_issue(
        repo, llm=FakeLLM(scripts(lead_candidates=no_lead)), issue_id=ISSUE
    )
    assert doc.lead is not None and doc.lead.title == "Acme releases Orion"
    assert doc.headline == "Acme releases Orion" and doc.lead.rank == 1 and doc.lead.kind == "lead"
    assert len(doc.lead.paragraphs) == 2 and doc.lead.points == []
    assert "lead_from_points" in doc.status.degraded
    assert "lead_promoted" not in doc.status.degraded
    assert [i.title for i in document.all_items(doc)] == [
        "Acme releases Orion",
        "Zento releases Kite",
    ]


@pytest.mark.db
async def test_lead_failures_are_counted_by_reason(repo: Repo) -> None:
    lead_ev = await seed(repo, "Acme", "Orion")
    top = await seed(repo, "Zento", "Kite")
    await save_day(repo, [(lead_ev, "lead"), (top, "top")])

    def short(prompt: str) -> dict[str, Any]:
        return {**lead(prompt), "paragraphs": [{"text": "Too short.", "cites": [1]}] * 2}

    replies = iter([short, no_lead, short])

    def mixed(prompt: str) -> dict[str, Any]:
        return (
            next(replies)(prompt)
            if "REJECTED" not in prompt.split("DATA\n", 1)[-1]
            else no_lead(prompt)
        )

    doc = await assemble.build_issue(
        repo, llm=FakeLLM(scripts(lead_candidates=mixed)), issue_id=ISSUE
    )
    failed = [d for d in doc.status.degraded if d.startswith("lead_failed")]
    assert failed == ["lead_failed:length=3"]


@pytest.mark.db
async def test_a_thin_lead_is_first_among_the_top_stories(repo: Repo) -> None:
    thin_lead = await seed(repo, "Acme", "Orion", sentences=2)
    top1 = await seed(repo, "Zento", "Kite")
    top2 = await seed(repo, "Bolt", "Flux")
    await save_day(repo, [(thin_lead, "lead"), (top1, "top"), (top2, "top")])
    doc = await assemble.build_issue(repo, llm=FakeLLM(scripts()), issue_id=ISSUE)
    assert f"lead_thin:{thin_lead.id}" in doc.status.degraded
    assert doc.lead is not None and doc.lead.title == "Zento releases Kite"
    top_section = next(s for s in doc.sections if s.key == "top")
    assert [i.title for i in top_section.items] == ["Acme releases Orion", "Bolt releases Flux"]
    assert top_section.items[0].kind == "brief"
    document.validate_ranks(doc)

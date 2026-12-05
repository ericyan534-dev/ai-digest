"""Assemble a ranked day into an issue document, writing and verifying each item."""

from __future__ import annotations

import asyncio
import re
from collections import Counter
from collections.abc import Awaitable
from contextlib import nullcontext
from datetime import date
from typing import TYPE_CHECKING, Any
from uuid import uuid4

from psycopg.types.json import Jsonb

from aidigest.config import get_settings
from aidigest.events import store
from aidigest.events.models import Event
from aidigest.issue import document, evidence, style, verify, writer
from aidigest.issue.document import (
    SECTIONS,
    IssueDocument,
    IssueItem,
    IssueSection,
    IssueStatus,
    Point,
)
from aidigest.issue.evidence import Pack, Sentence
from aidigest.issue.verify import Unit
from aidigest.llm.base import LLMClient
from aidigest.llm.ledger import current_run_id, get_ledger, run_scope
from aidigest.ranking import memory
from aidigest.ranking.models import RankedDay, Slot

if TYPE_CHECKING:
    from aidigest.db.repo import Repo

CONCURRENCY = 4
PREHEADER_CHARS = 90
PAPER_REASON_SENTENCES = 15
TREND_SENTENCES = 60
_ISSUE_ID = re.compile(r"^daily-(\d{4}-\d{2}-\d{2})$")
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")
_HEADINGS = dict(SECTIONS)
_TOPIC_KEYS = {key for key, _ in SECTIONS}


class _Work:
    """What the writer produced for one ranked day, before sections are laid out."""

    def __init__(self) -> None:
        self.lead: IssueItem | None = None
        self.headline = ""
        self.entries: list[tuple[str, int, IssueItem]] = []  # (section key, slot rank, item)
        self.intro = ""
        self.degraded: list[str] = []

    def add(self, section: str, slot: Slot, item: IssueItem) -> None:
        self.entries.append((section, slot.rank, item))

    def note(self, step: str) -> None:
        if step not in self.degraded:
            self.degraded.append(step)


def _section_for(event: Event) -> str:
    return event.topic if event.topic in _TOPIC_KEYS else "other"


def _stamped(item: IssueItem, event: Event, kind: str | None = None) -> IssueItem:
    update: dict[str, Any] = {"topic": event.topic}
    if kind:
        update["kind"] = kind
    return item.model_copy(update=update)


# ------------------------------------------------------------------ papers
def _merged(packs: list[Pack]) -> Pack:
    """One pack whose sentences are the picked papers' sentences, renumbered."""
    sentences: list[Sentence] = []
    for pack in packs:
        for s in pack.sentences:
            sentences.append(s.model_copy(update={"id": f"S{len(sentences) + 1}"}))
    return Pack(event_id="papers", title_hint="", sentences=sentences, sources=[])


async def _paper_item(
    event: Event, slot: Slot, pack: Pack, llm: LLMClient, notes: list[str]
) -> IssueItem:
    reason = ""
    shown = pack.sentences[:PAPER_REASON_SENTENCES]
    if slot.note.strip() and shown:
        unit = Unit(
            key="reason",
            text=slot.note.strip(),
            cites=[s.id for s in shown],
            lenient_start=True,
        )
        # Code checks (names and numbers against the paper's own sentences) and style only. The
        # model support check is skipped on purpose: half of a reason says why the paper suits
        # the reader, which is not a claim about the paper.
        if not verify.check_units([unit], pack) and not style.violations(unit.text):
            reason = slot.note.strip()
    return IssueItem(
        rank=0,
        event_id=event.id,
        kind="paper",
        title=event.title,
        topic=event.topic,
        reason=reason,
        meta=pack.meta,
        sources=pack.sources,
    )


async def _verified_trend(trend: str, packs: list[Pack], llm: LLMClient, notes: list[str]) -> str:
    sentences = [s.strip() for s in _SENTENCE_END.split(trend.strip()) if s.strip()]
    merged = _merged(packs)
    if not sentences or not merged.sentences:
        return ""
    cites = [s.id for s in merged.sentences[:TREND_SENTENCES]]
    units = [Unit(key=f"t{i}", text=t, cites=cites) for i, t in enumerate(sentences)]
    problems = await writer.problems_of(units, merged, llm, notes)
    return " ".join(u.text for u in units if u.key not in problems)


def _lead_failed(reasons: Counter[str]) -> str:
    """`lead_failed:length=2,verification=1`: why the lead's candidates were lost."""
    detail = ",".join(f"{name}={count}" for name, count in sorted(reasons.items()))
    return f"lead_failed:{detail}" if detail else "lead_failed"


def _promote(item: IssueItem, pack: Pack) -> IssueItem | None:
    """A top story as a lead: its points become paragraphs, and a Caveat point the caveat.

    None unless the story has at least two points besides the caveat.
    """
    body = [p.text for p in item.points if p.label != "Caveat"]
    caveats = [p.text for p in item.points if p.label == "Caveat"]
    if item.kind != "top" or len(body) < writer.MIN_PARAGRAPHS:
        return None
    return item.model_copy(
        update={
            "kind": "lead",
            "paragraphs": body,
            "points": [],
            "caveat": caveats[0] if caveats else "",
            "reason": pack.prior,
        }
    )


# ------------------------------------------------------------------- build
async def _write_day(
    repo: Repo, day: RankedDay, llm: LLMClient, sem: asyncio.Semaphore, issue_id: str
) -> _Work:
    work = _Work()
    quiet = day.tier == "quiet"
    notes = work.degraded

    slots = sorted(day.slots, key=lambda s: s.rank)
    events: dict[str, Event] = {}
    packs: dict[str, Pack] = {}
    for slot in slots:
        event = await store.get_event(repo, slot.event_id)
        if event is None:
            work.note(f"missing_event:{slot.event_id}")
            continue
        events[slot.event_id] = event
        packs[slot.event_id] = await evidence.build_pack(
            repo, event, issue_id=issue_id, window_end=day.window_end
        )
    slots = [s for s in slots if s.event_id in events]

    async def limited(coro: Awaitable[Any]) -> Any:
        async with sem:
            return await coro

    # Lead: the first lead slot, unless the day is quiet (then it is written as a top story).
    lead_slot = None if quiet else next((s for s in slots if s.placement == "lead"), None)
    top_slots: list[Slot] = []
    brief_slots: list[tuple[Slot, str]] = []  # (slot, kind the item is written as)
    for slot in slots:
        if slot.placement in ("lead", "top"):
            if packs[slot.event_id].thin:
                work.note(f"thin:{slot.event_id}")
                if slot is lead_slot:
                    work.note(f"lead_thin:{slot.event_id}")
                brief_slots.append((slot, "brief"))
            elif slot is not lead_slot:
                top_slots.append(slot)
        elif slot.placement in ("brief", "update"):
            brief_slots.append((slot, slot.placement))
    lead_ready = lead_slot is not None and not packs[lead_slot.event_id].thin

    lead_failures: Counter[str] = Counter()
    jobs: list[Awaitable[Any]] = []
    if lead_ready and lead_slot is not None:
        jobs.append(
            limited(
                writer.write_lead(
                    packs[lead_slot.event_id], llm=llm, notes=notes, reasons=lead_failures
                )
            )
        )
    jobs += [limited(writer.write_top(packs[s.event_id], llm=llm, notes=notes)) for s in top_slots]
    results = await writer.gather(jobs)
    lead_result = results[0] if lead_ready else None
    tops = results[1:] if lead_ready else results

    written: list[tuple[Slot, IssueItem]] = []
    for slot, top in zip(top_slots, tops, strict=True):
        if top is None:
            brief_slots.append((slot, "brief"))
        else:
            written.append((slot, top))

    if lead_ready and lead_slot is not None and lead_result is None:
        work.note(_lead_failed(lead_failures))
        # The ranked lead stays the lead: try the same event as a top story, whose points can
        # stand as the lead's paragraphs.
        lead_pack = packs[lead_slot.event_id]
        story = await limited(writer.write_top(lead_pack, llm=llm, notes=notes))
        rescued = _promote(story, lead_pack) if story is not None else None
        if rescued is not None:
            lead_result = (rescued, rescued.title)
            work.note("lead_from_points")

    if lead_slot is not None and lead_result is not None:
        lead_item, headline = lead_result
        work.lead = _stamped(lead_item, events[lead_slot.event_id])
        work.headline = headline
    else:
        if lead_ready and lead_slot is not None:  # a thin lead is queued as a brief already
            brief_slots.append((lead_slot, "brief"))
        for slot, candidate in [] if quiet else written:
            promoted = _promote(candidate, packs[slot.event_id])
            if promoted is None:
                continue
            written = [(s, i) for s, i in written if i is not candidate]
            work.lead = _stamped(promoted, events[slot.event_id])
            work.headline = promoted.title
            work.note("lead_promoted")
            break

    for slot, item in written:
        section = "top" if item.kind == "top" else _section_for(events[slot.event_id])
        work.add(section, slot, _stamped(item, events[slot.event_id]))

    # Briefs and updates, one call per twelve events.
    brief_packs = [packs[s.event_id] for s, _ in brief_slots]
    size = writer.BRIEFS_PER_CALL
    chunks = [brief_packs[i : i + size] for i in range(0, len(brief_packs), size)]
    written_briefs: dict[str, IssueItem] = {}
    for part in await writer.gather(
        limited(writer.write_briefs(c, llm=llm, notes=notes)) for c in chunks
    ):
        written_briefs.update(part)
    for slot, kind in brief_slots:
        brief = written_briefs.get(slot.event_id)
        if brief is None:
            work.note(f"brief_dropped:{slot.event_id}")
            continue
        event = events[slot.event_id]
        if kind == "update":
            update = _stamped(brief, event, "update")
            work.add(
                "updates", slot, update.model_copy(update={"reason": packs[slot.event_id].prior})
            )
        elif slot is lead_slot and packs[slot.event_id].thin:
            # A thin lead is still the day's lead event: first among the top stories.
            first = slot.model_copy(update={"rank": 0})
            work.add("top", first, _stamped(brief, event, "brief"))
        else:
            work.add(_section_for(event), slot, _stamped(brief, event, "brief"))

    # Papers.
    paper_slots = [s for s in slots if s.placement == "paper"]
    paper_items = await writer.gather(
        limited(_paper_item(events[s.event_id], s, packs[s.event_id], llm, notes))
        for s in paper_slots
    )
    for slot, item in zip(paper_slots, paper_items, strict=True):
        work.add("papers", slot, item)
    trend = day.status.get("papers_trend")
    if paper_slots and isinstance(trend, str) and trend.strip():
        work.intro = await _verified_trend(
            trend, [packs[s.event_id] for s in paper_slots], llm, notes
        )
    if day.status.get("papers_degraded"):
        work.note("papers_degraded")

    # Community pulse: the event, its engagement and the first quoted comment.
    for slot in slots:
        if slot.placement != "pulse":
            continue
        pack, event = packs[slot.event_id], events[slot.event_id]
        comment = next((s for s in pack.sentences if s.kind == "comment"), None)
        work.add(
            "community",
            slot,
            IssueItem(
                rank=0,
                event_id=event.id,
                kind="pulse",
                title=event.title,
                topic=event.topic,
                meta=pack.meta,
                points=[Point(label="Top comment", text=comment.text, cites=[comment.id])]
                if comment
                else [],
                sources=pack.sources,
            ),
        )
    return work


def _layout(work: _Work) -> tuple[IssueItem | None, list[IssueSection]]:
    """Number the items 1..n in display order and group them into sections."""
    rank = 1
    lead = work.lead.model_copy(update={"rank": rank}) if work.lead else None
    rank += 1 if lead else 0
    sections: list[IssueSection] = []
    for key, heading in SECTIONS:
        entries = sorted(((r, i) for k, r, i in work.entries if k == key), key=lambda e: e[0])
        intro = work.intro if key == "papers" else ""
        if not entries:
            continue
        items = []
        for _, item in entries:
            items.append(item.model_copy(update={"rank": rank}))
            rank += 1
        sections.append(IssueSection(key=key, heading=heading, intro=intro, items=items))
    return lead, sections


def _status(day: RankedDay, degraded: list[str]) -> IssueStatus:
    raw = day.status

    def count(key: str) -> int:
        value = raw.get(key)
        return value if isinstance(value, int) and not isinstance(value, bool) else 0

    def names(value: Any) -> list[str]:
        return [str(v) for v in value] if isinstance(value, list) else []

    steps = list(dict.fromkeys([*day.degraded, *names(raw.get("degraded")), *degraded]))
    return IssueStatus(
        events_considered=count("events_considered"),
        sources_used=count("sources_used"),
        sources_failed=names(raw.get("sources_failed")),
        degraded=steps,
    )


async def _issue_number(repo: Repo, day: RankedDay) -> int:
    async with repo.connection() as conn:
        cur = await conn.execute(
            "SELECT count(*) FROM issues WHERE kind = 'daily' AND window_end < %s",
            (day.window_end,),
        )
        row = await cur.fetchone()
    return (int(row[0]) if row else 0) + 1


async def build_issue(repo: Repo, *, llm: LLMClient, issue_id: str) -> IssueDocument:
    """Write and verify the issue for a stored ranked day.

    Raises LookupError when the day has not been ranked and ValueError for an id that is not
    a daily issue. Budget and configuration errors propagate; nothing is saved here.
    """
    match = _ISSUE_ID.match(issue_id)
    if match is None:
        raise ValueError(f"not a daily issue id: {issue_id!r}")
    day = await memory.get_ranked_day(repo, issue_id)
    if day is None:
        raise LookupError(f"no ranked day stored for {issue_id}")
    # Inside a run scope that is already open, calls are tagged with its id; otherwise open one.
    enclosing = current_run_id()
    run_id = enclosing or f"{issue_id}:{uuid4().hex[:8]}"
    with nullcontext() if enclosing else run_scope(run_id):
        work = await _write_day(repo, day, llm, asyncio.Semaphore(CONCURRENCY), issue_id)
    cost = await get_ledger().spent_in_run(run_id)

    lead, sections = _layout(work)
    items = ([lead] if lead else []) + [i for s in sections for i in s.items]
    quiet = day.tier == "quiet"
    if lead is not None:
        headline = work.headline
    elif quiet:
        headline = f"Quiet day: {items[0].title}" if items else "Quiet day"
    else:
        headline = items[0].title if items else "Quiet day"
    tops = [i.title for s in sections if s.key == "top" for i in s.items][:2]
    doc = IssueDocument(
        schema_=document.SCHEMA_ID,
        id=issue_id,
        kind="daily",
        date=date.fromisoformat(match.group(1)),
        timezone=get_settings().timezone,
        published_at=None,
        headline=headline,
        preheader=writer.cut("; ".join(tops), PREHEADER_CHARS),
        tier=day.tier,
        quiet=quiet,
        number=await _issue_number(repo, day),
        lead=lead,
        sections=sections,
        status=_status(day, work.degraded),
        model=str(getattr(llm, "model", "")),
        cost_usd=cost,
    )
    document.validate_ranks(doc)
    return doc


async def save_document(repo: Repo, doc: IssueDocument) -> None:
    """Store the document on its issue row; the ranked day must already be saved."""
    document.validate_ranks(doc)
    async with repo.connection() as conn:
        cur = await conn.execute(
            "UPDATE issues SET document = %s WHERE id = %s", (Jsonb(doc.to_dict()), doc.id)
        )
        if cur.rowcount == 0:
            raise LookupError(f"no issue row for {doc.id}; save the ranked day first")


async def load_document(repo: Repo, issue_id: str) -> IssueDocument | None:
    """The stored document for an issue, or None."""
    async with repo.connection() as conn:
        cur = await conn.execute("SELECT document FROM issues WHERE id = %s", (issue_id,))
        row = await cur.fetchone()
    if row is None or not row[0]:
        return None
    return IssueDocument.model_validate(row[0])

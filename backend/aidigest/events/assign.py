"""Attach each item to the event it reports, or open a new one.

Rules apply in order: irrelevant items and items already placed are left alone;
shared identity keys attach directly; recaps only ever link by key; confidence
bands on the top candidate attach or open without the model; anything between
is put to the model, with one retry before the item is left unassigned.
"""

from __future__ import annotations

import json
import logging
from collections import Counter
from dataclasses import asdict
from datetime import UTC, datetime, timedelta
from typing import Any, Literal, cast, get_args
from uuid import uuid4

from pydantic import BaseModel

from aidigest.db.repo import Repo
from aidigest.events import store, tuning
from aidigest.events.candidates import Candidate, corpus_mean, rank_candidates
from aidigest.events.models import Decision, Event, ItemFacts, ItemKind, Role, new_event_id
from aidigest.events.prompts import EVENT_ASSIGN, load_prompt
from aidigest.events.text import defuse_tags, utc_date
from aidigest.llm.base import LLMClient
from aidigest.llm.ledger import current_run_id, run_scope
from aidigest.models import Item

logger = logging.getLogger("aidigest.events.assign")

STAGE = "event_assign"
RETRY_STAGE = "event_assign_retry"

Verdict = Literal["attached", "new", "follow_up", "recap_linked", "skipped", "unassigned"]
By = Literal["key", "band", "model", "rule"]
ModelVerdict = Literal["same", "follow_up", "separate", "unsure"]

# Kinds that speak for the event itself rather than about it.
PRIMARY_KINDS: frozenset[str] = frozenset({"announcement", "paper", "release_notes"})

_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "verdict": {"type": "string", "enum": list(get_args(ModelVerdict))},
        "candidate": {"type": "integer", "nullable": True},
    },
    "required": ["verdict", "candidate"],
}


class Outcome(BaseModel):
    item_id: str
    verdict: Verdict
    event_id: str | None
    by: By


class AssignReplyError(RuntimeError):
    """The model's reply could not be read as a verdict on the candidates offered."""


def role_for(kind: ItemKind, *, first: bool) -> Role:
    """An item's role in an event, from its kind and whether it opens the event.

    Primary kinds that join an existing event are reports; ``assign_item`` makes
    them primary instead when the event's current primary is not a primary kind.
    """
    if kind in PRIMARY_KINDS:
        return "primary" if first else "report"
    if kind == "discussion":
        return "discussion"
    if kind == "opinion":
        return "reaction"
    return "report"


# ------------------------------------------------------------------ one item
async def assign_item(
    repo: Repo,
    item: Item,
    facts: ItemFacts,
    *,
    llm: LLMClient,
    events: list[Event],
    event_text: dict[str, str],
    mean: list[float] | None,
) -> Outcome:
    """Place one item and record the decision."""
    detail: dict[str, Any] = {}
    outcome = await _decide(
        repo, item, facts, llm=llm, events=events, event_text=event_text, mean=mean,
        detail=detail,
    )  # fmt: skip
    await store.log_decision(
        repo,
        Decision(
            stage="assign",
            subject=item.id,
            verdict=outcome.verdict,
            detail={"by": outcome.by, "event_id": outcome.event_id, **detail},
            run_id=current_run_id(),
        ),
    )
    return outcome


async def _decide(
    repo: Repo,
    item: Item,
    facts: ItemFacts,
    *,
    llm: LLMClient,
    events: list[Event],
    event_text: dict[str, str],
    mean: list[float] | None,
    detail: dict[str, Any],
) -> Outcome:
    def out(verdict: Verdict, event_id: str | None, by: By) -> Outcome:
        return Outcome(item_id=item.id, verdict=verdict, event_id=event_id, by=by)

    if not facts.relevant:
        return out("skipped", None, "rule")
    for event_id, role in await store.item_events(repo, item.id):
        if role != "recap":
            return out("attached", event_id, "key")

    matched = await store.event_for_keys(repo, item.identity_keys)
    if matched is not None:
        if facts.kind == "recap":
            target = await store.resolve_open_event(repo, matched)
            await store.attach_item(repo, target.id, item.id, "recap", keys=[])
            return out("recap_linked", target.id, "key")
        return out("attached", await _attach(repo, matched, item, facts), "key")
    if facts.kind == "recap":
        return out("skipped", None, "rule")

    candidates = rank_candidates(facts, item, events, event_text, mean=mean)
    detail["candidates"] = [
        {"id": c.event.id, **asdict(c.signals), "fused": c.fused} for c in candidates
    ]
    top = candidates[0].signals if candidates else None
    if top is None or (
        (top.cosine is None or top.cosine < tuning.NEW_COSINE)
        and top.entities < tuning.NEW_MAX_OVERLAP
        and top.lexical < tuning.NEW_MAX_OVERLAP
    ):
        return out("new", await _open(repo, item, facts, parent=None), "band")
    if (
        top.cosine is not None
        and top.cosine >= tuning.ATTACH_COSINE
        and top.entities > 0
        and top.days_apart <= tuning.ATTACH_MAX_DAYS
    ):
        return out("attached", await _attach(repo, candidates[0].event.id, item, facts), "band")

    attempts: list[dict[str, Any]] = []
    detail["model"] = attempts
    choice = await _ask_model(item, facts, candidates, event_text, llm=llm, attempts=attempts)
    if choice is None:
        return out("unassigned", None, "model")
    verdict, chosen = choice
    if verdict == "same" and chosen is not None:
        return out("attached", await _attach(repo, chosen.event.id, item, facts), "model")
    if verdict == "follow_up" and chosen is not None:
        parent = await store.resolve_open_event(repo, chosen.event.id)
        return out("follow_up", await _open(repo, item, facts, parent=parent.id), "model")
    return out("new", await _open(repo, item, facts, parent=None), "model")


async def _attach(repo: Repo, event_id: str, item: Item, facts: ItemFacts) -> str:
    """Add the item to the open event behind ``event_id``; returns that event's id."""
    event = await store.resolve_open_event(repo, event_id)
    role = role_for(facts.kind, first=False)
    if facts.kind in PRIMARY_KINDS and not await _has_primary_kind(repo, event):
        role = "primary"
    await store.attach_item(repo, event.id, item.id, role, keys=item.identity_keys)
    return event.id


async def _has_primary_kind(repo: Repo, event: Event) -> bool:
    if event.primary_item_id is None:
        return False
    current = (await store.get_facts(repo, [event.primary_item_id])).get(event.primary_item_id)
    return current is not None and current.kind in PRIMARY_KINDS


async def _open(repo: Repo, item: Item, facts: ItemFacts, *, parent: str | None) -> str:
    event = Event(
        id=new_event_id(),
        title=facts.what or item.title,
        event_type=facts.event_type,
        topic=facts.topic,
        entities=facts.entities,
        event_date=facts.event_date,
        first_seen_at=item.published_at,
        last_update_at=item.published_at,
        primary_item_id=None,
        parent_event_id=parent,
    )
    created = await store.create_event(
        repo, event, item_id=item.id, role=role_for(facts.kind, first=True), keys=item.identity_keys
    )
    return created.id


# --------------------------------------------------------------------- model
async def _ask_model(
    item: Item,
    facts: ItemFacts,
    candidates: list[Candidate],
    event_text: dict[str, str],
    *,
    llm: LLMClient,
    attempts: list[dict[str, Any]],
) -> tuple[ModelVerdict, Candidate | None] | None:
    """A usable verdict from the model, asking twice at most; None when neither is."""
    prompt = _prompt(item, facts, candidates, event_text)
    for stage in (STAGE, RETRY_STAGE):
        result = await llm.generate_detailed(prompt, stage=stage, json_schema=_SCHEMA)
        try:
            verdict, number = _parse(result.text, len(candidates))
        except AssignReplyError as exc:
            attempts.append({"stage": stage, "error": str(exc)})
            continue
        attempts.append({"stage": stage, "verdict": verdict, "candidate": number})
        if verdict == "unsure":
            continue
        return verdict, (candidates[number - 1] if number is not None else None)
    return None


def _parse(text: str, offered: int) -> tuple[ModelVerdict, int | None]:
    try:
        payload = json.loads(text)
    except (json.JSONDecodeError, TypeError) as exc:
        raise AssignReplyError(f"reply is not JSON: {exc}") from exc
    if not isinstance(payload, dict):
        raise AssignReplyError("reply is not an object")
    raw = payload.get("verdict")
    if raw not in get_args(ModelVerdict):
        raise AssignReplyError(f"unknown verdict {raw!r}")
    verdict = cast(ModelVerdict, raw)
    number = payload.get("candidate")
    if verdict in ("same", "follow_up"):
        if not isinstance(number, int) or isinstance(number, bool) or not 1 <= number <= offered:
            raise AssignReplyError(f"verdict {verdict} names candidate {number!r} not offered")
        return verdict, number
    return verdict, None


def _prompt(
    item: Item, facts: ItemFacts, candidates: list[Candidate], event_text: dict[str, str]
) -> str:
    item_card = _card(
        kind=facts.kind,
        what=facts.what or item.title,
        entities=facts.entities,
        when=facts.event_date or utc_date(item.published_at),
    )
    cards = []
    for n, c in enumerate(candidates, start=1):
        e = c.event
        cards.append(
            f'<candidate n="{n}">\n'
            f"title: {_inert(_one_line(e.title))}\n"
            f"type: {e.event_type}\n"
            f"what: {_inert(_one_line(event_text.get(e.id, '')))}\n"
            f"entities: {_inert(', '.join(e.entities))}\n"
            f"date: {(e.event_date or utc_date(e.first_seen_at)).isoformat()}\n"
            "</candidate>"
        )
    return (
        load_prompt(EVENT_ASSIGN)
        + f"\n\n<new_item>\n{item_card}\n</new_item>\n\n"
        + "\n".join(cards)
    )


def _card(*, kind: str, what: str, entities: list[str], when: Any) -> str:
    return (
        f"kind: {kind}\nwhat: {_inert(_one_line(what))}\n"
        f"entities: {_inert(', '.join(entities))}\ndate: {when.isoformat()}"
    )


def _inert(text: str) -> str:
    return defuse_tags(text, "new_item", "candidate")


def _one_line(text: str) -> str:
    return " ".join(text.split())


# ---------------------------------------------------------------------- runs
async def assign_pending(
    repo: Repo, *, llm: LLMClient, since: datetime, limit: int = 2000
) -> dict[str, int]:
    """Place every relevant item published since ``since`` that has no event yet.

    Returns how many items got each verdict. Decisions carry the enclosing run
    id, or a fresh one when there is none.
    """
    run_id = current_run_id() or f"assign-{uuid4().hex[:12]}"
    with run_scope(run_id):
        return await _assign_all(repo, llm=llm, since=since, limit=limit)


async def _assign_all(
    repo: Repo, *, llm: LLMClient, since: datetime, limit: int
) -> dict[str, int]:
    pending = await store.facts_without_event(repo, since=since, limit=limit)
    if not pending:
        return {}
    window = datetime.now(UTC) - timedelta(days=tuning.MEAN_WINDOW_DAYS)
    mean = corpus_mean(await store.fact_embeddings_since(repo, since=window))
    counts: Counter[str] = Counter()
    events: list[Event] = []
    event_text: dict[str, str] = {}
    for i, (item, facts) in enumerate(pending):
        if i % tuning.ASSIGN_RELOAD_EVERY == 0:
            events, event_text = await _load_events(repo)
        outcome = await assign_item(
            repo, item, facts, llm=llm, events=events, event_text=event_text, mean=mean
        )
        counts[outcome.verdict] += 1
        if outcome.event_id is not None:
            await _remember(repo, outcome.event_id, events, event_text)
    return dict(counts)


async def _load_events(repo: Repo) -> tuple[list[Event], dict[str, str]]:
    since = datetime.now(UTC) - timedelta(days=tuning.ACTIVE_EVENT_DAYS)
    events = await store.active_events(repo, since=since)
    return events, await store.primary_whats(repo, [e.id for e in events])


async def _remember(
    repo: Repo, event_id: str, events: list[Event], event_text: dict[str, str]
) -> None:
    """Bring an event just created or changed into the in-memory candidate list."""
    event = await store.get_event(repo, event_id)
    if event is None:
        return
    events[:] = [e for e in events if e.id != event_id] + [event]
    event_text.update(await store.primary_whats(repo, [event_id]))


__all__ = [
    "AssignReplyError",
    "Outcome",
    "PRIMARY_KINDS",
    "RETRY_STAGE",
    "STAGE",
    "assign_item",
    "assign_pending",
    "role_for",
]

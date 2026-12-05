"""Attach each item to the event it reports, or open a new one.

Rules apply in order: irrelevant items and items already placed are left alone;
recaps only ever link, through any shared identity key; an exact own key of an
event close in time attaches directly, and any other key match promotes that
event to the head of the model's candidate list. Confidence bands on the best
match by similarity attach or open without the model (opening also needs every
promoted event to look unrelated). Anything between is put to the model, with
one retry; an item left unassigned on ``MAX_ASSIGN_ATTEMPTS`` runs opens its own
event by rule. A paper from a paper listing never reaches the bands or the model:
it attaches only through an exact own key, otherwise it opens its own event.
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict
from datetime import UTC, datetime, timedelta
from typing import Any, Literal, cast, get_args
from uuid import uuid4

from pydantic import BaseModel

from aidigest.db.repo import Repo
from aidigest.events import store, tuning
from aidigest.events.candidates import Candidate, EventIndex, corpus_mean, rank_candidates
from aidigest.events.facts import PAPER_SOURCES
from aidigest.events.models import Decision, Event, ItemFacts, ItemKind, Role, new_event_id
from aidigest.events.prompts import EVENT_ASSIGN, load_prompt
from aidigest.events.text import defuse_tags, entity_key_sets, shared_entity_count, utc_date
from aidigest.ingest._health import note_error
from aidigest.ingest.config import source_by_name
from aidigest.ingest.identity import with_identity
from aidigest.llm.base import LLMClient
from aidigest.llm.errors import is_transient
from aidigest.llm.ledger import current_run_id, run_scope
from aidigest.models import Item

logger = logging.getLogger("aidigest.events.assign")

STAGE = "event_assign"
RETRY_STAGE = "event_assign_retry"

Verdict = Literal["attached", "new", "follow_up", "recap_linked", "skipped", "unassigned"]
By = Literal["key", "band", "model", "rule"]
ModelVerdict = Literal["same", "follow_up", "separate", "unsure"]

# Own identity keys that name exactly one page, paper or DOI. Repository and
# model keys (gh:, hf:) are shared by every release of the thing they name.
EXACT_KEY_PREFIXES: tuple[str, ...] = ("url:", "arxiv:", "doi:")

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
    index: EventIndex | None = None,
) -> Outcome:
    """Place one item and record the decision.

    A recap that still matches no key is logged only when that is news: the first
    time, or when its previous outcome was different.
    """
    if not item.identity_keys:
        # Items stored before identity keys existed have none; compute them as ingest
        # would, for this decision only (nothing is written back to the item).
        item = with_identity(item)
    detail: dict[str, Any] = {}
    outcome = await _decide(
        repo, item, facts, llm=llm, events=events, event_text=event_text, mean=mean,
        index=index, detail=detail,
    )  # fmt: skip
    if detail.get("reason") == "recap_no_key":
        last = await store.latest_decision(repo, item.id, stage="assign")
        if last is not None and last.detail.get("reason") == "recap_no_key":
            return outcome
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


def _is_exact(key: str) -> bool:
    """An own key naming exactly one page, paper or DOI (not a repository or model)."""
    return key.startswith(EXACT_KEY_PREFIXES)


async def _decide(
    repo: Repo,
    item: Item,
    facts: ItemFacts,
    *,
    llm: LLMClient,
    events: list[Event],
    event_text: dict[str, str],
    mean: list[float] | None,
    index: EventIndex | None,
    detail: dict[str, Any],
) -> Outcome:
    def out(verdict: Verdict, event_id: str | None, by: By, reason: str = "") -> Outcome:
        if reason:
            detail["reason"] = reason
        return Outcome(item_id=item.id, verdict=verdict, event_id=event_id, by=by)

    if not facts.relevant:
        return out("skipped", None, "rule", "irrelevant")
    for event_id, role in await store.item_events(repo, item.id):
        if role != "recap":
            return out("attached", event_id, "key", "already_member")

    matches = await store.event_key_matches(repo, item.identity_keys)
    if facts.kind == "recap":
        # Recaps link through any shared key and never open events or reach the model.
        if not matches:
            return out("skipped", None, "rule", "recap_no_key")
        key, matched = matches[0]
        target = await store.resolve_open_event(repo, matched)
        await store.attach_item(repo, target.id, item.id, "recap", keys=[])
        detail["key"] = key
        return out("recap_linked", target.id, "key")

    # Only an exact own key of an event close in time attaches outright. A link to
    # another story, a repository or model key, or an old event only promotes that
    # event: it is listed first for the model, but does not decide the bands.
    promoted: list[Event] = []
    promoted_keys: list[str] = []
    resolved = await store.resolve_open_events(repo, [m for _, m in matches])
    for key, matched in matches:
        event = resolved[matched]
        if _is_exact(key):
            # A paper's exact key names that paper whatever the date: a later version
            # or a late listing is still the same paper.
            near = rank_candidates(facts, item, [event], {}, mean=mean, max_days=None)
            in_window = bool(near) and near[0].signals.days_apart <= tuning.MAX_DAYS_APART
            if in_window or _rule_stream(item, facts) is not None:
                detail["key"] = key
                # A late listing of an old paper is not news about it: the event's
                # last update stays where it was.
                quiet = None if in_window else event.last_update_at
                attached = await _attach(repo, event.id, item, facts, added_at=quiet)
                return out("attached", attached, "key")
        if all(e.id != event.id for e in promoted):
            promoted.append(event)
            promoted_keys.append(key)

    stream = _rule_stream(item, facts)
    if stream is not None:
        # Papers from paper listings and releases from release feeds are each their
        # own event unless they share an exact key with one (the same paper from
        # another listing). Neighbouring papers, or consecutive builds of one
        # repository, look alike without being one occurrence, so neither the bands
        # nor the model judge them, and they are never candidates for each other.
        return out("new", await _open(repo, item, facts, parent=None), "rule", stream)

    text = event_text
    ranked = (index or EventIndex(events, event_text, mean=mean)).rank(facts, item)
    promoted_candidates: list[Candidate] = []
    if promoted:
        text = {**event_text, **await store.primary_whats(repo, [e.id for e in promoted])}
        promoted_candidates = rank_candidates(
            facts, item, promoted, text, mean=mean, max_days=None, top_n=len(promoted)
        )
        detail["promoted_by_key"] = promoted_keys
    # Promoted events lead the model's list, the strongest first, but leave room so
    # the best match by similarity is always offered too.
    offered = promoted_candidates[: max(0, tuning.CANDIDATE_TOP_N - 2)]
    offered_ids = {c.event.id for c in offered}
    candidates = (offered + [c for c in ranked if c.event.id not in offered_ids])[
        : tuning.CANDIDATE_TOP_N
    ]
    detail["candidates"] = [
        {"id": c.event.id, **asdict(c.signals), "fused": c.fused} for c in candidates
    ]

    # The bands judge the best match by similarity. Opening without the model also
    # needs every promoted event to look unrelated.
    best = ranked[0] if ranked else None
    if best is not None:
        detail["best"] = {"id": best.event.id, **asdict(best.signals), "fused": best.fused}
    if best is not None and _attach_band(best):
        skipped = await _band_objection(repo, item, facts, best)
        if skipped is None:
            return out("attached", await _attach(repo, best.event.id, item, facts), "band")
        # Similar enough to attach, but the model decides; say why.
        detail["reason"] = detail["band_skipped"] = skipped
    if (best is None or _new_band(best)) and all(_new_band(c) for c in promoted_candidates):
        return out("new", await _open(repo, item, facts, parent=None), "band")

    # Runs on which the model could not be reached at all do not count.
    unassigned = await store.decision_counts(
        repo, [item.id], stage="assign", verdict="unassigned", except_reason="transient"
    )
    if unassigned.get(item.id, 0) >= tuning.MAX_ASSIGN_ATTEMPTS:
        # A wrong split can be merged later; an item left out is never seen.
        detail["unassigned_before"] = unassigned[item.id]
        return out("new", await _open(repo, item, facts, parent=None), "rule", "retries_exhausted")

    attempts: list[dict[str, Any]] = []
    detail["model"] = attempts
    choice = await _ask_model(item, facts, candidates, text, llm=llm, attempts=attempts)
    if choice is None:
        unreached = all(a.get("transient") for a in attempts)
        return out("unassigned", None, "model", "transient" if unreached else "")
    verdict, chosen = choice
    if verdict == "same" and chosen is not None:
        return out("attached", await _attach(repo, chosen.event.id, item, facts), "model")
    if verdict == "follow_up" and chosen is not None:
        parent = await store.resolve_open_event(repo, chosen.event.id)
        return out("follow_up", await _open(repo, item, facts, parent=parent.id), "model")
    return out("new", await _open(repo, item, facts, parent=None), "model")


def _attach_band(c: Candidate) -> bool:
    s = c.signals
    return (
        s.cosine is not None
        and s.cosine >= tuning.ATTACH_COSINE
        and s.entities > 0
        and s.days_apart <= tuning.ATTACH_MAX_DAYS
    )


def _new_band(c: Candidate) -> bool:
    """Unrelated enough to open a new event without the model: low similarity with
    little overlap, or moderate similarity with nothing at all in common."""
    s = c.signals
    low = (
        (s.cosine is None or s.cosine < tuning.NEW_COSINE)
        and s.entities < tuning.NEW_MAX_OVERLAP
        and s.lexical < tuning.NEW_MAX_OVERLAP
    )
    disjoint = (
        (s.cosine is None or s.cosine < tuning.NEW_COSINE_NO_OVERLAP)
        and s.entities == 0
        and s.lexical <= tuning.NEW_MAX_LEXICAL_NO_OVERLAP
    )
    return low or disjoint


def _rule_stream(item: Item, facts: ItemFacts) -> str | None:
    """``"paper"`` for a paper from a paper listing, ``"release"`` for an item from a
    release feed, else None. Posts about a paper or a release are neither."""
    if facts.kind == "paper" and item.source in PAPER_SOURCES:
        return "paper"
    spec = source_by_name(item.source)
    if spec is not None and spec.kind == "github_releases":
        return "release"
    return None


async def _band_objection(
    repo: Repo, item: Item, facts: ItemFacts, best: Candidate
) -> str | None:
    """Why the attach band should not decide this pair, or None when it may.

    ``same_source``: the event already holds a non-recap item from the item's own
    source; one publisher rarely reports one event twice, and its title-only items
    read alike ("Acme introduced X", "Acme introduced Y"). ``thin_overlap``: besides
    the vector, the two share at most one entity name and few words.
    """
    sources = await store.event_sources(repo, [best.event.id])
    if item.source in sources.get(best.event.id, set()):
        return "same_source"
    shared = shared_entity_count(
        entity_key_sets(facts.entities), entity_key_sets(best.event.entities)
    )
    if shared <= 1 and best.signals.lexical < tuning.ATTACH_MIN_LEXICAL:
        return "thin_overlap"
    return None


async def _attach(
    repo: Repo,
    event_id: str,
    item: Item,
    facts: ItemFacts,
    *,
    added_at: datetime | None = None,
) -> str:
    """Add the item to the open event behind ``event_id``; returns that event's id."""
    event = await store.resolve_open_event(repo, event_id)
    role = role_for(facts.kind, first=False)
    if facts.kind in PRIMARY_KINDS and not await _has_primary_kind(repo, event):
        role = "primary"
    await store.attach_item(
        repo, event.id, item.id, role, keys=item.identity_keys, added_at=added_at
    )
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
    """A usable verdict from the model, asking twice at most; None when neither is.

    A transient call failure counts as an unusable reply; any other error is raised.
    """
    prompt = _prompt(item, facts, candidates, event_text)
    for stage in (STAGE, RETRY_STAGE):
        try:
            result = await llm.generate_detailed(prompt, stage=stage, json_schema=_SCHEMA)
        except Exception as exc:
            if not is_transient(exc):
                raise
            note_error(exc)
            logger.warning("%s call for %s failed: %r", stage, item.id, exc)
            attempts.append({"stage": stage, "error": repr(exc), "transient": True})
            continue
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
    counts: dict[str, int] = dict.fromkeys(get_args(Verdict), 0)
    pending = await store.facts_without_event(repo, since=since, limit=limit)
    if not pending:
        return counts
    window = datetime.now(UTC) - timedelta(days=tuning.MEAN_WINDOW_DAYS)
    mean = corpus_mean(await store.fact_embeddings_since(repo, since=window))
    events: list[Event] = []
    event_text: dict[str, str] = {}
    index = EventIndex([], {}, mean=mean)
    for i, (item, facts) in enumerate(pending):
        if i % tuning.ASSIGN_RELOAD_EVERY == 0:
            events, event_text = await _load_events(repo)
            index = EventIndex(events, event_text, mean=mean)
        outcome = await assign_item(
            repo, item, facts, llm=llm, events=events, event_text=event_text, mean=mean,
            index=index,
        )  # fmt: skip
        counts[outcome.verdict] += 1
        if outcome.event_id is not None:
            await _remember(repo, outcome.event_id, events, event_text, index)
    return counts


async def _load_events(repo: Repo) -> tuple[list[Event], dict[str, str]]:
    since = datetime.now(UTC) - timedelta(days=tuning.ACTIVE_EVENT_DAYS)
    events = await store.active_events(repo, since=since)
    return events, await store.primary_whats(repo, [e.id for e in events])


async def _remember(
    repo: Repo,
    event_id: str,
    events: list[Event],
    event_text: dict[str, str],
    index: EventIndex,
) -> None:
    """Bring an event just created or changed into the in-memory candidates."""
    event = await store.get_event(repo, event_id)
    if event is None:
        return
    events[:] = [e for e in events if e.id != event_id] + [event]
    event_text.update(await store.primary_whats(repo, [event_id]))
    index.put(event, event_text.get(event_id, ""))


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

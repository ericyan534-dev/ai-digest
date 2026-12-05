"""Merge events that were opened twice for one real-world occurrence.

Pairs of open events that look alike (close in time, close in centred
embedding, sharing an entity) are put to the model; a confirmed pair is merged,
the younger event into the older one.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from itertools import combinations
from typing import Any
from uuid import uuid4

import numpy as np

from aidigest.db.repo import Repo
from aidigest.events import store, tuning
from aidigest.events.candidates import centred_cosine, corpus_mean
from aidigest.events.models import Decision, Event
from aidigest.events.prompts import CONSOLIDATE, load_prompt
from aidigest.events.text import defuse_tags, entity_keys, utc_date
from aidigest.ingest._health import note_error
from aidigest.llm.base import LLMClient
from aidigest.llm.errors import is_transient
from aidigest.llm.ledger import current_run_id, run_scope

logger = logging.getLogger("aidigest.events.consolidate")

STAGE = "consolidate"

SAME_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {"same": {"type": "boolean"}},
    "required": ["same"],
}


class SameReplyError(RuntimeError):
    """A yes-or-no reply could not be read."""


def parse_same(text: str) -> bool:
    """The boolean ``same`` from a ``{"same": bool}`` reply; raises SameReplyError."""
    try:
        payload = json.loads(text)
    except (json.JSONDecodeError, TypeError) as exc:
        raise SameReplyError(f"reply is not JSON: {text[:200]!r}") from exc
    same = payload.get("same") if isinstance(payload, dict) else None
    if not isinstance(same, bool):
        raise SameReplyError(f"reply has no boolean 'same': {text[:200]!r}")
    return same


def _older_first(a: Event, b: Event) -> tuple[Event, Event]:
    return (a, b) if (a.first_seen_at, a.id) <= (b.first_seen_at, b.id) else (b, a)


@dataclass(frozen=True)
class MergePair:
    """Two open events that may be one occurrence; ``drop`` would fold into ``keep``."""

    keep: Event
    drop: Event
    cosine: float
    shared_entities: tuple[str, ...]


def _entities(event: Event) -> set[str]:
    """Every matching key of the event's entities (see ``text.entity_keys``)."""
    return {key for name in event.entities for key in entity_keys(name)}


def _rule(a: Event, b: Event, cosine: float | None) -> MergePair | None:
    """The pair if it passes the merge rule, else None.

    Both open, first seen at most ``MERGE_MAX_DAYS`` apart, neither the other's
    parent, sharing a normalised entity, and with a centred cosine of at least
    ``MERGE_COSINE``. (Two events never share an identity key: each key belongs
    to one event.)
    """
    if a.id == b.id or a.status != "open" or b.status != "open":
        return None
    if abs(a.first_seen_at - b.first_seen_at) > timedelta(days=tuning.MERGE_MAX_DAYS):
        return None
    if a.parent_event_id == b.id or b.parent_event_id == a.id:
        return None
    shared_entities = tuple(sorted(_entities(a) & _entities(b)))
    if not shared_entities:
        return None
    if cosine is None or cosine < tuning.MERGE_COSINE:
        return None
    keep, drop = _older_first(a, b)
    return MergePair(keep, drop, cosine, shared_entities)


def _centred_units(events: list[Event], mean: list[float] | None) -> tuple[np.ndarray, np.ndarray]:
    """Centred unit vectors, one row per event, and which rows exist."""
    dim = next((len(e.embedding) for e in events if e.embedding is not None), 0)
    units = np.zeros((len(events), dim))
    present = np.zeros(len(events), dtype=bool)
    centre = np.asarray(mean, dtype=float) if mean is not None and len(mean) == dim else None
    if mean is not None and centre is None:
        return units, present
    for row, event in enumerate(events):
        if event.embedding is None or len(event.embedding) != dim:
            continue
        vec = np.asarray(event.embedding, dtype=float)
        if centre is not None:
            vec = vec - centre
        norm = float(np.linalg.norm(vec))
        if norm > 0.0:
            units[row] = vec / norm
            present[row] = True
    return units, present


async def _find(repo: Repo, *, since: datetime, mean: list[float] | None) -> list[MergePair]:
    """Merge pairs among open events updated since ``since``, most similar first.

    Only events sharing a normalised entity are compared, and their cosines are
    computed together.
    """
    events = await store.active_events(repo, since=since)
    buckets: dict[str, list[int]] = {}
    for i, event in enumerate(events):
        for name in _entities(event):
            buckets.setdefault(name, []).append(i)
    window = timedelta(days=tuning.MERGE_MAX_DAYS)
    candidates = sorted(
        {
            (i, j)
            for members in buckets.values()
            for i, j in combinations(members, 2)
            if abs(events[i].first_seen_at - events[j].first_seen_at) <= window
        }
    )
    if not candidates:
        return []
    units, present = _centred_units(events, mean)
    left = np.array([i for i, _ in candidates])
    right = np.array([j for _, j in candidates])
    cosines = (units[left] * units[right]).sum(axis=1)
    found: list[MergePair] = []
    for (i, j), cos, ok in zip(candidates, cosines, present[left] & present[right], strict=True):
        if not ok:
            continue
        pair = _rule(events[i], events[j], float(cos))
        if pair is not None:
            found.append(pair)
    found.sort(key=lambda p: (-p.cosine, p.keep.id, p.drop.id))
    return found


async def find_merge_pairs(
    repo: Repo, *, since: datetime, mean: list[float] | None
) -> list[tuple[str, str]]:
    """Open events updated since ``since`` that may be one occurrence, as
    (older id, younger id), most similar first."""
    return [(p.keep.id, p.drop.id) for p in await _find(repo, since=since, mean=mean)]


async def _mean(repo: Repo) -> list[float] | None:
    window = datetime.now(UTC) - timedelta(days=tuning.MEAN_WINDOW_DAYS)
    return corpus_mean(await store.fact_embeddings_since(repo, since=window))


class _History:
    """The latest consolidation decision for each pair of events, loaded once per run
    and kept current as the run records new ones."""

    def __init__(self, decisions: list[Decision]) -> None:
        self.latest: dict[frozenset[str], Decision] = {}
        for d in decisions:
            self.record(d)

    def record(self, decision: Decision) -> None:
        keep, drop = decision.detail.get("keep"), decision.detail.get("drop")
        if isinstance(keep, str) and isinstance(drop, str):
            self.latest[frozenset((keep, drop))] = decision

    def kept_apart(self, pair: MergePair, members: dict[str, int]) -> bool:
        """True when the model kept this pair apart and neither event has gained a
        non-recap member since (a newsletter linking to one is not news)."""
        last = self.latest.get(frozenset((pair.keep.id, pair.drop.id)))
        if last is None or last.verdict != "kept_apart":
            return False
        before = last.detail.get("members") or {}
        return all(
            members.get(e.id, 0) <= int(before.get(e.id, -1)) for e in (pair.keep, pair.drop)
        )


async def _history(repo: Repo) -> _History:
    return _History(await store.decisions_for_stage(repo, stage=STAGE))


async def _plan(
    repo: Repo, *, since: datetime, mean: list[float] | None, history: _History
) -> list[MergePair]:
    found = await _find(repo, since=since, mean=mean)
    ids = sorted({e.id for p in found for e in (p.keep, p.drop)})
    members = await store.core_member_counts(repo, ids)
    return [p for p in found if not history.kept_apart(p, members)]


async def plan_merges(
    repo: Repo, *, since: datetime, mean: list[float] | None = None
) -> list[MergePair]:
    """The pairs a consolidation run would ask about now, without asking or writing.

    ``mean`` defaults to the corpus mean the run would use.
    """
    if mean is None:
        mean = await _mean(repo)
    return await _plan(repo, since=since, mean=mean, history=await _history(repo))


async def consolidate(repo: Repo, *, llm: LLMClient, since: datetime) -> dict[str, int]:
    """Ask about each merge pair and merge the confirmed ones.

    Each pair is resolved through earlier merges and checked against the rule
    again with the events as they are now; a pair that now names one event, no
    longer passes, or was kept apart with no new non-recap members since, is not
    asked. Every answer, and every unusable reply, is logged as a decision under
    the enclosing run id, or a new one.
    """
    run_id = current_run_id() or f"consolidate-{uuid4().hex[:12]}"
    with run_scope(run_id):
        return await _consolidate(repo, llm=llm, since=since)


async def _consolidate(repo: Repo, *, llm: LLMClient, since: datetime) -> dict[str, int]:
    mean = await _mean(repo)
    history = await _history(repo)
    counts = {"checked": 0, "merged": 0}
    for planned in await _plan(repo, since=since, mean=mean, history=history):
        a = await store.resolve_open_event(repo, planned.keep.id)
        b = await store.resolve_open_event(repo, planned.drop.id)
        pair = _rule(a, b, centred_cosine(a.embedding, b.embedding, mean))
        if pair is None:
            continue
        keep, drop = pair.keep, pair.drop
        members = await store.core_member_counts(repo, [keep.id, drop.id])
        if history.kept_apart(pair, members):
            continue
        text = await store.primary_whats(repo, [keep.id, drop.id])
        detail: dict[str, Any] = {
            "keep": keep.id,
            "drop": drop.id,
            "cosine": pair.cosine,
            "shared_entities": list(pair.shared_entities),
            "titles": {keep.id: keep.title, drop.id: drop.title},
            "n_items": {keep.id: keep.n_items, drop.id: drop.n_items},
            "members": {e.id: members.get(e.id, 0) for e in (keep, drop)},
        }
        try:
            reply = await llm.generate_detailed(
                _prompt(keep, drop, text), stage=STAGE, json_schema=SAME_SCHEMA
            )
        except Exception as exc:
            if not is_transient(exc):
                raise
            # Not a verdict: the pair is asked again on a later run.
            note_error(exc)
            logger.warning("consolidate call for %s and %s failed: %r", keep.id, drop.id, exc)
            history.record(await _log(repo, drop.id, "failed", {**detail, "error": repr(exc)}))
            continue
        counts["checked"] += 1
        try:
            same = parse_same(reply.text)
        except SameReplyError as exc:
            logger.warning("consolidate reply for %s and %s unusable: %s", keep.id, drop.id, exc)
            history.record(await _log(repo, drop.id, "unusable", {**detail, "error": str(exc)}))
            continue
        if same:
            await store.merge_events(repo, keep.id, drop.id)
            counts["merged"] += 1
        history.record(await _log(repo, drop.id, "merged" if same else "kept_apart", detail))
    return counts


async def _log(repo: Repo, subject: str, verdict: str, detail: dict[str, Any]) -> Decision:
    decision = Decision(
        stage="consolidate",
        subject=subject,
        verdict=verdict,
        detail=detail,
        run_id=current_run_id(),
    )
    await store.log_decision(repo, decision)
    return decision


def _prompt(a: Event, b: Event, text: dict[str, str]) -> str:
    cards = [
        f'<event n="{n}">\n'
        f"title: {_inert(e.title)}\n"
        f"type: {e.event_type}\n"
        f"what: {_inert(text.get(e.id, ''))}\n"
        f"entities: {_inert(', '.join(e.entities))}\n"
        f"date: {(e.event_date or utc_date(e.first_seen_at)).isoformat()}\n"
        "</event>"
        for n, e in enumerate((a, b), start=1)
    ]
    return load_prompt(CONSOLIDATE) + "\n\n" + "\n".join(cards)


def _inert(text: str) -> str:
    return defuse_tags(" ".join(text.split()), "event")


__all__ = [
    "MergePair",
    "SAME_SCHEMA",
    "STAGE",
    "SameReplyError",
    "consolidate",
    "find_merge_pairs",
    "parse_same",
    "plan_merges",
]

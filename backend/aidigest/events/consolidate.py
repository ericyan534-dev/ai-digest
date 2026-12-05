"""Merge events that were opened twice for one real-world occurrence.

Pairs of open events that look alike (close in time, close in centred
embedding, sharing an entity) are put to the model; a confirmed pair is merged,
the younger event into the older one.
"""

from __future__ import annotations

import json
import logging
from datetime import UTC, datetime, timedelta
from itertools import combinations
from typing import Any

from aidigest.db.repo import Repo
from aidigest.events import store, tuning
from aidigest.events.candidates import centred_cosine, corpus_mean
from aidigest.events.models import Decision, Event
from aidigest.events.prompts import CONSOLIDATE, load_prompt
from aidigest.events.text import defuse_tags, norm_entity, utc_date
from aidigest.llm.base import LLMClient
from aidigest.llm.ledger import current_run_id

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


async def find_merge_pairs(
    repo: Repo, *, since: datetime, mean: list[float] | None
) -> list[tuple[str, str]]:
    """Open events updated since ``since`` that may be one occurrence, as
    (older id, younger id), most similar first."""
    events = await store.active_events(repo, since=since)
    entities = {e.id: {n for x in e.entities if (n := norm_entity(x))} for e in events}
    window = timedelta(days=tuning.MERGE_MAX_DAYS)
    found: list[tuple[float, str, str]] = []
    for a, b in combinations(events, 2):
        if abs(a.first_seen_at - b.first_seen_at) > window:
            continue
        if not entities[a.id] & entities[b.id]:
            continue
        cosine = centred_cosine(a.embedding, b.embedding, mean)
        if cosine is None or cosine < tuning.MERGE_COSINE:
            continue
        older, younger = _older_first(a, b)
        found.append((cosine, older.id, younger.id))
    found.sort(key=lambda x: (-x[0], x[1], x[2]))
    return [(older, younger) for _, older, younger in found]


async def consolidate(repo: Repo, *, llm: LLMClient, since: datetime) -> dict[str, int]:
    """Ask about each merge pair and merge the confirmed ones.

    A pair whose events were already merged together earlier in the run is not
    asked again. Every answer, and every unusable reply, is logged as a decision.
    """
    window = datetime.now(UTC) - timedelta(days=tuning.MEAN_WINDOW_DAYS)
    mean = corpus_mean(await store.fact_embeddings_since(repo, since=window))
    pairs = await find_merge_pairs(repo, since=since, mean=mean)
    counts = {"checked": 0, "merged": 0}
    for first_id, second_id in pairs:
        a = await store.resolve_open_event(repo, first_id)
        b = await store.resolve_open_event(repo, second_id)
        if a.id == b.id:
            continue
        keep, drop = _older_first(a, b)
        text = await store.primary_whats(repo, [keep.id, drop.id])
        reply = await llm.generate_detailed(
            _prompt(keep, drop, text), stage=STAGE, json_schema=SAME_SCHEMA
        )
        counts["checked"] += 1
        detail: dict[str, Any] = {
            "keep": keep.id,
            "drop": drop.id,
            "cosine": centred_cosine(keep.embedding, drop.embedding, mean),
        }
        try:
            same = parse_same(reply.text)
        except SameReplyError as exc:
            logger.warning("consolidate reply for %s and %s unusable: %s", keep.id, drop.id, exc)
            await _log(repo, drop.id, "unusable", {**detail, "error": str(exc)})
            continue
        if same:
            await store.merge_events(repo, keep.id, drop.id)
            counts["merged"] += 1
        await _log(repo, drop.id, "merged" if same else "kept_apart", detail)
    return counts


async def _log(repo: Repo, subject: str, verdict: str, detail: dict[str, Any]) -> None:
    await store.log_decision(
        repo,
        Decision(
            stage="consolidate",
            subject=subject,
            verdict=verdict,
            detail=detail,
            run_id=current_run_id(),
        ),
    )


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
    "SAME_SCHEMA",
    "STAGE",
    "SameReplyError",
    "consolidate",
    "find_merge_pairs",
    "parse_same",
]

"""Editorial judgment over fused events: a factual checklist and a list ranking.

The checklist asks the model four literal questions per event, ten events per
call. The list ranking shows the top events by fused score to the model
several times, each time in a different seeded order, under the owner's
headline policy, and merges the orders by Borda count so no single reading or
card position decides the lead. Every unusable reply is dropped; with nothing
usable the fused order stands and the result is marked degraded.

Only the failures listed in ``replies.TOLERATED_CALL_ERRORS`` and unusable
replies are tolerated. Budget, configuration and programming errors propagate
to the caller and cancel the calls still running.
"""

from __future__ import annotations

import asyncio
import logging
import random
from collections.abc import Collection, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from aidigest.llm.base import LLMClient
from aidigest.ranking import tuning
from aidigest.ranking.models import Checklist, ScoredEvent
from aidigest.ranking.prompts import EVENT_CHECKLIST, RANK_LIST, load_prompt
from aidigest.ranking.replies import (
    event_blocks,
    generate_reply,
    json_object,
    one_line,
    reply_number,
    run_all,
)
from aidigest.ranking.signals import (
    Member,
    engagement_value,
    independent_sources,
    outlets_besides_primary,
)

logger = logging.getLogger("aidigest.ranking.editorial")

CHECKLIST_STAGE = "event_checklist"
RANK_STAGE = "rank_list"

_POLICY_MARKER = "{{headline_policy}}"
_DEFAULT_POLICY_PATH = Path(__file__).resolve().parents[2] / "headline_policy.md"

# No length, count or numeric bounds: the API rejects schemas that carry them.
# Bounds are enforced after parsing.
_CHECKLIST_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "events": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "n": {"type": "integer"},
                    "primary_source": {"type": "boolean"},
                    "new_capability_or_number": {"type": "boolean"},
                    "independent_outlets": {"type": "integer"},
                    "affects": {"type": "string"},
                },
                "required": [
                    "n", "primary_source", "new_capability_or_number", "independent_outlets",
                    "affects",
                ],
            },
        }
    },
    "required": ["events"],
}  # fmt: skip

_RANK_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "order": {"type": "array", "items": {"type": "integer"}},
        "quiet": {"type": "boolean"},
    },
    "required": ["order", "quiet"],
}


class ChecklistError(RuntimeError):
    """A checklist reply could not be used."""


class RankListError(RuntimeError):
    """A list-ranking reply could not be used."""


@dataclass(frozen=True)
class RankResult:
    """The merged order of the offered events, the quiet votes and whether it fell back."""

    order: list[str] = field(default_factory=list)
    quiet_votes: int = 0
    degraded: bool = False


# ------------------------------------------------------------------- cards
def _primary_member(scored: ScoredEvent, members: list[Member]) -> Member | None:
    """The event's primary item, else its first primary-role member, else None."""
    pid = scored.event.primary_item_id
    by_id = next((m for m in members if m.item.id == pid), None)
    return by_id or next((m for m in members if m.role == "primary"), None)


def _primary_fact(scored: ScoredEvent, members: list[Member]) -> str:
    """The primary item's fact; else the first primary member's; else the first stated fact."""
    pid = scored.event.primary_item_id
    ranked = sorted(
        members,
        key=lambda m: (m.item.id != pid, m.role != "primary"),
    )
    for m in ranked:
        if m.facts is not None and m.facts.what.strip():
            return one_line(m.facts.what)[: tuning.CARD_FACT_MAX_CHARS]
    return ""


def card(scored: ScoredEvent, members: list[Member], *, developing: int = 0) -> str:
    """A few plain lines describing an event for the model to judge.

    ``developing`` is the number of new items an older event gained in the window;
    when positive the card says the story is developing.
    """
    event = scored.event
    when = event.event_date or event.first_seen_at.date()

    listed: list[str] = []
    for m in members:
        entry = f"{m.item.source} ({m.role})"
        if entry not in listed:
            listed.append(entry)
    sources = ", ".join(listed[: tuning.CARD_MAX_SOURCES]) or "(none)"
    if len(listed) > tuning.CARD_MAX_SOURCES:
        sources += f", and {len(listed) - tuning.CARD_MAX_SOURCES} more"

    best: tuple[float, str, str] | None = None
    for m in members:
        value = engagement_value(m.item)
        if value is not None and (best is None or value > best[0]):
            liked_only = all(m.item.metrics.get(k) is None for k in ("upvotes", "hf_upvotes"))
            unit = "likes" if liked_only else "upvotes"
            best = (value, unit, m.item.source)
    engagement = f"{best[0]:g} {best[1]} on {best[2]}" if best else "none recorded"

    follow_up = "yes, continues an earlier event" if event.parent_event_id else "no"
    lines = [
        f"title: {one_line(event.title)}",
        f"type: {event.event_type} (topic: {event.topic})",
        f"date: {when.isoformat()}",
        f"sources: {sources}",
        f"sources carrying it: {independent_sources(members)}",
        f"independent outlets besides the primary: "
        f"{outlets_besides_primary(members, _primary_member(scored, members))}",
        f"fact: {_primary_fact(scored, members) or '(none)'}",
        f"engagement: {engagement}",
        f"follow-up: {follow_up}",
    ]
    if developing:
        lines.append(f"developing: yes, {developing} new items in this window")
    return "\n".join(lines)


# -------------------------------------------------------------- checklists
async def _ask_checklist(
    ids: list[str], cards: dict[str, str], *, llm: LLMClient
) -> dict[str, Checklist]:
    prompt = load_prompt(EVENT_CHECKLIST) + "\n\n" + event_blocks(ids, cards)
    text = await generate_reply(
        llm, prompt, stage=CHECKLIST_STAGE, schema=_CHECKLIST_SCHEMA, error=ChecklistError
    )
    entries = json_object(text, ChecklistError).get("events")
    if not isinstance(entries, list):
        raise ChecklistError("reply has no 'events' list")
    found: dict[str, Checklist] = {}
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        n = reply_number(entry.get("n"), len(ids))
        if n is None or ids[n - 1] in found:
            continue
        primary, new, outlets = (
            entry.get("primary_source"),
            entry.get("new_capability_or_number"),
            entry.get("independent_outlets"),
        )
        if not isinstance(primary, bool) or not isinstance(new, bool):
            continue
        if not isinstance(outlets, int) or isinstance(outlets, bool):
            continue
        affects = entry.get("affects")
        found[ids[n - 1]] = Checklist(
            primary_source=primary,
            new_capability_or_number=new,
            independent_outlets=min(max(outlets, 0), tuning.CHECKLIST_MAX_OUTLETS),
            affects=(
                one_line(affects)[: tuning.CHECKLIST_AFFECTS_MAX_CHARS]
                if isinstance(affects, str)
                else ""
            ),
        )
    return found


async def checklists(
    scored: list[ScoredEvent], cards: dict[str, str], *, llm: LLMClient
) -> tuple[dict[str, Checklist], list[str]]:
    """The checklist for each event the model answered, and the ids whose call was lost.

    Events go to the model ``CHECKLIST_BATCH_SIZE`` at a time, at most
    ``CHECKLIST_CONCURRENCY`` calls at once. An event the reply leaves out gets
    no checklist. Every event of a call whose reply is unusable is listed in
    the second element, so the caller can mark the day degraded.
    """
    ids = [s.event.id for s in scored]
    size = tuning.CHECKLIST_BATCH_SIZE
    batches = [ids[i : i + size] for i in range(0, len(ids), size)]
    gate = asyncio.Semaphore(tuning.CHECKLIST_CONCURRENCY)

    async def run(batch: list[str]) -> dict[str, Checklist] | None:
        async with gate:
            try:
                return await _ask_checklist(batch, cards, llm=llm)
            except ChecklistError as exc:
                logger.warning(
                    "event_checklist reply for %d event(s) unusable: %s", len(batch), exc
                )
                return None

    found: dict[str, Checklist] = {}
    lost: list[str] = []
    for batch, part in zip(batches, await run_all([run(b) for b in batches]), strict=True):
        if part is None:
            lost.extend(batch)
        else:
            found.update(part)
    return found, lost


# ------------------------------------------------------------- list ranking
def borda(orders: list[list[str]], offered: list[str]) -> list[str]:
    """Merge orders of the offered events by Borda count, ranking every offered event.

    ``offered`` is in fused order. Each order is first cleaned: ids not offered
    are dropped, a repeat counts at its first place, and offered ids the order
    leaves out follow in fused order. An event at place ``p`` (0-based) then
    gets ``len(offered) - p`` points. Ties go to the better fused place.
    """
    position = {eid: i for i, eid in enumerate(offered)}
    points = dict.fromkeys(offered, 0)
    for order in orders:
        cleaned = list(dict.fromkeys(eid for eid in order if eid in position))
        seen = set(cleaned)
        cleaned += [eid for eid in offered if eid not in seen]
        for place, eid in enumerate(cleaned):
            points[eid] += len(offered) - place
    return sorted(offered, key=lambda eid: (-points[eid], position[eid]))


def _rank_prompt(shown: list[str], cards: dict[str, str], policy: str) -> str:
    template = load_prompt(RANK_LIST).replace(_POLICY_MARKER, policy.strip())
    return template + "\n\n" + event_blocks(shown, cards)


async def _ask_rank(
    shown: list[str], cards: dict[str, str], *, llm: LLMClient, policy: str
) -> tuple[list[str], bool]:
    """One call: the shown ids in the model's order (unknown numbers dropped) and its quiet vote.

    A reply that orders none of the shown events is unusable.
    """
    text = await generate_reply(
        llm,
        _rank_prompt(shown, cards, policy),
        stage=RANK_STAGE,
        schema=_RANK_SCHEMA,
        error=RankListError,
    )
    payload = json_object(text, RankListError)
    order, quiet = payload.get("order"), payload.get("quiet")
    if not isinstance(order, list):
        raise RankListError("reply has no 'order' list")
    if not isinstance(quiet, bool):
        raise RankListError("reply has no boolean 'quiet'")
    numbers = [n for raw in order if (n := reply_number(raw, len(shown))) is not None]
    if not numbers:
        raise RankListError("reply orders none of the offered events")
    return [shown[n - 1] for n in numbers], quiet


async def rank_list(
    scored: list[ScoredEvent],
    cards: dict[str, str],
    *,
    llm: LLMClient,
    policy: str,
    shuffles: int = tuning.RANK_SHUFFLES,
    seed: int | str | None = None,
    forced: Mapping[str, int] | Collection[str] = (),
) -> RankResult:
    """Order the offered events (see ``offer``) as the model judges them, over shuffled calls.

    ``seed`` fixes the card orders; pass the issue date (for example
    ``"2026-12-05"``) so each day gets its own orders and a re-run repeats them.
    With no seed, the date of the newest offered event is used. Call ``i``
    shuffles with ``random.Random(f"{seed}:{i}")``, so nearby seeds share no
    orders. The usable replies are merged with ``borda``; ``quiet_votes``
    counts the usable replies that found nothing worth leading.
    """
    offered = offer(scored, forced)
    if not offered:
        return RankResult()
    if seed is None:
        by_id = {s.event.id: s for s in scored}
        seed = max(by_id[eid].event.first_seen_at for eid in offered).date().isoformat()

    async def run(i: int) -> tuple[list[str], bool] | None:
        shown = list(offered)
        random.Random(f"{seed}:{i}").shuffle(shown)
        try:
            return await _ask_rank(shown, cards, llm=llm, policy=policy)
        except RankListError as exc:
            logger.warning("rank_list call %d unusable: %s", i, exc)
            return None

    replies = [r for r in await run_all([run(i) for i in range(shuffles)]) if r is not None]
    if not replies:
        return RankResult(order=offered, quiet_votes=0, degraded=True)
    return RankResult(
        order=borda([order for order, _ in replies], offered),
        quiet_votes=sum(1 for _, quiet in replies if quiet),
        degraded=False,
    )


def offer(scored: list[ScoredEvent], forced: Mapping[str, int] | Collection[str] = ()) -> list[str]:
    """The events shown to the list ranking.

    The top ``RANK_LIST_SIZE`` by fused score, then the ``forced`` events not
    among them (widely carried or authoritative news that fusion placed lower),
    up to ``RANK_LIST_MAX`` in all. Forced events are taken strongest first,
    then by their source count when ``forced`` maps ids to it, then fused order.
    """
    ordered = sorted(
        scored, key=lambda s: (-s.fused, -s.event.first_seen_at.timestamp(), s.event.id)
    )
    top = [s.event.id for s in ordered[: tuning.RANK_LIST_SIZE]]
    chosen = set(top)
    counts = forced if isinstance(forced, Mapping) else {}
    position = {s.event.id: i for i, s in enumerate(ordered)}
    extra = sorted(
        (s for s in ordered if s.event.id in forced and s.event.id not in chosen),
        key=lambda s: (-s.strength, -counts.get(s.event.id, 0), position[s.event.id]),
    )
    return (top + [s.event.id for s in extra])[: max(tuning.RANK_LIST_MAX, len(top))]


def load_policy(path: str | None = None) -> str:
    """The headline policy text, from ``path`` or the shipped ``headline_policy.md``."""
    policy_path = Path(path) if path else _DEFAULT_POLICY_PATH
    if not policy_path.is_file():
        raise FileNotFoundError(f"headline policy not found: {policy_path}")
    return policy_path.read_text(encoding="utf-8").strip()


__all__ = [
    "CHECKLIST_STAGE",
    "ChecklistError",
    "RANK_STAGE",
    "RankListError",
    "RankResult",
    "borda",
    "card",
    "checklists",
    "load_policy",
    "offer",
    "rank_list",
]

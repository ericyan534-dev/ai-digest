"""Assemble a ranked day from the events in a window, with what earlier issues carried.

Order of work:

1. The window's events: open events first seen in the window, plus events an
   earlier issue carried that gained a primary member published in the window.
2. Signals per event against a trailing reference, fused into one score.
3. Papers go to the papers funnel; a widely covered paper also competes as news.
4. Events an earlier issue carried as lead or top, and events whose primary
   item is stale, cannot lead or be a top story.
5. With the model: checklists, then the shuffled list ranking under the
   headline policy. Without it: fused order.
6. Slots: lead, top, brief (personal order, mutes applied), paper, pulse,
   update; ranks run 1..n in that order. Mutes never touch lead, top or update.

Budget and configuration errors propagate; a step whose model reply is
unusable falls back and is named in ``RankedDay.degraded``.
"""

from __future__ import annotations

import logging
import math
from collections import Counter
from collections.abc import Sequence
from datetime import datetime, timedelta

from aidigest.db.repo import Repo
from aidigest.events import store
from aidigest.events.candidates import corpus_mean
from aidigest.events.facts import PAPER_SOURCES
from aidigest.events.models import Event, EventType
from aidigest.events.text import tokens
from aidigest.ingest.enrich_store import discussion_counts, metrics_as_of
from aidigest.llm.base import LLMClient
from aidigest.models import Item
from aidigest.ranking import memory, tuning
from aidigest.ranking.editorial import card, checklists, load_policy, offer, rank_list
from aidigest.ranking.fusion import fuse
from aidigest.ranking.models import Placement, RankedDay, ScoredEvent, Slot
from aidigest.ranking.papers import PaperResult, has_code, select_papers
from aidigest.ranking.personal import (
    Interests,
    embed_interests,
    is_muted,
    load_interests,
    rerank,
    score,
)
from aidigest.ranking.signals import (
    Member,
    compute,
    configured_authority,
    independent_sources,
    is_found,
    metrics_engagement,
    publisher_authority,
    source_identity,
)
from aidigest.ranking.tier import day_tier

logger = logging.getLogger("aidigest.ranking.select")

# Types that say nothing about what happened; any other type is concrete.
_VAGUE = frozenset({"opinion", "other"})
# Roles that talk about an event rather than report it; they do not vote on its type.
_TALK = frozenset({"discussion", "reaction"})

_REPEAT_PLACEMENTS = frozenset({"lead", "top", "update"})


# ------------------------------------------------------------------ loading
async def _window_events(repo: Repo, start: datetime, end: datetime) -> list[Event]:
    """Open events first seen in ``[start, end)``, and older open events that gained a
    member carrying them (not a recap, discussion or reaction) published in it."""
    async with repo.connection() as conn:
        cur = await conn.execute(
            """
            SELECT id FROM events
            WHERE status = 'open' AND first_seen_at >= %(start)s AND first_seen_at < %(end)s
            UNION
            SELECT e.id FROM events e
            JOIN event_items ei ON ei.event_id = e.id
                 AND ei.role NOT IN ('recap', 'discussion', 'reaction')
            JOIN items i ON i.id = ei.item_id
            WHERE e.status = 'open' AND e.first_seen_at < %(start)s
              AND i.published_at >= %(start)s AND i.published_at < %(end)s
            """,
            {"start": start, "end": end},
        )
        ids = [str(r[0]) for r in await cur.fetchall()]
    return await store.get_events(repo, ids)


async def aliases(repo: Repo, event_ids: list[str]) -> dict[str, str]:
    """Every id each event has had, mapped to the event: itself and the events merged into it."""
    async with repo.connection() as conn:
        cur = await conn.execute(
            """
            WITH RECURSIVE chain(id, root) AS (
                SELECT id, id FROM events WHERE id = ANY(%s)
                UNION
                SELECT e.id, c.root FROM events e JOIN chain c ON e.merged_into = c.id
            )
            SELECT id, root FROM chain
            """,
            (event_ids,),
        )
        return {str(r[0]): str(r[1]) for r in await cur.fetchall()}


async def _carried(
    repo: Repo, event_ids: list[str], before: datetime, *, written_only: bool = True
) -> dict[str, set[str]]:
    """Every placement earlier issues gave each event, under any id it has had.

    The whole history counts, not only the latest carry: a story that led and
    was then shown as an update has still led.
    """
    names = await aliases(repo, event_ids)
    found = await memory.placements(repo, list(names), before=before, written_only=written_only)
    out: dict[str, set[str]] = {}
    for alias, places in found.items():
        out.setdefault(names[alias], set()).update(places)
    return out


async def _members(
    repo: Repo, event_ids: list[str], as_of: datetime
) -> tuple[dict[str, list[Member]], int]:
    """Each event's members as they stood at ``as_of``, and how many lacked a metrics snapshot.

    Only items published before ``as_of`` count (assignment times are not used:
    history was backfilled and assigned later). Each item carries its latest
    metrics snapshot taken at or before ``as_of``; an item with stored metrics
    but no such snapshot keeps them and is counted as a fallback.
    """
    async with repo.connection() as conn:
        cur = await conn.execute(
            "SELECT ei.event_id, ei.item_id, ei.role FROM event_items ei "
            "JOIN items i ON i.id = ei.item_id "
            "WHERE ei.event_id = ANY(%s) AND i.published_at < %s "
            "ORDER BY i.published_at, ei.item_id",
            (event_ids, as_of),
        )
        rows = [(str(r[0]), str(r[1]), str(r[2])) for r in await cur.fetchall()]
    item_ids = list(dict.fromkeys(item_id for _, item_id, _ in rows))
    snapshots = await metrics_as_of(repo, item_ids, as_of)
    items = {}
    fallbacks = 0
    for it in await repo.get_items_by_ids(item_ids):
        if it.id in snapshots:
            it = it.model_copy(update={"metrics": snapshots[it.id]})
        elif it.metrics:
            fallbacks += 1
        items[it.id] = it
    facts = await store.get_facts(repo, item_ids)
    out: dict[str, list[Member]] = {eid: [] for eid in event_ids}
    for eid, item_id, role in rows:
        if item_id in items:
            out[eid].append(Member(items[item_id], facts.get(item_id), role))  # type: ignore[arg-type]
    return out, fallbacks


def _as_of_event(event: Event, members: list[Member]) -> Event:
    """The event as its members published before the cutoff describe it.

    The primary item is the earliest-published primary-role member, else the
    earliest member (as the store chooses it), and the title comes from that
    item's facts. The type comes from all the members (``_as_of_type``) and the
    embedding from all of them too. A later headline or a later primary
    therefore cannot leak into a past day.
    """
    primaries = [m for m in members if m.role == "primary"]
    lead = min(primaries or members, key=lambda m: (m.item.published_at, m.item.id))
    facts = lead.facts
    return event.model_copy(
        update={
            "primary_item_id": lead.item.id,
            "title": (facts.what if facts is not None and facts.what else lead.item.title),
            "event_type": _as_of_type(members, event.event_type, lead),
            "embedding": _as_of_embedding(members),
        }
    )


def _authority(item: Item) -> float:
    """Authority an item carries: its publisher's when found through a discovery feed,
    else its source's."""
    return publisher_authority(item) if is_found(item) else configured_authority(item.source)


def _as_of_type(
    members: list[Member], stored: EventType, primary: Member | None = None
) -> EventType:
    """The event's type, voted on by the outlets that carry it.

    Voters are non-recap members with facts, discussion threads and reactions
    aside (they vote only when nothing else has facts). Each outlet
    (``source_identity``) votes once, with the type of its earliest concrete
    member, weighted by its source's authority. The primary's concrete type
    stands unless a different concrete type is backed by a strictly greater
    total authority than the primary's type; with no concrete primary, the
    heaviest type wins, ties to the highest single authority, then the earliest.
    ``opinion`` only when every voter is an opinion and fewer than
    ``NEWS_MIN_OUTLETS`` independent outlets carry the event; ``other`` when none
    is concrete otherwise. Without any facts, ``stored``.
    """
    with_facts = [m for m in members if m.role != "recap" and m.facts is not None]
    voters = [m for m in with_facts if m.role not in _TALK] or with_facts
    if not voters:
        return stored
    concrete = [m for m in voters if _fact_type(m) not in _VAGUE]
    if not concrete:
        # Several outlets carrying it make it news, whatever form the items take.
        if independent_sources(members) >= tuning.NEWS_MIN_OUTLETS:
            return "other"
        return "opinion" if all(_fact_type(m) == "opinion" for m in voters) else "other"

    if primary is None:
        primaries = [m for m in members if m.role == "primary"]
        primary = min(primaries or members, key=_earliest)
    ballots: dict[str, Member] = {}
    for m in sorted(concrete, key=lambda m: (m is not primary, *_earliest(m))):
        ballots.setdefault(source_identity(m.item), m)
    weight: dict[EventType, float] = {}
    for m in ballots.values():
        t = _fact_type(m)
        weight[t] = weight.get(t, 0.0) + _authority(m.item)

    primary_type = _fact_type(primary) if primary in concrete else None
    if primary_type is not None:
        rival = max((t for t in weight if t != primary_type), key=lambda t: weight[t], default=None)
        if rival is None or weight[rival] <= weight[primary_type]:
            return primary_type
        return rival
    best = max(weight.values())
    tied = [m for m in ballots.values() if weight[_fact_type(m)] == best]
    pick = min(tied, key=lambda m: (-_authority(m.item), *_earliest(m)))
    return _fact_type(pick)


def _fact_type(m: Member) -> EventType:
    return m.facts.event_type if m.facts is not None else "other"


def _earliest(m: Member) -> tuple[datetime, str]:
    return (m.item.published_at, m.item.id)


def _is_paper(event: Event, members: list[Member]) -> bool:
    """A paper for the papers funnel: typed ``paper`` with its primary from a paper source."""
    m = _primary(event, members)
    return event.event_type == "paper" and m is not None and m.item.source in PAPER_SOURCES


def _forced(event: Event, members: list[Member]) -> bool:
    """News the list ranking must see whatever its fused place: carried by several
    independent sources, or a release, deal, policy or incident from an authoritative one.
    Discussion threads and reactions count towards neither."""
    if independent_sources(members) >= tuning.FORCED_MIN_SOURCES:
        return True
    return event.event_type in tuning.FORCED_TYPES and any(
        m.role != "recap"
        and m.role not in _TALK
        and _authority(m.item) >= tuning.FORCED_MIN_AUTHORITY
        for m in members
    )


def _as_of_embedding(members: list[Member]) -> list[float] | None:
    """The normalised mean fact embedding of the members, recaps aside, as the store builds it."""
    vectors = [
        m.facts.embedding
        for m in members
        if m.role != "recap" and m.facts is not None and m.facts.embedding is not None
    ]
    mean = corpus_mean(vectors)
    if mean is None:
        return None
    norm = math.sqrt(sum(x * x for x in mean))
    return [x / norm for x in mean] if norm > 0.0 else None


async def trailing_reference(
    repo: Repo, *, window_start: datetime, as_of: datetime, exclude_items: Sequence[str]
) -> tuple[dict[str, list[float]], int]:
    """Each source's engagement over the ``REFERENCE_DAYS`` before the window, as of ``as_of``.

    Items of the events being scored are excluded, so an event is never
    compared against itself. Each item's latest metrics snapshot at or before
    ``as_of`` is used; the second value counts items that had none and fell
    back to their stored metrics.
    """
    async with repo.connection() as conn:
        cur = await conn.execute(
            """
            SELECT i.source, COALESCE(m.metrics, i.metrics),
                   m.metrics IS NULL AND i.metrics <> '{}'::jsonb
            FROM items i
            LEFT JOIN LATERAL (
                SELECT metrics FROM item_metrics im
                WHERE im.item_id = i.id AND im.observed_at <= %(as_of)s
                ORDER BY im.observed_at DESC LIMIT 1
            ) m ON true
            WHERE i.published_at >= %(since)s AND i.published_at < %(start)s
              AND NOT (i.id = ANY(%(exclude)s))
            """,
            {
                "as_of": as_of,
                "since": window_start - timedelta(days=tuning.REFERENCE_DAYS),
                "start": window_start,
                "exclude": list(exclude_items),
            },
        )
        rows = await cur.fetchall()
    reference: dict[str, list[float]] = {}
    fallbacks = 0
    for source, metrics, fallback in rows:
        fallbacks += bool(fallback)
        value = metrics_engagement(metrics or {})
        if value is not None:
            reference.setdefault(str(source), []).append(value)
    return reference, fallbacks


async def _corpus_mean(repo: Repo, start: datetime, window: list[Event]) -> list[float] | None:
    """Mean embedding of the window's events and the events of the trailing reference period.

    Personal scores and mutes compare centred vectors, so a topic every event
    shares does not count as a match. Window events use their embeddings as of
    the cutoff; earlier events use their stored ones.
    """
    async with repo.connection() as conn:
        cur = await conn.execute(
            "SELECT embedding FROM events WHERE status = 'open' AND embedding IS NOT NULL "
            "AND first_seen_at >= %s AND first_seen_at < %s",
            (start - timedelta(days=tuning.REFERENCE_DAYS), start),
        )
        rows = await cur.fetchall()
    vectors = [[float(x) for x in r[0]] for r in rows]
    vectors += [e.embedding for e in window if e.embedding is not None]
    return corpus_mean(vectors)


async def _failed_sources(repo: Repo, start: datetime, end: datetime) -> list[str]:
    async with repo.connection() as conn:
        cur = await conn.execute(
            "SELECT DISTINCT source FROM source_runs "
            "WHERE status = 'error' AND started_at >= %s AND started_at < %s ORDER BY source",
            (start, end),
        )
        return [str(r[0]) for r in await cur.fetchall()]


# ------------------------------------------------------------------ helpers
def _primary(event: Event, members: list[Member]) -> Member | None:
    for m in members:
        if m.item.id == event.primary_item_id:
            return m
    return next((m for m in members if m.role == "primary"), members[0] if members else None)


def _primary_text(event: Event, members: list[Member]) -> str:
    m = _primary(event, members)
    return m.facts.what if m is not None and m.facts is not None else ""


def _new_primary(members: list[Member], start: datetime, end: datetime) -> bool:
    return any(m.role == "primary" and start <= m.item.published_at < end for m in members)


def _is_stale(event: Event, members: list[Member], start: datetime) -> bool:
    m = _primary(event, members)
    cutoff = start - timedelta(hours=tuning.STALE_LEAD_HOURS)
    return m is not None and m.item.published_at < cutoff


def _mute_hit(
    title: str,
    text: str,
    event: Event,
    interests: Interests,
    mute_vectors: list[list[float]],
    mean: list[float] | None,
) -> str | None:
    """The first mute an event matches, by keyword or meaning, or None."""
    for k, mute in enumerate(interests.mutes):
        vectors = mute_vectors[k : k + 1]
        if is_muted(title, text, [mute], embedding=event.embedding, mute_vectors=vectors,
                    mean=mean):  # fmt: skip
            return mute
    return None


def _comments(metrics: dict[str, object]) -> int:
    """The ``comments`` metric as an integer; 0 when absent or not a number."""
    value = metrics.get("comments")
    try:
        return int(float(value))  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return 0


def _check_slots(placed: list[tuple[str, Placement, str]]) -> None:
    """Only a paper may hold a second slot, and then only one of them may be ``paper``."""
    held: dict[str, list[str]] = {}
    for eid, placement, _ in placed:
        held.setdefault(eid, []).append(placement)
    for eid, places in held.items():
        if len(places) > 1 and (len(places) > 2 or places.count("paper") != 1):
            raise RuntimeError(f"event {eid} placed more than once: {places}")


# ------------------------------------------------------------------ ranking
async def rank_window(
    repo: Repo,
    *,
    llm: LLMClient,
    window_start: datetime,
    window_end: datetime,
    interests: Interests | None = None,
    run_model: bool = True,
    memory_written_only: bool = True,
) -> RankedDay:
    """Rank the events of ``[window_start, window_end)`` into a day's slots.

    Earlier coverage counts only issues whose document was written, unless
    ``memory_written_only`` is False (a replay that only ranks must remember its own days).

    Everything is read as of ``window_end``: members published before it,
    metrics snapshots and discussions taken at or before it. A past day ranked
    again therefore sees what it would have seen at its cutoff.

    ``run_model=False`` makes no generation call (fused order, personal-score
    order, the top of the paper rank); interests are still embedded.
    """
    start, end = window_start, window_end
    events = await _window_events(repo, start, end)
    members, member_fallbacks = await _members(repo, [e.id for e in events], end)
    events = [_as_of_event(e, members[e.id]) for e in events if members[e.id]]
    carried = await _carried(
        repo, [e.id for e in events], before=start, written_only=memory_written_only
    )
    # An older event is here because it gained a carrying member in the window;
    # unless it already led, was a top story or an update (then only the update
    # rule applies), it is a developing story: an ordinary candidate dated by its
    # newest member in the window.
    new_in_window = {
        e.id: [m for m in members[e.id] if start <= m.item.published_at < end]
        for e in events
        if e.first_seen_at < start
    }
    developing = {
        eid
        for eid, fresh in new_in_window.items()
        if fresh and not (carried.get(eid, set()) & _REPEAT_PLACEMENTS)
    }
    events = [
        e.model_copy(
            update={"event_date": max(m.item.published_at for m in new_in_window[e.id]).date()}
        )
        if e.id in developing
        else e
        for e in events
    ]
    if not events:
        return RankedDay(
            window_start=start,
            window_end=end,
            tier="quiet",
            slots=[],
            status={"reason": "no events in window"},
        )

    ids = [e.id for e in events]
    reference, reference_fallbacks = await trailing_reference(
        repo,
        window_start=start,
        as_of=end,
        exclude_items=[m.item.id for eid in ids for m in members[eid]],
    )
    scored = fuse(
        [
            (
                e,
                compute(
                    e, members[e.id], reference=reference, has_parent=e.parent_event_id is not None
                ),
            )  # fmt: skip
            for e in events
        ]
    )
    by_id = {s.event.id: s for s in scored}

    repeats = {eid for eid, places in carried.items() if places & _REPEAT_PLACEMENTS}
    funnel = {s.event.id for s in scored if _is_paper(s.event, members[s.event.id])}
    news = [
        s
        for s in scored
        if s.event.id not in repeats
        and (s.event.id not in funnel or s.signals.breadth >= tuning.PAPER_AS_NEWS_BREADTH)
    ]
    papers = [s for s in scored if s.event.id in funnel and s.event.id not in repeats]
    stale = {
        s.event.id
        for s in news
        if s.event.id not in developing and _is_stale(s.event, members[s.event.id], start)
    }
    contenders = [s for s in news if s.event.id not in stale]

    cards = {
        s.event.id: card(s, members[s.event.id], developing=len(new_in_window.get(s.event.id, [])))
        if s.event.id in developing
        else card(s, members[s.event.id])
        for s in scored
    }
    interests = interests or load_interests()
    vectors = await embed_interests(interests, llm=llm)
    mean = await _corpus_mean(repo, start, events)
    degraded: list[str] = []

    # Lead and top stories: editorial order, never muted or personalised.
    quiet_votes = 0
    order_ids = [s.event.id for s in contenders]
    forced = {
        s.event.id: independent_sources(members[s.event.id])
        for s in contenders
        if _forced(s.event, members[s.event.id])
    }
    offered = offer(contenders, forced)
    forced_added = len(offered) - min(len(contenders), tuning.RANK_LIST_SIZE)
    if run_model and contenders:
        offered_set = set(offered)
        found, lost = await checklists(
            [s for s in contenders if s.event.id in offered_set], cards, llm=llm
        )
        if lost:
            degraded.append("checklist")
        for eid, checklist in found.items():
            by_id[eid] = by_id[eid].model_copy(update={"checklist": checklist})
        ranked = await rank_list(
            contenders, cards, llm=llm, policy=load_policy(), seed=end.date().isoformat(),
            forced=forced,
        )  # fmt: skip
        if ranked.degraded:
            degraded.append("rank_list")
        quiet_votes = ranked.quiet_votes
        listed = set(ranked.order)
        order_ids = ranked.order + [eid for eid in order_ids if eid not in listed]
    order = [by_id[eid] for eid in order_ids]

    top_event = order[0] if order else None
    history = await memory.daily_lead_strengths(
        repo, since=end.date() - timedelta(days=tuning.TIER_HISTORY_DAYS), before=end.date()
    )
    tier = day_tier(top_event, history=history, quiet_votes=quiet_votes,
                    shuffles=tuning.RANK_SHUFFLES)  # fmt: skip

    placed: list[tuple[str, Placement, str]] = []
    rest = order
    if tier != "quiet" and order:
        placed.append((order[0].event.id, "lead", ""))
        rest = order[1:]
    tops = [s for s in rest if s.strength >= tuning.TOP_MIN_STRENGTH][: tuning.TOP_STORIES]
    placed += [(s.event.id, "top", "") for s in tops]
    taken = {eid for eid, _, _ in placed}

    # Briefs: first the next events in the list ranking's order, then the rest
    # of the news in the reader's order; mutes apply to both.
    query_tokens = [tokens(q) for q in interests.queries]
    mute_counts: Counter[str] = Counter({m: 0 for m in interests.mutes})
    muted: set[str] = set()

    def mute(s: ScoredEvent, text: str, what: str) -> bool:
        if s.event.id in muted:
            return True
        hit = _mute_hit(s.event.title, text, s.event, interests, vectors.mutes, mean)
        if hit is None:
            return False
        muted.add(s.event.id)
        mute_counts[hit] += 1
        logger.info("muted %s %s (%r) by %r", what, s.event.id, s.event.title, hit)
        return True

    def brief_muted(s: ScoredEvent) -> bool:
        text = _primary_text(s.event, members[s.event.id])
        return mute(s, f"{text}\n{cards[s.event.id]}", "brief")

    editorial = [s.event.id for s in order if s.event.id not in taken and not brief_muted(s)][
        : tuning.BRIEF_EDITORIAL
    ]
    placed += [(eid, "brief", "") for eid in editorial]
    taken |= set(editorial)

    brief_pool: list[ScoredEvent] = []
    for s in news:
        if s.event.id in taken or brief_muted(s):
            continue
        text = _primary_text(s.event, members[s.event.id])
        personal = score(s.event, text, query_vectors=vectors.queries,
                         query_tokens=query_tokens, mean=mean)  # fmt: skip
        brief_pool.append(s.model_copy(update={"personal": personal}))
    if run_model and brief_pool:
        brief_ids, rerank_degraded = await rerank(
            brief_pool, cards, llm=llm, interests=interests, mute_vectors=vectors.mutes, mean=mean
        )
        if rerank_degraded:
            degraded.append("personal_rerank")
    else:
        brief_pool.sort(key=lambda s: (-s.personal, -s.fused, s.event.id))
        brief_ids = [s.event.id for s in brief_pool]
    placed += [(eid, "brief", "") for eid in brief_ids[: tuning.BRIEFS - len(editorial)]]

    # Papers: muted by title keyword or meaning, then the funnel.
    paper_pool: list[ScoredEvent] = []
    for s in papers:
        if not mute(s, "", "paper"):
            paper_pool.append(s)
    abstracts = {}
    for s in paper_pool:
        m = _primary(s.event, members[s.event.id])
        abstracts[s.event.id] = (m.item.full_text or m.item.raw_text) if m is not None else ""
    papers_result = (
        await select_papers(
            paper_pool,
            abstracts,
            llm=llm,
            interests=interests,
            query_vectors=vectors.queries,
            mute_vectors=vectors.mutes,
            mean=mean,
            attention={},
            code={s.event.id for s in paper_pool if has_code(members[s.event.id])},
            run_model=run_model,
        )
        if paper_pool
        else PaperResult()
    )
    if papers_result.degraded:
        degraded.append("papers")
    placed += [(p.event_id, "paper", p.reason) for p in papers_result.picks]
    taken = {eid for eid, _, _ in placed}

    # Pulse: the most discussed events not otherwise placed or muted. A
    # discussion fetched after the cutoff gives way to the as-of comment metric.
    counts = await discussion_counts(
        repo, [m.item.id for eid in ids for m in members[eid]], as_of=end
    )
    talk = {
        eid: sum(counts.get(m.item.id, _comments(m.item.metrics)) for m in members[eid])
        for eid in ids
    }
    pulse = sorted(
        (s for s in scored if s.event.id not in taken and s.event.id not in repeats
         and s.event.id not in muted and talk[s.event.id] > 0),
        key=lambda s: (-talk[s.event.id], -s.fused, s.event.id),
    )[: tuning.PULSE_COUNT]  # fmt: skip
    placed += [(s.event.id, "pulse", "") for s in pulse]

    # Updates: carried leads and top stories with a new primary item.
    placed += [
        (s.event.id, "update", "")
        for s in scored
        if s.event.id in repeats and _new_primary(members[s.event.id], start, end)
    ]

    _check_slots(placed)
    slots = [
        Slot(event_id=eid, placement=placement, rank=rank, note=note)
        for rank, (eid, placement, note) in enumerate(placed, start=1)
    ]
    sources = {m.item.source for eid in ids for m in members[eid]}
    status = {
        "events_considered": len(events),
        "sources_contributing": len(sources),
        "sources_failed": await _failed_sources(repo, start, end),
        "degraded": list(degraded),
        "stale_dropped": len(stale),
        "mutes": dict(mute_counts),
        "papers_trend": papers_result.trend,
        "papers_degraded": papers_result.degraded,
        "forced_candidates": forced_added,
        "developing": len(developing),
        "lead_strength": top_event.strength if top_event is not None else 0.0,
        "metrics_asof_fallback": member_fallbacks + reference_fallbacks,
        "slot_scores": {
            eid: {"strength": round(by_id[eid].strength, 4), "fused": round(by_id[eid].fused, 4)}
            for eid in dict.fromkeys(eid for eid, _, _ in placed)
        },
    }
    return RankedDay(
        window_start=start,
        window_end=end,
        tier=tier,
        slots=slots,
        papers_trend_ids=[p.event_id for p in papers_result.picks],
        degraded=degraded,
        status=status,
    )


async def rank_and_save(
    repo: Repo,
    *,
    llm: LLMClient,
    issue_id: str,
    window_end: datetime,
    run_model: bool = True,
    memory_written_only: bool = True,
    window_start_floor: datetime | None = None,
) -> RankedDay:
    """Rank the window since the last daily cutoff and store it as ``issue_id``.

    ``window_start_floor`` keeps the window from starting earlier than that moment, whatever
    the issue memory says (an issue from another pipeline may have covered the time before).

    The window starts at ``window_start_for(window_end)``. A day ranked with the
    model records its lead's strength and tier for later tiers; a day ranked
    without it records nothing there, so fast runs never shift live tiers.
    """
    start = await window_start_for(repo, window_end, floor=window_start_floor)
    day = await rank_window(
        repo,
        llm=llm,
        window_start=start,
        window_end=window_end,
        run_model=run_model,
        memory_written_only=memory_written_only,
    )
    await memory.save_ranked_day(repo, issue_id, "daily", day)
    if run_model and "lead_strength" in day.status:
        await memory.record_lead_strength(
            repo, window_end.date(), float(day.status["lead_strength"]), day.tier
        )
    return day


async def window_start_for(
    repo: Repo, window_end: datetime, *, floor: datetime | None = None
) -> datetime:
    """The latest earlier daily issue's end, or ``DEFAULT_WINDOW_HOURS`` before ``window_end``.

    Never earlier than ``floor`` when one is given.
    """
    start = await memory.last_cutoff(repo, "daily", before=window_end)
    start = start or window_end - timedelta(hours=tuning.DEFAULT_WINDOW_HOURS)
    return max(start, floor) if floor is not None else start


__all__ = ["aliases", "rank_and_save", "rank_window", "trailing_reference", "window_start_for"]

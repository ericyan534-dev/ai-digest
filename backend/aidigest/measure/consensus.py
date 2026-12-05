"""Consensus events: what several reference curators covered around one news date.

A window for news date D groups the unassigned reference events of issues dated
D and D+1 together with the consensus events already stored for D-1 and D
(anchors), in one ``reference_group`` call. Each group becomes a consensus event
or joins its anchor; a lead nobody else covered is stored on its own so every
day's lead can be scored.
"""

from __future__ import annotations

import logging
from datetime import UTC, date, timedelta

from aidigest.db.repo import Repo
from aidigest.llm.base import LLMClient
from aidigest.measure import store
from aidigest.measure.models import ConsensusEvent
from aidigest.measure.prompts import REFERENCE_GROUP, load_prompt
from aidigest.measure.replies import ReplyError, json_list_field
from aidigest.measure.store import SourcedEvent

log = logging.getLogger(__name__)

# The API rejects response schemas with string length limits, nested array
# limits or numeric minimum/maximum ("too many states for serving"), so this
# schema has none; indices are range-checked after parsing.
GROUP_SCHEMA = {
    "type": "object",
    "properties": {
        "groups": {"type": "array", "items": {"type": "array", "items": {"type": "integer"}}}
    },
    "required": ["groups"],
}


class GroupingError(RuntimeError):
    """The model's grouping reply could not be parsed."""


def _issue_date(m: SourcedEvent) -> date:
    return m.published_at.astimezone(UTC).date()


def _reading_order(m: SourcedEvent) -> tuple[object, ...]:
    return (m.published_at, m.event.issue_id, m.event.position)


def parse_groups(text: str, n_lines: int) -> list[list[int]]:
    """Groups of two or more distinct line indices from a ``reference_group`` reply.

    Out-of-range or non-integer indices are ignored, as is a line already placed
    in an earlier group. Raises ``GroupingError`` on a reply that is not
    ``{"groups": [[...], ...]}``.
    """
    try:
        raw = json_list_field(text, "groups")
    except ReplyError as exc:
        raise GroupingError(str(exc)) from exc
    used: set[int] = set()
    groups: list[list[int]] = []
    for entry in raw:
        if not isinstance(entry, list):
            raise GroupingError(f"group is not a list: {entry!r}")
        group: list[int] = []
        for i in entry:
            if isinstance(i, int) and not isinstance(i, bool) and 0 <= i < n_lines:
                if i not in used:
                    used.add(i)
                    group.append(i)
        if len(group) >= 2:
            groups.append(group)
        else:
            used.difference_update(group)
    return groups


def _aggregate(
    members: list[SourcedEvent], *, base: ConsensusEvent | None
) -> ConsensusEvent:
    """The consensus event that ``members`` form (keeping ``base``'s id and embedding)."""
    ordered = sorted(members, key=_reading_order)
    curators = sorted({m.curator for m in ordered})
    what = ordered[0].event.what
    keep_embedding = base is not None and base.what == what
    return ConsensusEvent(
        id=base.id if base else None,
        news_date=min(_issue_date(m) for m in ordered),
        what=what,
        curators=curators,
        n_curators=len(curators),
        lead_votes=len({m.curator for m in ordered if m.event.is_lead}),
        is_consensus_lead=base.is_consensus_lead if base else False,
        first_reference_at=min(m.published_at for m in ordered),
        member_ids=[m.event.id for m in ordered if m.event.id is not None],
        embedding=base.embedding if base is not None and keep_embedding else None,
    )


def _lines(anchors: list[ConsensusEvent], new: list[SourcedEvent]) -> str:
    out = [
        f"[{i}] ({'+'.join(a.curators)}, {a.news_date.isoformat()}) {a.what}"
        for i, a in enumerate(anchors)
    ]
    out += [
        f"[{len(anchors) + j}] ({m.curator}, {_issue_date(m).isoformat()}) {m.event.what}"
        for j, m in enumerate(new)
    ]
    return "\n".join(out)


async def build_window(repo: Repo, *, news_date: date, llm: LLMClient) -> list[ConsensusEvent]:
    """Group the window's events and store the result.

    Returns the consensus events created or changed by this window. Raises
    ``GroupingError`` (with nothing stored) when the model's reply is unusable.
    """
    nxt = news_date + timedelta(days=1)
    new = await store.unassigned_sourced_events(repo, since=news_date, until=nxt)
    anchors = await store.list_consensus(
        repo, since=news_date - timedelta(days=1), until=news_date
    )
    groups: list[list[int]] = []
    if new and len(anchors) + len(new) >= 2:
        prompt = load_prompt(REFERENCE_GROUP).format(lines=_lines(anchors, new))
        result = await llm.generate_detailed(
            prompt, stage="reference_group", json_schema=GROUP_SCHEMA
        )
        groups = parse_groups(result.text, len(anchors) + len(new))

    # (consensus event to store, ids of reference events it newly gains)
    planned: list[tuple[ConsensusEvent, list[int]]] = []
    grouped: set[int] = set()
    for group in groups:
        grouped.update(group)
        group_anchors = [anchors[i] for i in group if i < len(anchors)]
        additions = [new[i - len(anchors)] for i in group if i >= len(anchors)]
        if not additions:
            continue
        base = group_anchors[0] if group_anchors else None
        if len(group_anchors) > 1:
            # Anchors are never merged; the new members join the first one.
            log.info(
                "window %s: group spans anchors %s; adding to the first",
                news_date, [a.id for a in group_anchors],
            )
        existing = await store.sourced_events(repo, base.member_ids) if base else []
        planned.append(
            (
                _aggregate(existing + additions, base=base),
                [m.event.id for m in additions if m.event.id is not None],
            )
        )
    for j, m in enumerate(new):
        if len(anchors) + j not in grouped and m.event.is_lead and m.event.id is not None:
            planned.append((_aggregate([m], base=None), [m.event.id]))

    to_embed = [i for i, (ev, _) in enumerate(planned) if ev.embedding is None]
    if to_embed:
        vectors = await llm.embed(
            [planned[i][0].what for i in to_embed], task_type="SEMANTIC_SIMILARITY"
        )
        for i, vec in zip(to_embed, vectors, strict=True):
            ev, ids = planned[i]
            planned[i] = (ev.model_copy(update={"embedding": vec}), ids)

    # Leads are recomputed for every saved event's date (in save_window) and for
    # the date an anchor had before this window, in case it moved.
    old_dates = {a.id: a.news_date for a in anchors}
    previous = {old_dates[ev.id] for ev, _ in planned if ev.id in old_dates}
    saved_ids = await store.save_window(
        repo, news_date=news_date, planned=planned, lead_dates=previous
    )

    if not saved_ids:
        return []
    dates = previous | {ev.news_date for ev, _ in planned}
    stored = await store.list_consensus(repo, since=min(dates), until=max(dates))
    return [e for e in stored if e.id in set(saved_ids)]


async def build_range(repo: Repo, *, since: date, until: date, llm: LLMClient) -> int:
    """Build, in date order, every window from ``since`` to ``until`` not built before.

    Windows must be built in order: window D's anchors are the events of D-1 and
    D, so building D+1 before D would consume D+1's events that belong with D's.
    The run therefore stops at the first window whose grouping reply is unusable;
    that window stays unbuilt and the next run resumes from it. Returns the number
    of windows built.
    """
    done = await store.built_windows(repo, since=since, until=until)
    built = 0
    d = since
    while d <= until:
        if d not in done:
            try:
                await build_window(repo, news_date=d, llm=llm)
            except GroupingError as exc:
                log.error(
                    "consensus window %s failed, stopping; windows from %s on are not "
                    "built and the next run resumes there: %s",
                    d, d, exc,
                )
                return built
            built += 1
        d += timedelta(days=1)
    return built

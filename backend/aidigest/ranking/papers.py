"""The papers funnel: from the day's papers to five to eight picks with a reason each.

Papers are cut to the most relevant by personal score, ranked by reciprocal
rank fusion of relevance, attention, breadth and linked code, and the top of
that rank is read once by the model, which picks papers, gives a reason for
each and writes a short trend paragraph. An unusable reply keeps the top of
the fused rank with no reasons and marks the result degraded.
"""

from __future__ import annotations

import logging
from collections import Counter
from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any

from aidigest.events.text import tokens
from aidigest.llm.base import LLMClient
from aidigest.ranking import tuning
from aidigest.ranking.models import ScoredEvent
from aidigest.ranking.personal import Interests, is_muted, score
from aidigest.ranking.prompts import PAPER_READ, load_prompt
from aidigest.ranking.replies import (
    generate_reply,
    json_object,
    neutralise_tag,
    one_line,
    reply_number,
)
from aidigest.ranking.signals import Member

logger = logging.getLogger("aidigest.ranking.papers")

STAGE = "paper_read"

_PROFILE_MARKER = "{{reader_profile}}"
_CODE_KEY_PREFIXES = ("gh:", "link:gh:")

# No length, count or numeric bounds: the API rejects schemas that carry them.
_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "picks": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"n": {"type": "integer"}, "reason": {"type": "string"}},
                "required": ["n", "reason"],
            },
        },
        "trend": {"type": "string"},
        "trend_papers": {"type": "array", "items": {"type": "integer"}},
    },
    "required": ["picks", "trend", "trend_papers"],
}


class PaperReadError(RuntimeError):
    """A paper-read reply could not be used."""


@dataclass(frozen=True)
class PaperPick:
    event_id: str
    reason: str


@dataclass(frozen=True)
class PaperResult:
    picks: list[PaperPick] = field(default_factory=list)
    trend: str = ""
    trend_ids: list[str] = field(default_factory=list)
    degraded: bool = False


def has_code(members: list[Member]) -> bool:
    """Whether any member links to a code repository."""
    return any(key.startswith(_CODE_KEY_PREFIXES) for m in members for key in m.item.identity_keys)


def _ranks(values: list[float]) -> list[int]:
    """1-based competition ranks, highest first; equal values share a rank."""
    counts = Counter(values)
    rank_of: dict[float, int] = {}
    position = 1
    for value in sorted(counts, reverse=True):
        rank_of[value] = position
        position += counts[value]
    return [rank_of[v] for v in values]


def _paper_rank(
    papers: list[ScoredEvent],
    personal: dict[str, float],
    attention: dict[str, float],
    code: Collection[str],
) -> list[ScoredEvent]:
    """Papers by reciprocal rank fusion of relevance, attention, breadth and linked code."""
    columns: list[Callable[[ScoredEvent], float]] = [
        lambda s: personal[s.event.id],
        lambda s: attention.get(s.event.id, s.signals.attention),
        lambda s: s.signals.breadth,
        lambda s: 1.0 if s.event.id in code else 0.0,
    ]
    fused = [Fraction(0)] * len(papers)
    for get in columns:
        for i, rank in enumerate(_ranks([get(s) for s in papers])):
            fused[i] += Fraction(1, tuning.PAPERS_RRF_K + rank)
    order = sorted(
        range(len(papers)),
        key=lambda i: (-fused[i], -personal[papers[i].event.id], papers[i].event.id),
    )
    return [papers[i] for i in order]


def _prompt(read: list[ScoredEvent], abstracts: dict[str, str], profile_text: str) -> str:
    blocks = []
    for n, s in enumerate(read, start=1):
        abstract = one_line(abstracts.get(s.event.id, ""))[: tuning.PAPER_ABSTRACT_MAX_CHARS]
        abstract = neutralise_tag(abstract, "paper")
        title = one_line(s.event.title)[: tuning.PAPER_ABSTRACT_MAX_CHARS]
        title = neutralise_tag(title, "paper")
        blocks.append(f'<paper n="{n}">\ntitle: {title}\nabstract: {abstract}\n</paper>')
    template = load_prompt(PAPER_READ).replace(_PROFILE_MARKER, profile_text.strip())
    return template + "\n\n" + "\n".join(blocks)


async def _ask(
    read: list[ScoredEvent], abstracts: dict[str, str], *, llm: LLMClient, profile_text: str
) -> PaperResult:
    text = await generate_reply(
        llm,
        _prompt(read, abstracts, profile_text),
        stage=STAGE,
        schema=_SCHEMA,
        error=PaperReadError,
    )
    payload = json_object(text, PaperReadError)
    entries = payload.get("picks")
    if not isinstance(entries, list):
        raise PaperReadError("reply has no 'picks' list")
    picks: dict[str, PaperPick] = {}
    for entry in entries:
        if len(picks) >= tuning.PAPERS_MAX_PICKS:
            break
        if not isinstance(entry, dict):
            continue
        n = reply_number(entry.get("n"), len(read))
        reason = entry.get("reason")
        if n is None or not isinstance(reason, str):
            continue
        eid = read[n - 1].event.id
        if eid not in picks:
            picks[eid] = PaperPick(eid, one_line(reason)[: tuning.PAPER_REASON_MAX_CHARS])
    if not picks:
        raise PaperReadError("reply picks no shown paper")
    trend = payload.get("trend")
    raw_ids = payload.get("trend_papers")
    numbers = [
        n for raw in (raw_ids if isinstance(raw_ids, list) else [])
        if (n := reply_number(raw, len(read))) is not None
    ]  # fmt: skip
    return PaperResult(
        picks=list(picks.values()),
        trend=one_line(trend)[: tuning.PAPERS_TREND_MAX_CHARS] if isinstance(trend, str) else "",
        trend_ids=list(dict.fromkeys(read[n - 1].event.id for n in numbers)),
        degraded=False,
    )


async def select_papers(
    candidates: list[ScoredEvent],
    abstracts: dict[str, str],
    *,
    llm: LLMClient,
    interests: Interests,
    query_vectors: list[list[float]],
    mute_vectors: Sequence[list[float]],
    mean: list[float] | None,
    attention: dict[str, float],
    code: Collection[str],
    run_model: bool = True,
) -> PaperResult:
    """Pick the day's papers for the reader.

    ``candidates`` may hold any events; only papers that are not muted count.
    A paper is muted by a keyword in its title (not its abstract) or by meaning.
    ``attention`` maps an event id to its upvote percentile on paper sites
    (the event's own attention signal is used when absent); ``code`` holds the
    ids of papers with a linked repository (see ``has_code``).

    Without ``run_model`` the top ``PAPERS_FALLBACK_PICKS`` of the fused paper
    rank are returned with empty reasons and no model call.

    Fewer than ``PAPERS_MIN_PICKS`` usable picks are topped up from the fused
    paper rank, with empty reasons, to ``PAPERS_FALLBACK_PICKS``, and the result
    is marked degraded.
    """
    papers = [
        s
        for s in candidates
        if s.event.event_type == "paper"
        and not is_muted(
            s.event.title,
            "",
            interests.mutes,
            embedding=s.event.embedding,
            mute_vectors=mute_vectors,
            mean=mean,
        )
    ]
    if not papers:
        return PaperResult()
    query_tokens = [tokens(q) for q in interests.queries]
    personal = {
        s.event.id: score(
            s.event,
            abstracts.get(s.event.id, ""),
            query_vectors=query_vectors,
            query_tokens=query_tokens,
            mean=mean,
        )
        for s in papers
    }
    relevant = sorted(papers, key=lambda s: (-personal[s.event.id], s.event.id))
    ranked = _paper_rank(relevant[: tuning.PAPERS_RELEVANT], personal, attention, code)
    if not run_model:
        return PaperResult(
            picks=[PaperPick(s.event.id, "") for s in ranked[: tuning.PAPERS_FALLBACK_PICKS]]
        )
    read = ranked[: tuning.PAPERS_READ]
    try:
        result = await _ask(read, abstracts, llm=llm, profile_text=interests.profile_text)
    except PaperReadError as exc:
        logger.warning("paper_read reply unusable, keeping the fused paper rank: %s", exc)
        return PaperResult(
            picks=[PaperPick(s.event.id, "") for s in ranked[: tuning.PAPERS_FALLBACK_PICKS]],
            degraded=True,
        )
    if len(result.picks) >= min(tuning.PAPERS_MIN_PICKS, len(ranked)):
        return result
    logger.warning("paper_read gave %d usable pick(s); topping up", len(result.picks))
    picked = {p.event_id for p in result.picks}
    extra = [PaperPick(s.event.id, "") for s in ranked if s.event.id not in picked]
    room = max(tuning.PAPERS_FALLBACK_PICKS - len(result.picks), 0)
    return PaperResult(
        picks=result.picks + extra[:room],
        trend=result.trend,
        trend_ids=result.trend_ids,
        degraded=True,
    )


__all__ = ["PaperPick", "PaperReadError", "PaperResult", "STAGE", "has_code", "select_papers"]

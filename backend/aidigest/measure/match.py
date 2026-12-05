"""Decide which pipeline candidates report a consensus event (stage ``match_confirm``).

Each event gets a shortlist: the ``top_k`` candidates closest by embedding cosine
plus up to four more by word overlap with the title, so a candidate with a poor
embedding but the right names is still considered. Shortlisted pairs are answered
from ``match_cache`` when decided before; the rest go to the model, ten events per
call, and every decision is cached.
"""

from __future__ import annotations

import asyncio
import logging
import re
from typing import Any

import numpy as np

from aidigest.db.repo import Repo
from aidigest.llm.base import LLMClient
from aidigest.measure import store
from aidigest.measure.models import ConsensusEvent
from aidigest.measure.prompts import MATCH_CONFIRM, load_prompt
from aidigest.measure.replies import ReplyError, json_list_field
from aidigest.measure.views import Candidate

log = logging.getLogger(__name__)

LEXICAL_EXTRA = 4
EMBED_BATCH = 100
EVENTS_PER_CALL = 10
PROMPT_TEXT_CHARS = 300
_TOKEN = re.compile(r"[a-z0-9]+")

# The API rejects response schemas with string length limits, nested array
# limits or numeric minimum/maximum ("too many states for serving"), so this
# schema has none; indices are range-checked after parsing.
MATCH_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "matches": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "event": {"type": "integer"},
                    "candidates": {"type": "array", "items": {"type": "integer"}},
                },
                "required": ["event", "candidates"],
            },
        }
    },
    "required": ["matches"],
}


class MatchError(RuntimeError):
    """The model's match reply could not be parsed."""


def tokens(text: str) -> set[str]:
    """Lowercased alphanumeric tokens of three or more characters."""
    return {t for t in _TOKEN.findall(text.lower()) if len(t) >= 3}


def _jaccard(a: set[str], b: set[str]) -> float:
    union = a | b
    return len(a & b) / len(union) if union else 0.0


def _unit_rows(vectors: list[list[float] | None], dim: int) -> np.ndarray:
    """Rows normalised to unit length; missing, empty or non-finite rows become zero."""
    raw = np.zeros((len(vectors), dim), dtype=np.float64)
    for i, vec in enumerate(vectors):
        if vec is not None and len(vec) == dim:
            raw[i] = vec
    mat = np.nan_to_num(raw, nan=0.0, posinf=0.0, neginf=0.0)
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms[norms == 0.0] = 1.0
    return mat / norms


def _cosines(rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
    """Cosine of every unit row of ``rows`` with every unit row of ``cols``.

    NumPy's SIMD matmul can raise spurious floating-point warnings on exact
    inputs (see ``aidigest.process._vec.cosine_matrix``), so they are silenced and
    the result is forced finite and into [-1, 1].
    """
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        sims = rows @ cols.T
    return np.clip(np.nan_to_num(sims, nan=0.0, posinf=0.0, neginf=0.0), -1.0, 1.0)


def _pick(sims: np.ndarray, what_tokens: set[str], titles: list[set[str]], top_k: int) -> list[int]:
    by_cosine = [int(i) for i in np.argsort(-sims, kind="stable")[:top_k]]
    chosen = set(by_cosine)
    lexical = sorted(
        (
            (-score, i)
            for i, title in enumerate(titles)
            if i not in chosen and (score := _jaccard(what_tokens, title)) > 0
        )
    )[:LEXICAL_EXTRA]
    return by_cosine + [i for _, i in lexical]


def shortlist(
    event_vec: list[float], what: str, candidates: list[Candidate], *, top_k: int
) -> list[int]:
    """Indices of ``candidates`` to ask about: top ``top_k`` by cosine to
    ``event_vec``, then up to four more by token Jaccard between ``what`` and title."""
    dim = len(event_vec)
    mat = _unit_rows([c.embedding for c in candidates], dim)
    sims = _cosines(_unit_rows([event_vec], dim), mat)[0]
    return _pick(sims, tokens(what), [tokens(c.title) for c in candidates], top_k)


async def _embed_missing(
    texts: list[str],
    vectors: list[list[float] | None],
    llm: LLMClient,
    limit: asyncio.Semaphore,
) -> list[list[float] | None]:
    """Embed the matching ``texts`` for every entry of ``vectors`` that is missing or
    does not have the client's dimension."""
    missing = [i for i, v in enumerate(vectors) if v is None or len(v) != llm.embed_dim]
    out = list(vectors)
    for start in range(0, len(missing), EMBED_BATCH):
        batch = missing[start : start + EMBED_BATCH]
        async with limit:
            embedded = await llm.embed(
                [texts[i] for i in batch], task_type="SEMANTIC_SIMILARITY"
            )
        for i, vec in zip(batch, embedded, strict=True):
            out[i] = vec
    return out


def _candidate_text(c: Candidate) -> str:
    return f"{c.title}\n{c.text}"


async def embed_candidates(
    candidates: list[Candidate],
    *,
    llm: LLMClient,
    memo: dict[str, list[float]],
    semaphore: asyncio.Semaphore,
) -> int:
    """Embed, once each, the distinct candidates that have no usable embedding and
    are not in ``memo``; store the vectors in ``memo``. Batches of 100 run
    concurrently under ``semaphore``. Returns the number of texts embedded.

    Calling this before several concurrent ``match_events`` calls that share
    ``memo`` keeps them from embedding the same candidate again each.
    """
    todo: dict[str, Candidate] = {}
    for c in candidates:
        usable = c.embedding is not None and len(c.embedding) == llm.embed_dim
        if not usable and c.key not in memo:
            todo.setdefault(c.key, c)
    pending = list(todo.values())

    async def one(batch: list[Candidate]) -> None:
        async with semaphore:
            vectors = await llm.embed(
                [_candidate_text(c) for c in batch], task_type="SEMANTIC_SIMILARITY"
            )
        for c, vec in zip(batch, vectors, strict=True):
            memo[c.key] = vec

    outcomes = await asyncio.gather(
        *(one(pending[i : i + EMBED_BATCH]) for i in range(0, len(pending), EMBED_BATCH)),
        return_exceptions=True,
    )
    # let every batch finish, then raise the first failure
    for outcome in outcomes:
        if isinstance(outcome, BaseException):
            raise outcome
    return len(pending)


def _one_line(text: str) -> str:
    return " ".join(text.split())


def _candidate_line(j: int, c: Candidate) -> str:
    text = _one_line(c.text)[:PROMPT_TEXT_CHARS]
    return f"[{j}] {_one_line(c.title)}" + (f" | {text}" if text else "")


def _render(batch: list[tuple[ConsensusEvent, list[Candidate]]]) -> str:
    blocks = []
    for i, (event, cands) in enumerate(batch):
        lines = [f"## Event {i}", _one_line(event.what), *(_candidate_line(j, c) for j, c in enumerate(cands))]
        blocks.append("\n".join(lines))
    return load_prompt(MATCH_CONFIRM).format(events="\n\n".join(blocks))


def _parse(text: str, batch: list[tuple[ConsensusEvent, list[Candidate]]]) -> set[tuple[int, int]]:
    """(event index, candidate index) pairs the reply confirms; bad indices dropped."""
    try:
        entries = json_list_field(text, "matches")
    except ReplyError as exc:
        raise MatchError(str(exc)) from exc
    pairs: set[tuple[int, int]] = set()
    for entry in entries:
        if not isinstance(entry, dict) or not isinstance(entry.get("candidates"), list):
            raise MatchError(f"match entry has the wrong shape: {entry!r}")
        i = entry.get("event")
        if not isinstance(i, int) or isinstance(i, bool) or not 0 <= i < len(batch):
            continue
        for j in entry["candidates"]:
            if isinstance(j, int) and not isinstance(j, bool) and 0 <= j < len(batch[i][1]):
                pairs.add((i, j))
    return pairs


async def match_events(
    events: list[ConsensusEvent],
    candidates: list[Candidate],
    *,
    llm: LLMClient,
    repo: Repo,
    top_k: int = 8,
    errors: list[str] | None = None,
    embeddings: dict[str, list[float]] | None = None,
    concurrency: int = 6,
    semaphore: asyncio.Semaphore | None = None,
) -> dict[int, set[str]]:
    """Consensus id to the keys of the candidates that report that event.

    A model reply that cannot be parsed raises ``MatchError`` when ``errors`` is
    None. When ``errors`` is given the failure is logged and appended to it
    instead, and its pairs count as unmatched. Either way they are not cached, so
    a later run asks again.

    Up to ``concurrency`` model calls (``match_confirm`` and embedding) run at
    once; pass ``semaphore``
    instead to share one bound across several concurrent ``match_events`` calls.
    A failure of one call does not stop the others.

    ``embeddings``, when given, is a cache by candidate key: candidates without
    a usable embedding are looked up there first, and new embeddings are added.
    """
    result: dict[int, set[str]] = {}
    for e in events:
        if e.id is None:
            raise ValueError("match_events needs stored consensus events (with ids)")
        result[e.id] = set()
    unique: dict[str, Candidate] = {}
    for c in candidates:
        unique.setdefault(c.key, c)
    cands = list(unique.values())
    if not events or not cands:
        return result

    memo = embeddings if embeddings is not None else {}
    known_vecs: list[list[float] | None] = [
        c.embedding if c.embedding is not None and len(c.embedding) == llm.embed_dim
        else memo.get(c.key)
        for c in cands
    ]
    limit = semaphore if semaphore is not None else asyncio.Semaphore(concurrency)
    cand_vecs = await _embed_missing(
        [_candidate_text(c) for c in cands], known_vecs, llm, limit
    )
    for c, vec in zip(cands, cand_vecs, strict=True):
        if vec is not None and vec is not c.embedding:  # newly embedded or from the memo
            memo[c.key] = vec
    event_vecs = await _embed_missing(
        [e.what for e in events], [e.embedding for e in events], llm, limit
    )
    dim = llm.embed_dim
    sims = _cosines(_unit_rows(event_vecs, dim), _unit_rows(cand_vecs, dim))
    titles = [tokens(c.title) for c in cands]

    async with limit:  # bounds database work as well as model calls
        cache = await store.cached_matches(
            repo, [e.id for e in events if e.id is not None], [c.key for c in cands]
        )
    to_ask: list[tuple[ConsensusEvent, list[Candidate]]] = []
    for n, event in enumerate(events):
        assert event.id is not None
        undecided: list[Candidate] = []
        for j in _pick(sims[n], tokens(event.what), titles, top_k):
            known = cache.get((event.id, cands[j].key))
            if known is None:
                undecided.append(cands[j])
            elif known:
                result[event.id].add(cands[j].key)
        if undecided:
            to_ask.append((event, undecided))

    batches = [
        to_ask[start : start + EVENTS_PER_CALL]
        for start in range(0, len(to_ask), EVENTS_PER_CALL)
    ]

    async def ask(batch: list[tuple[ConsensusEvent, list[Candidate]]]) -> set[tuple[int, int]]:
        async with limit:
            reply = await llm.generate_detailed(
                _render(batch), stage="match_confirm", json_schema=MATCH_SCHEMA
            )
        return _parse(reply.text, batch)

    # Calls run concurrently; results are applied in batch order, so the outcome
    # does not depend on which call finished first. Each event is in one batch,
    # so the cached pairs of different batches never overlap.
    outcomes = await asyncio.gather(*(ask(b) for b in batches), return_exceptions=True)
    decisions: dict[tuple[int, str], bool] = {}
    first_error: BaseException | None = None
    for batch, outcome in zip(batches, outcomes, strict=True):
        if isinstance(outcome, BaseException):
            if isinstance(outcome, MatchError) and errors is not None:
                message = (
                    f"match_confirm failed for consensus {[e.id for e, _ in batch]}: {outcome}"
                )
                log.warning(message)
                errors.append(message)
            elif first_error is None:
                first_error = outcome
            continue
        for i, (event, shown) in enumerate(batch):
            assert event.id is not None
            for j, cand in enumerate(shown):
                is_match = (i, j) in outcome
                decisions[(event.id, cand.key)] = is_match
                if is_match:
                    result[event.id].add(cand.key)
    # Batches that succeeded are cached even when another one failed.
    async with limit:
        await store.save_matches(repo, decisions)
    if first_error is not None:
        raise first_error
    return result

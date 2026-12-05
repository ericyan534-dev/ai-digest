"""Matching consensus events to pipeline candidates (scripted LLM, synthetic data)."""

from __future__ import annotations

import asyncio
import math
from datetime import UTC, date, datetime

import pytest

from aidigest.measure.match import (
    MATCH_SCHEMA,
    MatchError,
    embed_candidates,
    match_events,
    shortlist,
    tokens,
)
from aidigest.measure.models import ConsensusEvent
from aidigest.measure.store import cached_matches, save_consensus, save_matches
from aidigest.measure.views import Candidate
from tests.conftest import unit_basis_vector
from tests.measure_fakes import FakeLLM, match_by_marker, replies, schema_limits

pytestmark = pytest.mark.db

AT = datetime(2026, 12, 4, 12, tzinfo=UTC)


def _angle(degrees: float, dim: int = 1536) -> list[float]:
    """A unit vector at ``degrees`` from the first axis, in the first two axes."""
    vec = [0.0] * dim
    vec[0] = math.cos(math.radians(degrees))
    vec[1] = math.sin(math.radians(degrees))
    return vec


async def _event(repo, what: str, **extra) -> ConsensusEvent:
    return await save_consensus(
        repo,
        ConsensusEvent(
            id=None, news_date=date(2026, 12, 4), what=what, curators=["ainews", "tldr_ai"],
            n_curators=2, lead_votes=0, is_consensus_lead=False, first_reference_at=AT,
            member_ids=[], embedding=extra.get("embedding", _angle(0)),
        ),
    )


def _cand(key: str, title: str, degrees: float | None, text: str = "") -> Candidate:
    return Candidate(
        key=key, title=title, text=text, at=AT,
        embedding=_angle(degrees) if degrees is not None else None,
    )


CANDIDATES = [
    _cand("a", "Qwen 4 benchmarks discussed", 5),
    _cand("b", "Alibaba ships #qwen4 open weights", 10),
    _cand("c", "Unrelated robotics paper", 80),
]


async def test_confirmed_pairs_are_cached_and_not_asked_twice(repo):
    event = await _event(repo, "Alibaba released #qwen4 under Apache-2.0")
    llm = FakeLLM({"match_confirm": match_by_marker})
    first = await match_events([event], CANDIDATES, llm=llm, repo=repo)
    again = await match_events([event], CANDIDATES, llm=llm, repo=repo)
    assert first == again == {event.id: {"b"}} and llm.calls["match_confirm"] == 1
    # a new candidate is the only thing asked about on the next call
    more = [*CANDIDATES, _cand("d", "Another take on #qwen4", 12)]
    assert await match_events([event], more, llm=llm, repo=repo) == {event.id: {"b", "d"}}
    assert llm.calls["match_confirm"] == 2
    prompt = llm.prompts["match_confirm"][1]
    assert "Another take" in prompt and "Unrelated robotics" not in prompt


async def test_lexical_shortlist_rescues_a_candidate_with_a_distant_embedding(repo):
    event = await _event(repo, "Moonshot released Kimi-K3 #kimi with agentic tools")
    near = [_cand(f"n{i}", f"Near story {i}", i) for i in range(10)]
    far = _cand("far", "Kimi-K3 from Moonshot #kimi is out", 89)
    llm = FakeLLM({"match_confirm": match_by_marker})
    got = await match_events([event], [*near, far], llm=llm, repo=repo)
    assert got == {event.id: {"far"}}
    # without the lexical rescue the far candidate would never be shown
    shown = llm.prompts["match_confirm"][0]
    assert "Kimi-K3 from Moonshot" in shown
    assert sum(f"Near story {i}" in shown for i in range(10)) == 8


def test_shortlist_cosine_top_k_plus_four_lexical():
    what = "Lab ships Falcon model weights"
    cands = [_cand(f"c{i}", f"Story {i}", i) for i in range(20)]
    cands += [_cand(f"x{i}", f"Falcon model weights {i}", 89) for i in range(6)]
    picked = shortlist(_angle(0), what, cands, top_k=3)
    keys = [cands[i].key for i in picked]
    assert keys[:3] == ["c0", "c1", "c2"]
    assert len(keys) == 7 and all(k.startswith("x") for k in keys[3:])


def test_match_schema_has_no_limits_the_api_rejects():
    assert schema_limits(MATCH_SCHEMA) == []


def test_tokens_are_lowercase_alphanumeric_of_three_or_more():
    assert tokens("GPT-5.5 is OUT, by OpenAI (v2)") == {"gpt", "out", "openai"}


async def test_candidates_without_embeddings_are_embedded_in_batches(repo):
    event = await _event(repo, "Something #nothing")
    cands = [_cand(f"k{i}", f"Plain story {i}", None, text="body") for i in range(150)]
    llm = FakeLLM({"match_confirm": {"matches": []}})
    got = await match_events([event], cands, llm=llm, repo=repo)
    assert got == {event.id: set()}
    assert llm.embed_batches == [100, 50]
    assert {t for _, t in llm.embedded} == {"SEMANTIC_SIMILARITY"}
    # rejections are cached too
    await match_events([event], cands, llm=llm, repo=repo)
    assert llm.calls["match_confirm"] == 1


async def test_events_are_sent_in_calls_of_at_most_ten(repo):
    # each event points along its own axis, as does its one matching candidate
    events = [
        await _event(repo, f"Event number {i} #ev{i}", embedding=unit_basis_vector(i + 2))
        for i in range(12)
    ]
    cands = [
        Candidate(key=f"k{i}", title=f"Story about #ev{i}", at=AT,
                  embedding=unit_basis_vector(i + 2))
        for i in range(12)
    ]
    llm = FakeLLM({"match_confirm": match_by_marker})
    got = await match_events(events, cands, llm=llm, repo=repo)
    assert llm.calls["match_confirm"] == 2
    assert got == {e.id: {f"k{i}"} for i, e in enumerate(events)}


async def test_bad_reply_is_recorded_not_cached_and_bad_indices_ignored(repo):
    event = await _event(repo, "Alibaba released #qwen4")
    other = await _event(repo, "Something else entirely")
    errors: list[str] = []
    llm = FakeLLM({"match_confirm": replies(
        "not json",
        {"matches": [{"event": 0, "candidates": [1, 99, -1]}, {"event": 7, "candidates": [0]}]},
    )})
    first = await match_events([event, other], CANDIDATES, llm=llm, repo=repo, errors=errors)
    assert first == {event.id: set(), other.id: set()}
    assert len(errors) == 1 and "match_confirm" in errors[0]
    # nothing was cached, so the next run asks again
    second = await match_events([event, other], CANDIDATES, llm=llm, repo=repo, errors=errors)
    assert llm.calls["match_confirm"] == 2 and len(errors) == 1
    assert second == {event.id: {"b"}, other.id: set()}


async def test_no_candidates_makes_no_calls(repo):
    event = await _event(repo, "Alibaba released #qwen4")
    llm = FakeLLM()
    assert await match_events([event], [], llm=llm, repo=repo) == {event.id: set()}
    assert sum(llm.calls.values()) == 0


async def test_bad_reply_raises_when_errors_are_not_collected(repo):
    event = await _event(repo, "Alibaba released #qwen4")
    llm = FakeLLM({"match_confirm": "not json"})
    with pytest.raises(MatchError):
        await match_events([event], CANDIDATES, llm=llm, repo=repo)
    assert await cached_matches(repo, [event.id], ["a", "b", "c"]) == {}


async def test_wrong_dimension_embedding_is_replaced_and_embeddings_are_memoised(repo):
    event = await _event(repo, "Something #nothing")
    odd = Candidate(key="odd", title="Odd vector", at=AT, embedding=[1.0] * 10)
    plain = _cand("plain", "No vector", None)
    llm = FakeLLM({"match_confirm": {"matches": []}})
    memo: dict[str, list[float]] = {}
    await match_events([event], [odd, plain], llm=llm, repo=repo, embeddings=memo)
    assert llm.embed_batches == [2] and set(memo) == {"odd", "plain"}
    assert all(len(v) == 1536 for v in memo.values())
    await match_events([event], [odd, plain], llm=llm, repo=repo, embeddings=memo)
    assert llm.embed_batches == [2]  # the second call found both in the memo


async def test_prompt_lines_are_single_lines(repo):
    event = await _event(repo, "Alibaba released\n#qwen4 today")
    cand = _cand("b", "Alibaba ships\n#qwen4\topen weights", 10, text="line one\nline two")
    llm = FakeLLM({"match_confirm": match_by_marker})
    assert await match_events([event], [cand], llm=llm, repo=repo) == {event.id: {"b"}}
    prompt = llm.prompts["match_confirm"][0]
    assert "Alibaba released #qwen4 today" in prompt
    assert "[0] Alibaba ships #qwen4 open weights | line one line two" in prompt


async def test_cached_decisions_are_dropped_when_the_event_text_changes(repo):
    event = await _event(repo, "Alibaba released #qwen4")
    await save_matches(repo, {(event.id, "b"): True})
    await save_consensus(repo, event)  # same text: kept
    assert await cached_matches(repo, [event.id], ["b"]) == {(event.id, "b"): True}
    await save_consensus(repo, event.model_copy(update={"what": "Alibaba shipped #qwen4"}))
    assert await cached_matches(repo, [event.id], ["b"]) == {}


async def test_match_calls_run_concurrently_within_the_bound(repo):
    # 25 events -> 3 calls of at most 10; the second call's reply is malformed
    events = [
        await _event(repo, f"Event number {i} #ev{i}", embedding=unit_basis_vector(i + 2))
        for i in range(25)
    ]
    cands = [
        Candidate(key=f"k{i}", title=f"Story about #ev{i}", at=AT,
                  embedding=unit_basis_vector(i + 2))
        for i in range(25)
    ]

    def script(prompt: str) -> object:
        return "not json" if "#ev10\n" in prompt else match_by_marker(prompt)

    llm = FakeLLM({"match_confirm": script}, delay=0.02)
    errors: list[str] = []
    got = await match_events(events, cands, llm=llm, repo=repo, errors=errors, concurrency=2)
    assert llm.calls["match_confirm"] == 3 and llm.max_in_flight == 2
    assert len(errors) == 1
    expected = {e.id: ({f"k{i}"} if not 10 <= i < 20 else set()) for i, e in enumerate(events)}
    assert got == expected
    # the two good calls were cached; the failed one was not
    cached = await cached_matches(repo, [e.id for e in events], [c.key for c in cands])
    assert {cid for cid, _ in cached} == {e.id for i, e in enumerate(events) if not 10 <= i < 20}


async def test_save_matches_accepts_rows_in_any_order(repo):
    first = await _event(repo, "First #a1")
    second = await _event(repo, "Second #a2")
    await save_matches(repo, {(second.id, "z"): True, (first.id, "b"): False,
                              (first.id, "a"): True})
    assert await cached_matches(repo, [first.id, second.id], ["a", "b", "z"]) == {
        (first.id, "a"): True, (first.id, "b"): False, (second.id, "z"): True
    }


class _FailingEmbedder(FakeLLM):
    """Fails the embed call whose first text starts with ``bad``."""

    def __init__(self) -> None:
        super().__init__(delay=0.01)
        self.finished: list[str] = []

    async def embed(self, texts: list[str], *, task_type: str = "RETRIEVAL_DOCUMENT"):
        await asyncio.sleep(0.01 if texts[0].startswith("bad") else 0.03)
        if texts[0].startswith("bad"):
            raise RuntimeError("HTTP 500")
        self.finished.append(texts[0])
        return [unit_basis_vector(0) for _ in texts]


async def test_embed_candidates_lets_other_batches_finish_before_raising():
    good = [_cand(f"g{i}", f"good {i}", None) for i in range(200)]
    bad = [_cand(f"b{i}", f"bad {i}", None) for i in range(50)]
    llm = _FailingEmbedder()
    memo: dict[str, list[float]] = {}
    with pytest.raises(RuntimeError, match="HTTP 500"):
        await embed_candidates(
            [*good, *bad], llm=llm, memo=memo, semaphore=asyncio.Semaphore(6)
        )
    assert llm.finished == ["good 0\n", "good 100\n"]  # both good batches completed
    assert len(memo) == 200

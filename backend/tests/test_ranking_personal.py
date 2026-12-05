"""Multi-interest personal scoring, mutes and the personal rerank."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import httpx
import pytest

from aidigest.events.candidates import corpus_mean
from aidigest.events.text import tokens
from aidigest.llm.ledger import BudgetExceeded
from aidigest.personalize.profile import load_profile
from aidigest.ranking import tuning
from aidigest.ranking.personal import (
    Interests,
    embed_interests,
    is_muted,
    load_interests,
    rerank,
    score,
)
from tests.ranking_fakes import FakeLLM, event, scored, shown

READER = Interests(queries=["q"], mutes=["crypto", "AI doomerism drama"], profile_text="Likes RL.")


def _unit(v: list[float]) -> list[float]:
    n = math.sqrt(sum(x * x for x in v))
    return [x / n for x in v]


# ---------------------------------------------------------------- interests
def test_interests_load_from_the_shipped_file() -> None:
    profile = load_profile()
    interests = load_interests()
    per_subfield = len(interests.queries) / len(profile["subfields"])
    assert 3 <= per_subfield <= 5
    assert len(set(interests.queries)) == len(interests.queries)
    assert interests.mutes == profile["mutes"]
    for subfield in profile["subfields"]:
        assert subfield in interests.profile_text
    for venue in profile["venues"]:
        assert venue in interests.profile_text
    assert "Andrej Karpathy" in interests.profile_text


def test_interests_from_a_given_file_and_profile(tmp_path: Path) -> None:
    path = tmp_path / "interests.yaml"
    path.write_text(
        "subfields:\n  RL:\n    - 'policy gradient on maths'\n    - 'reward models'\n"
        "  Other:\n    - 'sparse attention'\n"
        "mutes:\n  - 'crypto'\n",
        encoding="utf-8",
    )
    profile = {"subfields": ["RL"], "venues": ["ICML"], "voice": {"tone": ["plain"]}}
    interests = load_interests(str(path), profile=profile)
    assert interests.queries == ["policy gradient on maths", "reward models", "sparse attention"]
    assert interests.mutes == ["crypto"]
    assert "RL" in interests.profile_text
    assert "ICML" in interests.profile_text
    assert "plain" in interests.profile_text


async def test_interests_and_mutes_embed_once_with_the_event_task_type() -> None:
    llm = FakeLLM({})
    vectors = await embed_interests(Interests(["a b c", "d e f"], ["crypto"], ""), llm=llm)
    assert len(vectors.queries) == 2
    assert len(vectors.mutes) == 1
    assert llm.embed_batches == [3]
    assert {task for _, task in llm.embedded} == {tuning.EMBED_TASK_TYPE} == {"CLUSTERING"}
    assert [t for t, _ in llm.embedded] == ["a b c", "d e f", "crypto"]


async def test_embedding_count_mismatch_raises() -> None:
    llm = FakeLLM({}, embed=lambda texts: [[1.0, 0.0]])
    with pytest.raises(ValueError):
        await embed_interests(Interests(["a", "b"], [], ""), llm=llm)


# -------------------------------------------------------------------- score
def test_a_narrow_match_beats_a_story_near_the_average_of_all_interests() -> None:
    dims = 8
    basis = [[1.0 if i == j else 0.0 for i in range(dims)] for j in range(dims)]
    queries = basis[:5]
    narrow = event("narrow", embedding=_unit([1.0, 0.0, 0.0, 0.0, 0.0, 0.1, 0.0, 0.0]))
    average = event("average", embedding=_unit([1.0, 1.0, 1.0, 1.0, 1.0, 0.1, 0.0, 0.0]))
    others = [basis[5], basis[6], basis[7]]
    mean = corpus_mean([narrow.embedding, average.embedding, *others])  # type: ignore[list-item]
    kw: dict[str, Any] = {"query_vectors": queries, "query_tokens": [], "mean": mean}
    assert score(narrow, "", **kw) > score(average, "", **kw)


def test_lexical_match_is_scaled_and_used_without_vectors() -> None:
    query = "speculative decoding draft model latency"
    ev = event("e", title="Speculative decoding with a draft model")
    got = score(ev, "cuts latency", query_vectors=[], query_tokens=[tokens(query)], mean=None)
    expected = (
        0.8
        * len(tokens(query) & tokens(f"{ev.title} cuts latency"))
        / len(tokens(query) | tokens(f"{ev.title} cuts latency"))
    )
    assert got == pytest.approx(expected)
    assert got > 0


def test_score_takes_the_higher_signal_and_is_never_negative() -> None:
    ev = event("e", title="Speculative decoding", embedding=[-1.0, 0.0])
    q = tokens("speculative decoding")
    got = score(ev, "", query_vectors=[[1.0, 0.0]], query_tokens=[q], mean=None)
    assert got == 0.8
    assert score(ev, "", query_vectors=[[1.0, 0.0]], query_tokens=[], mean=None) == 0.0


# -------------------------------------------------------------------- mutes
def test_muted_title_is_detected_case_insensitively() -> None:
    assert is_muted("New CRYPTO token for agents", "", ["crypto"])
    assert is_muted("Weekly roundup", "the latest ai DOOMERISM drama", ["AI doomerism drama"])
    assert not is_muted("Cryptography for model weights", "", ["crypto"])
    assert not is_muted("A new optimizer", "", [])
    assert not is_muted("A new optimizer", "", ["  "])


def test_muted_by_meaning_at_the_cosine_threshold() -> None:
    mute = [1.0, 0.0]
    at = math.cos(math.acos(tuning.MUTE_COSINE) - 1e-6)
    below = math.cos(math.acos(tuning.MUTE_COSINE) + 1e-3)
    kw: dict[str, Any] = {"mute_vectors": [mute], "mean": None}
    assert is_muted("Plain title", "", [], embedding=[at, math.sqrt(1 - at * at)], **kw)
    assert not is_muted("Plain title", "", [], embedding=[below, math.sqrt(1 - below**2)], **kw)
    assert not is_muted("Plain title", "", [], embedding=None, **kw)
    assert is_muted("Crypto title", "", ["crypto"], embedding=None, **kw)


# ------------------------------------------------------------------- rerank
NO_MUTES: dict[str, Any] = {"mute_vectors": [], "mean": None}


def _cards(ids: list[str]) -> dict[str, str]:
    return {i: f"title: {i}\ntype: product" for i in ids}


async def test_rerank_reorders_the_top_by_personal_score() -> None:
    n = tuning.PERSONAL_RERANK_SIZE + 5
    events = [
        scored(f"p{k:02d}", fused=k / 100).model_copy(update={"personal": 1.0 - k / 100})
        for k in range(n)
    ]
    sent = [f"p{k:02d}" for k in range(tuning.PERSONAL_RERANK_SIZE)]

    def reply(prompt: str) -> dict[str, Any]:
        titles = shown(prompt)
        return {"order": [titles.index(t) + 1 for t in sorted(titles, reverse=True)]}

    llm = FakeLLM({"personal_rerank": reply})
    got, degraded = await rerank(
        events, _cards([e.event.id for e in events]), llm=llm, interests=READER, **NO_MUTES
    )
    assert got == sorted(sent, reverse=True)
    assert degraded is False
    prompt = llm.prompts["personal_rerank"][0]
    assert sorted(shown(prompt)) == sent
    assert "Likes RL." in prompt
    assert "{{" not in prompt


async def test_rerank_unusable_reply_gives_fused_order() -> None:
    events = [
        scored("a", 0.2).model_copy(update={"personal": 0.9}),
        scored("b", 0.9).model_copy(update={"personal": 0.1}),
        scored("c", 0.5).model_copy(update={"personal": 0.5}),
    ]
    for bad in ("not json", {"order": "1"}, {"order": [7, 0]}, httpx.ConnectError("transport")):
        llm = FakeLLM({"personal_rerank": bad})
        got = await rerank(events, _cards(["a", "b", "c"]), llm=llm, interests=READER, **NO_MUTES)
        assert got == (["b", "c", "a"], True)


async def test_rerank_drops_muted_and_fills_omissions_in_fused_order() -> None:
    events = [
        scored("a", 0.9).model_copy(update={"personal": 0.9}),
        scored("b", 0.8).model_copy(update={"personal": 0.8}),
        scored("c", 0.7).model_copy(update={"personal": 0.7}),
        scored("m", 0.95, title="Crypto agents").model_copy(update={"personal": 1.0}),
    ]
    cards = _cards(["a", "b", "c"]) | {"m": "title: Crypto agents"}

    def reply(prompt: str) -> dict[str, Any]:
        titles = shown(prompt)
        return {"order": [titles.index("c") + 1, titles.index("c") + 1, 42]}

    got = await rerank(
        events, cards, llm=FakeLLM({"personal_rerank": reply}), interests=READER, **NO_MUTES
    )
    assert got == (["c", "a", "b"], False)


async def test_rerank_of_nothing_makes_no_call() -> None:
    llm = FakeLLM({})
    assert await rerank([], {}, llm=llm, interests=READER, **NO_MUTES) == ([], False)
    assert llm.calls["personal_rerank"] == 0


async def test_rerank_drops_an_event_muted_by_meaning() -> None:
    events = [
        scored("a", 0.9, embedding=[0.0, 1.0]).model_copy(update={"personal": 0.9}),
        scored("near", 0.8, embedding=[1.0, 0.0]).model_copy(update={"personal": 1.0}),
    ]
    llm = FakeLLM({"personal_rerank": {"order": [1]}})
    got = await rerank(events, _cards(["a", "near"]), llm=llm, interests=READER,
                       mute_vectors=[[0.99, 0.1]], mean=None)  # fmt: skip
    assert got == (["a"], False)
    assert shown(llm.prompts["personal_rerank"][0]) == ["a"]


@pytest.mark.parametrize("error", [BudgetExceeded("spent"), KeyError("unknown stage")])
async def test_rerank_lets_budget_and_configuration_errors_propagate(error: Exception) -> None:
    events = [scored("a", 0.5)]
    with pytest.raises(type(error)):
        await rerank(events, _cards(["a"]), llm=FakeLLM({"personal_rerank": error}),
                     interests=READER, **NO_MUTES)  # fmt: skip


async def test_a_non_json_response_body_falls_back() -> None:
    error = json.JSONDecodeError("Expecting value", "<html>", 0)
    got = await rerank([scored("a", 0.5)], _cards(["a"]), llm=FakeLLM({"personal_rerank": error}),
                       interests=READER, **NO_MUTES)  # fmt: skip
    assert got == (["a"], True)

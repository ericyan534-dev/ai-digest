"""The papers funnel: relevance cut, fused paper rank, one read by the model."""

from __future__ import annotations

import json
import math
from typing import Any

import httpx
import pytest

from aidigest.llm.ledger import BudgetExceeded
from aidigest.ranking import tuning
from aidigest.ranking.models import ScoredEvent
from aidigest.ranking.papers import PaperPick, PaperResult, has_code, select_papers
from aidigest.ranking.personal import Interests
from tests.ranking_fakes import FakeLLM, member, scored, shown, signals

READER = Interests(queries=["q"], mutes=["crypto"], profile_text="Works on RL for language models.")
QUERY = [[1.0, 0.0]]


def _paper(pid: str, relevance: float, *, breadth: float = 0.5, attention: float = 0.0,
           fused: float = 0.5, title: str | None = None) -> ScoredEvent:  # fmt: skip
    """A paper whose personal score against QUERY is ``relevance`` (a cosine)."""
    angle = math.acos(max(-1.0, min(1.0, relevance)))
    return scored(
        pid,
        fused,
        event_type="paper",
        title=title or pid,
        embedding=[math.cos(angle), math.sin(angle)],
        sig=signals(breadth=breadth, attention=attention),
    )


def _abstracts(papers: list[ScoredEvent], text: str = "An abstract.") -> dict[str, str]:
    return {p.event.id: text for p in papers}


def _picks(prompt: str, k: int, *, reason: str = "It reports 12% gains.") -> dict[str, Any]:
    titles = shown(prompt, tag="paper", heading="# Papers")
    return {
        "picks": [{"n": n, "reason": reason} for n in range(1, min(k, len(titles)) + 1)],
        "trend": "Two papers agree.",
        "trend_papers": [1, 2],
    }


async def _select(papers: list[ScoredEvent], llm: FakeLLM, **kw: Any) -> PaperResult:
    kw.setdefault("abstracts", _abstracts(papers))
    kw.setdefault("attention", {})
    kw.setdefault("code", set())
    kw.setdefault("mute_vectors", [])
    return await select_papers(papers, llm=llm, interests=READER, query_vectors=QUERY, mean=None,
                               **kw)  # fmt: skip


def test_has_code_reads_repository_identity_keys() -> None:
    assert has_code([member("arxiv", "primary", identity_keys=["arxiv:2601.00001", "gh:acme/x"])])
    assert has_code([member("hn", "discussion", identity_keys=["link:gh:acme/x"])])
    assert not has_code([member("arxiv", "primary", identity_keys=["arxiv:2601.00001"])])
    assert not has_code([])


async def test_keeps_the_most_relevant_and_sends_at_most_thirty() -> None:
    relevant = [_paper(f"r{k:03d}", 0.99 - k / 1000) for k in range(tuning.PAPERS_RELEVANT)]
    # Less relevant than every kept paper but first on every other signal.
    loud = [_paper(f"z{k:02d}", 0.1, breadth=1.0, attention=1.0) for k in range(20)]
    papers = loud + relevant
    llm = FakeLLM({"paper_read": lambda p: _picks(p, 6)})
    await _select(papers, llm, code={p.event.id for p in loud})

    assert llm.calls["paper_read"] == 1
    sent = shown(llm.prompts["paper_read"][0], tag="paper", heading="# Papers")
    assert len(sent) == tuning.PAPERS_READ
    assert not any(t.startswith("z") for t in sent)


async def test_only_papers_are_candidates_and_muted_ones_are_dropped() -> None:
    papers = [_paper("p1", 0.9), _paper("p2", 0.8), _paper("m", 0.95, title="Crypto RL")]
    news = scored("news", 0.99, event_type="model_release")
    llm = FakeLLM({"paper_read": lambda p: _picks(p, 8)})
    await _select([news, *papers], llm)
    sent = shown(llm.prompts["paper_read"][0], tag="paper", heading="# Papers")
    assert sorted(sent) == ["p1", "p2"]


async def test_abstracts_are_cut_and_the_reader_is_described() -> None:
    papers = [_paper("p1", 0.9)]
    llm = FakeLLM({"paper_read": lambda p: _picks(p, 1)})
    await _select(papers, llm, abstracts={"p1": "word " * 1000})
    prompt = llm.prompts["paper_read"][0]
    assert "word " * 300 in prompt
    body = prompt.rsplit("# Papers", 1)[-1]
    abstract = body.split("abstract: ", 1)[1].split("\n</paper>", 1)[0]
    assert len(abstract) <= tuning.PAPER_ABSTRACT_MAX_CHARS
    assert "Works on RL for language models." in prompt
    assert "{{" not in prompt


async def test_picks_map_to_papers_and_caps_hold() -> None:
    papers = [_paper(f"p{k:02d}", 0.99 - k / 100) for k in range(12)]

    def reply(prompt: str) -> dict[str, Any]:
        titles = shown(prompt, tag="paper", heading="# Papers")
        picks = [{"n": n, "reason": "r" * 400} for n in range(1, 11)]
        picks.insert(1, {"n": 99, "reason": "unknown"})
        picks.insert(2, {"n": 1, "reason": "repeat"})
        return {
            "picks": picks,
            "trend": "t" * 1000,
            "trend_papers": [titles.index("p03") + 1, 99, titles.index("p03") + 1],
        }

    llm = FakeLLM({"paper_read": reply})
    result = await _select(papers, llm)
    sent = shown(llm.prompts["paper_read"][0], tag="paper", heading="# Papers")

    assert result.degraded is False
    assert len(result.picks) == tuning.PAPERS_MAX_PICKS
    assert [p.event_id for p in result.picks] == sent[: tuning.PAPERS_MAX_PICKS]
    assert all(len(p.reason) == tuning.PAPER_REASON_MAX_CHARS for p in result.picks)
    assert len(result.trend) == tuning.PAPERS_TREND_MAX_CHARS
    assert result.trend_ids == ["p03"]


async def test_unusable_reply_degrades_to_the_fused_paper_rank() -> None:
    papers = [_paper(f"p{k:02d}", 0.99 - k / 100) for k in range(10)]
    for bad in ("not json", {"picks": "x"}, {"picks": [{"n": 50, "reason": "x"}]},
                httpx.ConnectError("transport")):  # fmt: skip
        result = await _select(papers, FakeLLM({"paper_read": bad}))
        assert result.degraded is True
        assert result.trend == "" and result.trend_ids == []
        assert result.picks == [PaperPick(f"p{k:02d}", "") for k in range(6)]


async def test_no_papers_make_no_call() -> None:
    llm = FakeLLM({})
    result = await _select([scored("news", 0.9)], llm)
    assert result == PaperResult(picks=[], trend="", trend_ids=[], degraded=False)
    assert llm.calls["paper_read"] == 0


async def test_linked_code_and_upvotes_outrank_an_equally_relevant_bare_paper() -> None:
    bare = _paper("bare", 0.8)
    backed = _paper("backed", 0.8)
    others = [_paper(f"o{k}", 0.5) for k in range(3)]
    papers = [bare, backed, *others]
    llm = FakeLLM({"paper_read": "not json"})
    result = await _select(papers, llm, code={"backed"}, attention={"backed": 0.9})
    order = [p.event_id for p in result.picks]
    assert order.index("backed") < order.index("bare")


async def test_mutes_match_paper_titles_and_meaning_but_not_abstracts() -> None:
    papers = [
        _paper("titled", 0.9, title="Crypto RL"),
        _paper("abstract", 0.9),
        _paper("meaning", 0.9),
        _paper("kept", 0.8),
    ]
    abstracts = _abstracts(papers) | {"abstract": "We compare against crypto benchmarks."}
    # Only "meaning" points the mute's way; the others sit near the interest axis.
    off_topic = papers[2].event.model_copy(update={"embedding": [-1.0, 0.0]})
    papers[2] = papers[2].model_copy(update={"event": off_topic})
    llm = FakeLLM({"paper_read": lambda p: _picks(p, 8)})
    await _select(papers, llm, abstracts=abstracts, mute_vectors=[[-1.0, 0.1]])
    sent = shown(llm.prompts["paper_read"][0], tag="paper", heading="# Papers")
    assert sorted(sent) == ["abstract", "kept"]


async def test_long_titles_are_cut() -> None:
    papers = [_paper("p1", 0.9, title="T" * 5000)]
    llm = FakeLLM({"paper_read": lambda p: _picks(p, 1)})
    await _select(papers, llm)
    title = shown(llm.prompts["paper_read"][0], tag="paper", heading="# Papers")[0]
    assert len(title) == tuning.PAPER_ABSTRACT_MAX_CHARS


async def test_too_few_picks_are_topped_up_and_marked_degraded() -> None:
    papers = [_paper(f"p{k:02d}", 0.99 - k / 100) for k in range(10)]

    def reply(prompt: str) -> dict[str, Any]:
        titles = shown(prompt, tag="paper", heading="# Papers")
        return {"picks": [{"n": titles.index("p07") + 1, "reason": "Strong."},
                          {"n": titles.index("p08") + 1, "reason": "Also."}],
                "trend": "A trend.", "trend_papers": [titles.index("p07") + 1]}  # fmt: skip

    result = await _select(papers, FakeLLM({"paper_read": reply}))
    assert result.degraded is True
    assert [p.event_id for p in result.picks] == ["p07", "p08", "p00", "p01", "p02", "p03"]
    assert [p.reason for p in result.picks] == ["Strong.", "Also.", "", "", "", ""]
    assert result.trend == "A trend."
    assert result.trend_ids == ["p07"]


async def test_picking_every_paper_of_a_small_day_is_enough() -> None:
    papers = [_paper(f"p{k}", 0.9 - k / 10) for k in range(3)]
    result = await _select(papers, FakeLLM({"paper_read": lambda p: _picks(p, 3)}))
    assert result.degraded is False
    assert len(result.picks) == 3


@pytest.mark.parametrize("error", [BudgetExceeded("spent"), KeyError("unknown stage")])
async def test_select_papers_lets_budget_and_configuration_errors_propagate(
    error: Exception,
) -> None:
    with pytest.raises(type(error)):
        await _select([_paper("p1", 0.9)], FakeLLM({"paper_read": error}))


async def test_a_non_json_response_body_falls_back() -> None:
    error = json.JSONDecodeError("Expecting value", "<html>", 0)
    result = await _select([_paper("p1", 0.9)], FakeLLM({"paper_read": error}))
    assert result.degraded is True
    assert result.picks == [PaperPick("p1", "")]

"""Which model-call failures stop a run and which are tolerated, across ranking and writing."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import httpx
import pytest

from aidigest.db.repo import Repo
from aidigest.flows import shadow
from aidigest.issue import assemble, verify, writer
from aidigest.llm.ledger import BudgetExceeded
from aidigest.ranking.editorial import checklists, rank_list
from aidigest.ranking.personal import rerank
from tests.events_fakes import FakeLLM
from tests.test_issue_assemble import ISSUE, ledger, save_day, scripts, seed  # noqa: F401
from tests.test_issue_verify import _support_pack, _units
from tests.test_issue_writer import make_pack
from tests.test_ranking_editorial import POLICY, _five, scored
from tests.test_ranking_editorial import _cards as editorial_cards
from tests.test_ranking_papers import _paper, _select
from tests.test_ranking_personal import NO_MUTES, READER
from tests.test_ranking_personal import _cards as personal_cards
from tests.test_shadow_flow import DAY, Calls, calls, stage  # noqa: F401

REQUEST = httpx.Request("POST", "https://models.example/generate")


def status_error(code: int) -> httpx.HTTPStatusError:
    return httpx.HTTPStatusError(
        str(code), request=REQUEST, response=httpx.Response(code, request=REQUEST)
    )


# What must stop a run, and what may be skipped.
REJECTED = [status_error(400), status_error(401), status_error(403), status_error(404)]
TRANSIENT = [status_error(408), status_error(429), status_error(503), httpx.ReadTimeout("slow")]


def ids(errors: list[Exception]) -> list[str]:
    return [
        type(e).__name__ + str(getattr(getattr(e, "response", None), "status_code", ""))
        for e in errors
    ]


# ------------------------------------------------------------------ ranking
@pytest.mark.parametrize("error", REJECTED, ids=ids(REJECTED))
async def test_rejected_calls_stop_every_ranking_model_stage(error: Exception) -> None:
    with pytest.raises(httpx.HTTPStatusError):
        await checklists(
            [scored("e1", 0.5)], editorial_cards(["e1"]), llm=FakeLLM({"event_checklist": error})
        )
    with pytest.raises(httpx.HTTPStatusError):
        await rank_list(
            _five(),
            editorial_cards(list("abcde")),
            llm=FakeLLM({"rank_list": error}),
            policy=POLICY,
        )
    events = [scored("a", 0.2).model_copy(update={"personal": 0.9}), scored("b", 0.9)]
    with pytest.raises(httpx.HTTPStatusError):
        await rerank(
            events,
            personal_cards(["a", "b"]),
            llm=FakeLLM({"personal_rerank": error}),
            interests=READER,
            **NO_MUTES,
        )
    with pytest.raises(httpx.HTTPStatusError):
        await _select(
            [_paper(f"p{k}", 0.9 - k / 100) for k in range(8)], FakeLLM({"paper_read": error})
        )


@pytest.mark.parametrize("error", TRANSIENT, ids=ids(TRANSIENT))
async def test_transient_failures_are_still_tolerated_in_ranking(error: Exception) -> None:
    assert await checklists(
        [scored("e1", 0.5)], editorial_cards(["e1"]), llm=FakeLLM({"event_checklist": error})
    ) == ({}, ["e1"])
    result = await rank_list(
        _five(), editorial_cards(list("abcde")), llm=FakeLLM({"rank_list": error}), policy=POLICY
    )
    assert result.degraded is True
    events = [scored("a", 0.2).model_copy(update={"personal": 0.9}), scored("b", 0.9)]
    got = await rerank(
        events, personal_cards(["a", "b"]), llm=FakeLLM({"personal_rerank": error}),
        interests=READER, **NO_MUTES,
    )  # fmt: skip
    assert got[1] is True
    papers = await _select(
        [_paper(f"p{k}", 0.9 - k / 100) for k in range(8)], FakeLLM({"paper_read": error})
    )
    assert papers.degraded is True


# ------------------------------------------------------------------ writing
@pytest.mark.parametrize("error", REJECTED, ids=ids(REJECTED))
async def test_rejected_calls_stop_the_support_check_and_the_writer(error: Exception) -> None:
    with pytest.raises(httpx.HTTPStatusError):
        await verify.check_support(_units(), _support_pack(), llm=FakeLLM({"claim_verify": error}))
    ok = {"claim_verify": {"unsupported": []}}
    with pytest.raises(httpx.HTTPStatusError):
        await writer.write_top(make_pack(), llm=FakeLLM({**ok, "story_write": error}))
    with pytest.raises(httpx.HTTPStatusError):
        await writer.write_lead(make_pack(), llm=FakeLLM({**ok, "lead_candidates": error}))
    with pytest.raises(httpx.HTTPStatusError):
        await writer.write_briefs([make_pack()], llm=FakeLLM({**ok, "brief_write": error}))


@pytest.mark.parametrize("error", TRANSIENT, ids=ids(TRANSIENT))
async def test_transient_failures_are_still_tolerated_in_writing(error: Exception) -> None:
    with pytest.raises(verify.SupportCheckUnavailable):
        await verify.check_support(_units(), _support_pack(), llm=FakeLLM({"claim_verify": error}))
    ok = {"claim_verify": {"unsupported": []}}
    assert await writer.write_top(make_pack(), llm=FakeLLM({**ok, "story_write": error})) is None
    assert (
        await writer.write_lead(make_pack(), llm=FakeLLM({**ok, "lead_candidates": error})) is None
    )
    assert await writer.write_briefs([make_pack()], llm=FakeLLM({**ok, "brief_write": error})) == {}
    notes: list[str] = []
    from tests.test_issue_writer import GOOD_TOP

    item = await writer.write_top(
        make_pack(), llm=FakeLLM({"story_write": GOOD_TOP, "claim_verify": error}), notes=notes
    )
    assert item is not None and notes == [writer.DEGRADED_VERIFY]


@pytest.mark.db
@pytest.mark.parametrize("error", REJECTED, ids=ids(REJECTED))
async def test_a_rejected_call_stops_build_issue_and_saves_nothing(
    repo: Repo, error: Exception
) -> None:
    lead = await seed(repo, "Acme", "Orion")
    top = await seed(repo, "Zento", "Kite")
    await save_day(repo, [(lead, "lead"), (top, "top")])
    with pytest.raises(httpx.HTTPStatusError):
        await assemble.build_issue(repo, llm=FakeLLM(scripts(story_write=error)), issue_id=ISSUE)
    assert await assemble.load_document(repo, ISSUE) is None


@pytest.mark.db
@pytest.mark.parametrize("error", TRANSIENT, ids=ids(TRANSIENT))
async def test_a_transient_failure_degrades_build_issue_without_stopping_it(
    repo: Repo, error: Exception
) -> None:
    lead = await seed(repo, "Acme", "Orion")
    top = await seed(repo, "Zento", "Kite")
    await save_day(repo, [(lead, "lead"), (top, "top")])
    doc = await assemble.build_issue(repo, llm=FakeLLM(scripts(story_write=error)), issue_id=ISSUE)
    assert {i.title for s in doc.sections for i in s.items} == {"Zento releases Kite"}


# --------------------------------------------------------------- shadow run
@pytest.mark.db
@pytest.mark.parametrize("name", ["facts", "assign", "consolidate"])
async def test_a_rejected_call_in_a_shadow_stage_stops_the_later_model_stages(
    repo: Repo,
    calls: Calls,  # noqa: F811
    tmp_path: Path,
    name: str,
) -> None:
    calls.fail[name] = status_error(403)
    result = await shadow.run_shadow(repo, llm=FakeLLM(scripts()), day=DAY, out_root=tmp_path)
    failed = stage(result, name)
    assert not failed.ok and failed.detail["configuration_error"] is True
    assert "403" in failed.detail["error"]
    order = ["facts", "assign", "consolidate"]
    assert calls.order == order[: order.index(name) + 1]
    for later in order[order.index(name) + 1 :] + ["rank", "write"]:
        skipped = stage(result, later)
        assert not skipped.ok and "configuration error" in skipped.detail["skipped"], later
    assert not stage(result, "render").ok


@pytest.mark.db
async def test_a_transient_failure_in_a_shadow_stage_does_not_stop_the_others(
    repo: Repo,
    calls: Calls,  # noqa: F811
    tmp_path: Path,
) -> None:
    calls.fail["facts"] = status_error(503)
    result = await shadow.run_shadow(repo, llm=FakeLLM(scripts()), day=DAY, out_root=tmp_path)
    assert (
        not stage(result, "facts").ok and "configuration_error" not in stage(result, "facts").detail
    )
    assert calls.order == ["facts", "assign", "consolidate"]


def test_budget_errors_are_not_confused_with_http_errors() -> None:
    assert not isinstance(BudgetExceeded("x"), httpx.HTTPError)
    assert Any  # keep the import used for annotations above

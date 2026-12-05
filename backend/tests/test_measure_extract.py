"""Reference event extraction from stored newsletter issues (scripted LLM, synthetic text)."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta, timezone

import pytest

from aidigest.measure.extract import (
    EXTRACT_SCHEMA,
    ExtractionError,
    clip,
    extract_events,
    extract_pending,
    split_text,
)
from aidigest.measure.models import ReferenceIssue
from aidigest.measure.store import issues_needing_extraction, list_events, save_issue
from tests.measure_fakes import FakeLLM, replies, schema_limits

ISSUE = ReferenceIssue(
    id="ainews:2026-12-04",
    curator="ainews",
    published_at=datetime(2026, 12, 4, 6, tzinfo=UTC),
    url="https://example.test/ainews/4",
    title="[AINews] Synthetic issue",
    raw_text="Synthetic paragraph about a model release.\n\nAnother synthetic paragraph.",
)


def _issue(curator: str, day: int, text: str) -> ReferenceIssue:
    return ISSUE.model_copy(
        update={
            "id": f"{curator}:2026-12-{day:02d}",
            "curator": curator,
            "published_at": datetime(2026, 12, day, 11, tzinfo=UTC),
            "title": f"{curator} issue {day}",
            "raw_text": text,
        }
    )


async def test_extract_maps_fields_and_keeps_one_lead():
    llm = FakeLLM({"reference_extract": {"events": [
        {"what": "Alibaba released Qwen4-35B-A3B under Apache-2.0", "who": ["Alibaba"],
         "url": "https://x/q", "is_lead": True},
        {"what": "Cognition raised $3B at a $78B valuation", "who": ["Cognition"],
         "url": None, "is_lead": True}]}})
    events = await extract_events(ISSUE, llm=llm)
    assert [(e.position, e.is_lead) for e in events] == [(0, True), (1, False)]
    first = events[0]
    assert first.issue_id == ISSUE.id
    assert first.who == ["Alibaba"] and first.url == "https://x/q"
    assert events[1].url is None
    assert llm.calls["reference_extract"] == 1
    assert ISSUE.raw_text in llm.prompts["reference_extract"][0]


async def test_long_issue_is_chunked_and_positions_continue():
    para = "x" * 998
    text = "\n\n".join([para] * 50) + "yy"  # 50,000 characters
    assert len(text) == 50_000

    def script(prompt: str) -> dict:
        return {"events": [
            {"what": "Lab A shipped model one", "who": ["A"], "url": None, "is_lead": True},
            {"what": "Lab B shipped model two", "who": ["B"], "url": None, "is_lead": False},
        ]}

    llm = FakeLLM({"reference_extract": script})
    events = await extract_events(ISSUE.model_copy(update={"raw_text": text}), llm=llm)
    assert llm.calls["reference_extract"] == 3
    assert [e.position for e in events] == list(range(len(events))) == list(range(6))
    assert [e.position for e in events if e.is_lead] == [0]  # only the first chunk leads


def _long_text(parts: int) -> str:
    """Text that splits into exactly ``parts`` chunks (a chunk holds 24 paragraphs)."""
    return "\n\n".join(["x" * 998] * (24 * (parts - 1) + 1))


async def test_later_chunks_see_earlier_events_and_issue_is_capped_at_60():
    calls = {"n": 0}

    def script(prompt: str) -> dict:
        calls["n"] += 1
        n = calls["n"]
        return {"events": [
            {"what": f"Chunk {n} event {i}", "who": [], "url": None, "is_lead": i == 0}
            for i in range(25)
        ]}

    llm = FakeLLM({"reference_extract": script})
    issue = ISSUE.model_copy(update={"raw_text": _long_text(3)})
    events = await extract_events(issue, llm=llm)
    assert llm.calls["reference_extract"] == 3
    assert len(events) == 60 and [e.position for e in events] == list(range(60))
    assert events[-1].what == "Chunk 3 event 9"
    first, second, third = llm.prompts["reference_extract"]
    assert "already listed" not in first
    assert "- Chunk 1 event 24" in second and "Chunk 2 event" not in second
    assert "- Chunk 1 event 0" in third and "- Chunk 2 event 24" in third


async def test_capped_issue_stops_calling_the_model():
    def script(prompt: str) -> dict:
        return {"events": [
            {"what": f"Event {i}", "who": [], "url": None, "is_lead": False}
            for i in range(40)
        ]}

    llm = FakeLLM({"reference_extract": script})
    events = await extract_events(ISSUE.model_copy(update={"raw_text": _long_text(3)}), llm=llm)
    assert len(events) == 60 and llm.calls["reference_extract"] == 2


async def test_missing_lead_defaults_to_the_first_event():
    llm = FakeLLM({"reference_extract": {"events": [
        {"what": "Lab A shipped a model", "who": [], "url": None, "is_lead": False},
        {"what": "Lab B shipped a model", "who": [], "url": None, "is_lead": False},
    ]}})
    events = await extract_events(ISSUE, llm=llm)
    assert [e.is_lead for e in events] == [True, False]


async def test_published_date_in_prompt_is_utc():
    late_evening = datetime(2026, 12, 4, 23, tzinfo=timezone(timedelta(hours=-5)))
    llm = FakeLLM({"reference_extract": {"events": []}})
    await extract_events(ISSUE.model_copy(update={"published_at": late_evening}), llm=llm)
    assert "Published: 2026-12-05" in llm.prompts["reference_extract"][0]


def test_schema_has_no_limits_the_api_rejects():
    assert schema_limits(EXTRACT_SCHEMA) == []
    assert EXTRACT_SCHEMA["properties"]["events"]["maxItems"] == 40  # top level only


async def test_long_fields_are_cut_after_parsing():
    long_what = " ".join(["word"] * 80)  # 399 characters
    names = [f"Org {i} " + "n" * 100 for i in range(9)]
    llm = FakeLLM({"reference_extract": {"events": [
        {"what": long_what, "who": names, "url": None, "is_lead": True},
    ]}})
    [event] = await extract_events(ISSUE, llm=llm)
    assert len(event.what) <= 250 and event.what.endswith("word")
    assert long_what.startswith(event.what) and len(event.what) > 240
    assert len(event.who) == 6
    assert all(len(w) <= 80 for w in event.who) and event.who[0] == "Org 0"  # word boundary


def test_clip_cuts_at_a_word_boundary_or_hard_when_there_is_none():
    assert clip("short", 10) == "short"
    assert clip("alpha beta gamma", 12) == "alpha beta"
    assert clip("alpha beta gamma", 10) == "alpha beta"
    assert clip("x" * 30, 10) == "x" * 10


def test_split_text_respects_paragraphs_and_limit():
    paras = ["a" * 10, "b" * 10, "c" * 10]
    assert split_text("\n\n".join(paras), limit=22) == ["a" * 10 + "\n\n" + "b" * 10, "c" * 10]
    assert split_text("short", limit=22) == ["short"]
    # a single paragraph longer than the limit is cut so no chunk exceeds it
    chunks = split_text("z" * 50, limit=22)
    assert all(len(c) <= 22 for c in chunks) and "".join(chunks) == "z" * 50


@pytest.mark.parametrize(
    "reply",
    ["not json", {"items": []}, {"events": "nope"}, {"events": [{"who": []}]}, "[1, 2]"],
)
async def test_bad_reply_raises_extraction_error(reply):
    llm = FakeLLM({"reference_extract": reply})
    with pytest.raises(ExtractionError):
        await extract_events(ISSUE, llm=llm)


async def test_blank_entries_are_dropped_and_fields_cleaned():
    llm = FakeLLM({"reference_extract": {"events": [
        {"what": "  ", "who": [], "url": None, "is_lead": True},
        {"what": "Lab C published a paper", "who": ["Lab C", 3], "url": "", "is_lead": False},
    ]}})
    events = await extract_events(ISSUE, llm=llm)
    assert [(e.position, e.what, e.who, e.url, e.is_lead) for e in events] == [
        (0, "Lab C published a paper", ["Lab C"], None, True)  # the lead was blank
    ]


@pytest.mark.db
async def test_extraction_failure_skips_issue(repo):
    await save_issue(repo, _issue("ainews", 4, "Synthetic ainews body about releases."))
    await save_issue(repo, _issue("tldr_ai", 4, "Synthetic tldr body about funding."))

    def script(prompt: str) -> object:
        if "ainews issue 4" in prompt:
            return "not json"
        return {"events": [
            {"what": "Brave raised a round", "who": ["Brave"], "url": None, "is_lead": True}
        ]}

    llm = FakeLLM({"reference_extract": script})
    assert await extract_pending(repo, llm=llm) == {"extracted": 1, "failed": 1}
    events = await list_events(repo, since=ISSUE.published_at.date(), until=ISSUE.published_at.date())
    assert [(e.issue_id, e.what) for e in events] == [("tldr_ai:2026-12-04", "Brave raised a round")]
    # neither issue is offered again: one is extracted, the other marked failed
    assert await issues_needing_extraction(repo) == []
    assert await extract_pending(repo, llm=FakeLLM({"reference_extract": replies()})) == {
        "extracted": 0, "failed": 0
    }


def _scripted_by_title(bad_titles: dict[str, object]):
    """Reply per issue: ``bad_titles`` maps an issue title to its reply (or an
    exception to raise); every other issue gets one lead event."""

    def script(prompt: str) -> object:
        for title, reply in bad_titles.items():
            if f"Title: {title}\n" in prompt:
                if isinstance(reply, Exception):
                    raise reply
                return reply
        return {"events": [{"what": "Lab shipped a model", "who": [], "url": None,
                            "is_lead": True}]}

    return script


@pytest.mark.db
async def test_extract_pending_runs_issues_concurrently_within_the_bound(repo):
    for day in range(1, 11):
        await save_issue(repo, _issue("tldr_ai", day, f"Synthetic body {day}."))
    llm = FakeLLM(
        {"reference_extract": _scripted_by_title({"tldr_ai issue 4": "not json"})},
        delay=0.02,
    )
    assert await extract_pending(repo, llm=llm, concurrency=3) == {"extracted": 9, "failed": 1}
    assert llm.max_in_flight == 3
    assert [i.id for i in await issues_needing_extraction(repo)] == []


@pytest.mark.db
async def test_an_unexpected_error_is_raised_after_the_other_issues_finish(repo):
    for day in range(1, 6):
        await save_issue(repo, _issue("tldr_ai", day, f"Synthetic body {day}."))
    llm = FakeLLM(
        {"reference_extract": _scripted_by_title({"tldr_ai issue 2": RuntimeError("HTTP 503")})},
        delay=0.01,
    )
    with pytest.raises(RuntimeError, match="HTTP 503"):
        await extract_pending(repo, llm=llm, concurrency=2)
    # the four other issues were extracted and saved; the failed one is left to retry
    assert [i.id for i in await issues_needing_extraction(repo)] == ["tldr_ai:2026-12-02"]
    events = await list_events(repo, since=date(2026, 12, 1), until=date(2026, 12, 5))
    assert len(events) == 4

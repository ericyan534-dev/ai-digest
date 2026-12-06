"""The step after ingest: read and group new items, tolerating outages, not configuration errors."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

import httpx
import pytest

from aidigest.db.repo import Repo
from aidigest.flows import process_new as flow
from aidigest.llm.ledger import BudgetExceeded
from scripts import process_new as script
from tests.events_fakes import FakeLLM

NOW = datetime(2026, 12, 5, 12, 0, tzinfo=UTC)


def status_error(code: int) -> httpx.HTTPStatusError:
    request = httpx.Request("POST", "https://models.example/x?key=SECRET")
    return httpx.HTTPStatusError(
        "bad", request=request, response=httpx.Response(code, request=request)
    )


@pytest.fixture
def steps(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    state: dict[str, Any] = {"calls": [], "fail": {}}

    def make(name: str) -> Any:
        async def step(repo: Repo, *, llm: Any, since: datetime, **kw: Any) -> dict[str, int]:
            state["calls"].append((name, since))
            state.setdefault("limits", {})[name] = kw.get("limit")
            if name in state["fail"]:
                raise state["fail"][name]
            return {"done": 3}

        return step

    monkeypatch.setattr(flow, "extract_pending", make("facts"))
    monkeypatch.setattr(flow, "assign_pending", make("assign"))
    return state


@pytest.mark.db
async def test_facts_then_assign_for_the_last_three_days(repo: Repo, steps: dict[str, Any]) -> None:
    result = await flow.process_new(repo, llm=FakeLLM({}), now=NOW)
    assert result.exit_code == 0 and result.notes == []
    assert [c[0] for c in steps["calls"]] == ["facts", "assign"]
    assert all(c[1] == NOW - timedelta(days=2) for c in steps["calls"])  # no facts yet
    assert result.counts == {"facts": {"done": 3}, "assign": {"done": 3}}
    assert script.format_result(result) == ["facts: done=3", "assign: done=3"]


@pytest.mark.db
async def test_a_spent_budget_ends_the_step_cleanly(repo: Repo, steps: dict[str, Any]) -> None:
    steps["fail"]["facts"] = BudgetExceeded("daily LLM budget of $8.00 is used up")
    result = await flow.process_new(repo, llm=FakeLLM({}), now=NOW)
    assert result.exit_code == 0 and "budget" in result.notes[0]
    assert [c[0] for c in steps["calls"]] == ["facts"]


@pytest.mark.db
@pytest.mark.parametrize("error", [status_error(503), status_error(429), httpx.ReadTimeout("slow")])
async def test_a_model_outage_ends_the_step_cleanly(
    repo: Repo, steps: dict[str, Any], error: Exception
) -> None:
    steps["fail"]["assign"] = error
    result = await flow.process_new(repo, llm=FakeLLM({}), now=NOW)
    assert result.exit_code == 0 and "unavailable" in result.notes[0]
    assert "SECRET" not in " ".join(result.notes)


@pytest.mark.db
@pytest.mark.parametrize(
    "error", [status_error(401), status_error(403), status_error(404), KeyError("stage")]
)
async def test_a_configuration_error_fails_the_step(
    repo: Repo, steps: dict[str, Any], error: Exception
) -> None:
    steps["fail"]["facts"] = error
    result = await flow.process_new(repo, llm=FakeLLM({}), now=NOW)
    assert result.exit_code == 1 and "configuration error" in result.notes[0]
    assert "SECRET" not in " ".join(result.notes)
    assert [c[0] for c in steps["calls"]] == ["facts"]


@pytest.mark.db
async def test_unapplied_migrations_stop_the_step(
    repo: Repo, steps: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    async def pending() -> list[str]:
        return ["006_next"]

    monkeypatch.setattr(repo, "pending_migrations", pending)
    result = await flow.process_new(repo, llm=FakeLLM({}), now=NOW)
    assert result.exit_code == 2 and "scripts.migrate" in result.notes[0]
    assert steps["calls"] == []


@pytest.mark.db
async def test_reads_three_days_once_facts_exist_and_caps_the_items_per_run(
    repo: Repo, steps: dict[str, Any]
) -> None:
    from aidigest.flows import intake
    from tests.test_issue_assemble import seed

    event = await seed(repo, "Acme", "Orion")
    async with repo.connection() as conn:
        await conn.execute(
            "INSERT INTO item_facts (item_id, relevant, kind, event_type, what, entities, topic, method) "
            "VALUES (%s, true, 'announcement', 'other', 'x', '{}', 'other', 'rule')",
            (event.primary_item_id,),
        )
    await flow.process_new(repo, llm=FakeLLM({}), now=NOW)
    assert all(c[1] == NOW - timedelta(days=3) for c in steps["calls"])
    assert steps["limits"]["facts"] == intake.MAX_ITEMS_PER_RUN == 400


@pytest.mark.db
async def test_stops_when_half_the_daily_budget_is_spent(repo: Repo, steps: dict[str, Any]) -> None:
    from aidigest.llm.ledger import LLMCall, MemoryLedger, get_ledger, set_ledger

    previous = get_ledger()
    ledger = MemoryLedger()
    set_ledger(ledger)
    try:
        await ledger.record(LLMCall(at=datetime.now(UTC), model="m", cost_usd=4.0))
        result = await flow.process_new(repo, llm=FakeLLM({}), budget_usd=8.0)
        assert result.exit_code == 0 and steps["calls"] == []
        assert "daily digest" in result.notes[0]
        under = await flow.process_new(repo, llm=FakeLLM({}), budget_usd=9.0)
        assert [c[0] for c in steps["calls"]] == ["facts", "assign"] and under.notes == []
    finally:
        set_ledger(previous)


@pytest.mark.db
async def test_says_how_many_items_are_still_unread(repo: Repo, steps: dict[str, Any]) -> None:
    from aidigest.models import Family, Item

    now = datetime.now(UTC)
    await repo.upsert_items(
        [
            Item(
                id=f"u{n}",
                source="rss:x",
                family=Family.INDUSTRY,
                url=f"https://x.example/{n}",
                title=f"Unread {n}",
                published_at=now,
            )
            for n in range(3)
        ]
    )
    result = await flow.process_new(repo, llm=FakeLLM({}), now=now + timedelta(hours=1))
    assert result.exit_code == 0 and any("3 items are still unread" in n for n in result.notes)


def test_nothing_runs_when_the_pipeline_is_the_current_one(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import asyncio
    from types import SimpleNamespace

    async def never(*_: Any, **__: Any) -> Any:
        raise AssertionError("must not touch the database or the model")

    monkeypatch.setattr(script, "get_settings", lambda: SimpleNamespace(daily_pipeline="legacy"))
    monkeypatch.setattr(script, "get_repo", never)
    monkeypatch.setattr(script, "get_llm", never)
    assert script.enabled() is False
    assert asyncio.run(script._main()) == 0
    assert "not `events`" in capsys.readouterr().out

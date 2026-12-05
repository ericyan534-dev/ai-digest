"""Call ledger: memory and database implementations, run scope, daily budget."""

from __future__ import annotations

from collections.abc import Iterator
from datetime import UTC, datetime, timedelta

import pytest
from pydantic import ValidationError

from aidigest.config import Settings
from aidigest.llm.factory import get_llm
from aidigest.llm.ledger import (
    BudgetExceeded,
    DbLedger,
    LLMCall,
    MemoryLedger,
    check_budget,
    get_ledger,
    run_scope,
    set_ledger,
)

NOW = datetime.now(UTC).replace(hour=12, minute=0, second=0, microsecond=0)
TODAY = NOW.replace(hour=0)


def _call(cost: float, at: datetime = NOW) -> LLMCall:
    return LLMCall(at=at, stage="item_extract", model="gemini-4-hydrogen", cost_usd=cost)


@pytest.fixture(autouse=True)
def _restore_ledger() -> Iterator[None]:
    previous = get_ledger()
    yield
    set_ledger(previous)


async def test_memory_ledger_sums_only_since() -> None:
    led = MemoryLedger()
    await led.record(_call(1.0, TODAY + timedelta(hours=1)))
    await led.record(_call(0.25, NOW))
    await led.record(_call(0.5, NOW + timedelta(minutes=1)))
    assert await led.spent_since(NOW) == pytest.approx(0.75)


async def test_run_scope_tags_calls() -> None:
    led = MemoryLedger()
    with run_scope("r7"):
        await led.record(_call(0.1))
    await led.record(_call(0.1))
    assert [c.run_id for c in led.calls] == ["r7", ""]


async def test_check_budget_counts_only_the_current_utc_day() -> None:
    led = MemoryLedger()
    set_ledger(led)
    await led.record(_call(50.0, TODAY - timedelta(minutes=1)))
    assert led.calls == []  # yesterday's spend is dropped on record
    await led.record(_call(3.0))
    assert await check_budget(limit_usd=8.0, now=NOW) == pytest.approx(5.0)
    await led.record(_call(5.0))
    with pytest.raises(BudgetExceeded):
        await check_budget(limit_usd=8.0, now=NOW)


def test_bad_ledger_or_thinking_setting_fails_at_startup() -> None:
    with pytest.raises(ValidationError):
        Settings(AIDIGEST_LLM_LEDGER="dB")  # type: ignore[call-arg]
    with pytest.raises(ValidationError):
        Settings(GEMINI_DEFAULT_THINKING="extreme")  # type: ignore[call-arg]


def test_factory_switches_to_the_db_ledger() -> None:
    set_ledger(MemoryLedger())
    get_llm(Settings(AIDIGEST_LLM_MOCK=True, AIDIGEST_LLM_LEDGER="memory"))  # type: ignore[call-arg]
    assert isinstance(get_ledger(), MemoryLedger)
    get_llm(Settings(AIDIGEST_LLM_MOCK=True, AIDIGEST_LLM_LEDGER="db"))  # type: ignore[call-arg]
    assert isinstance(get_ledger(), DbLedger)
    first = get_ledger()
    get_llm(Settings(AIDIGEST_LLM_MOCK=True, AIDIGEST_LLM_LEDGER="db"))  # type: ignore[call-arg]
    assert get_ledger() is first


@pytest.mark.db
async def test_db_ledger_round_trip(repo) -> None:  # type: ignore[no-untyped-def]
    led = DbLedger(repo)
    with run_scope("r1"):
        await led.record(_call(0.5))
        await led.record(_call(0.25))
    assert await led.spent_since(NOW - timedelta(hours=1)) == pytest.approx(0.75)
    assert await led.spent_since(NOW + timedelta(hours=1)) == 0.0
    async with repo.connection() as conn:
        cur = await conn.execute("SELECT run_id, stage, ok FROM llm_calls")
        rows = await cur.fetchall()
    assert rows == [("r1", "item_extract", True)] * 2


async def test_memory_ledger_spent_in_run() -> None:
    from datetime import UTC, datetime

    from aidigest.llm.ledger import LLMCall, MemoryLedger, run_scope

    ledger = MemoryLedger()
    with run_scope("run-a"):
        await ledger.record(LLMCall(at=datetime.now(UTC), model="m", cost_usd=0.25))
        await ledger.record(LLMCall(at=datetime.now(UTC), model="m", cost_usd=0.5))
    with run_scope("run-b"):
        await ledger.record(LLMCall(at=datetime.now(UTC), model="m", cost_usd=1.0))
    assert await ledger.spent_in_run("run-a") == 0.75
    assert await ledger.spent_in_run("none") == 0.0

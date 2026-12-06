"""Record of every LLM call (tokens, cost, timing) and the daily spending guard."""

from __future__ import annotations

import contextvars
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Protocol

from pydantic import BaseModel

from aidigest.config import get_settings

if TYPE_CHECKING:
    from aidigest.db.repo import Repo

_run_id: contextvars.ContextVar[str] = contextvars.ContextVar("llm_run_id", default="")


class LLMCall(BaseModel):
    at: datetime
    run_id: str = ""
    stage: str = ""
    model: str
    thinking: str = ""
    prompt_tokens: int = 0
    output_tokens: int = 0
    thought_tokens: int = 0
    cost_usd: float = 0.0
    duration_ms: int = 0
    truncated: bool = False
    ok: bool = True


class BudgetExceeded(RuntimeError):
    """The day's LLM spending limit is used up."""


class CallLedger(Protocol):
    async def record(self, call: LLMCall) -> None: ...

    async def spent_since(self, since: datetime) -> float: ...

    async def spent_in_run(self, run_id: str) -> float: ...


@contextmanager
def run_scope(run_id: str) -> Iterator[None]:
    """Tag every call recorded inside the block with ``run_id``."""
    token = _run_id.set(run_id)
    try:
        yield
    finally:
        _run_id.reset(token)


def current_run_id() -> str:
    """The run id set by the enclosing ``run_scope``, or "" outside one."""
    return _run_id.get()


def _tagged(call: LLMCall) -> LLMCall:
    if call.run_id:
        return call
    return call.model_copy(update={"run_id": _run_id.get()})


class MemoryLedger:
    def __init__(self) -> None:
        self.calls: list[LLMCall] = []

    async def record(self, call: LLMCall) -> None:
        self.calls.append(_tagged(call))
        # Only the current UTC day matters to the budget check; keep the list bounded.
        day_start = datetime.now(UTC).replace(hour=0, minute=0, second=0, microsecond=0)
        self.calls = [c for c in self.calls if c.at >= day_start]

    async def spent_since(self, since: datetime) -> float:
        return sum(c.cost_usd for c in self.calls if c.at >= since)

    async def spent_in_run(self, run_id: str) -> float:
        return sum(c.cost_usd for c in self.calls if c.run_id == run_id)


class DbLedger:
    """Ledger backed by the ``llm_calls`` table."""

    def __init__(self, repo: Repo | None = None) -> None:
        self._repo = repo

    async def _get_repo(self) -> Repo:
        if self._repo is None:
            from aidigest.db.repo import get_repo

            self._repo = await get_repo()
        return self._repo

    async def record(self, call: LLMCall) -> None:
        c = _tagged(call)
        repo = await self._get_repo()
        async with repo.connection() as conn:
            await conn.execute(
                "INSERT INTO llm_calls (at, run_id, stage, model, thinking, prompt_tokens, "
                "output_tokens, thought_tokens, cost_usd, duration_ms, truncated, ok) "
                "VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)",
                (
                    c.at, c.run_id, c.stage, c.model, c.thinking, c.prompt_tokens,
                    c.output_tokens, c.thought_tokens, c.cost_usd, c.duration_ms,
                    c.truncated, c.ok,
                ),
            )  # fmt: skip

    async def spent_since(self, since: datetime) -> float:
        repo = await self._get_repo()
        async with repo.connection() as conn:
            cur = await conn.execute(
                "SELECT COALESCE(SUM(cost_usd), 0) FROM llm_calls WHERE at >= %s", (since,)
            )
            row = await cur.fetchone()
        return float(row[0]) if row else 0.0

    async def spent_in_run(self, run_id: str) -> float:
        repo = await self._get_repo()
        async with repo.connection() as conn:
            cur = await conn.execute(
                "SELECT COALESCE(SUM(cost_usd), 0) FROM llm_calls WHERE run_id = %s", (run_id,)
            )
            row = await cur.fetchone()
        return float(row[0]) if row else 0.0


_ledger: CallLedger = MemoryLedger()


def get_ledger() -> CallLedger:
    return _ledger


def set_ledger(ledger: CallLedger) -> None:
    global _ledger
    _ledger = ledger


def use_database_ledger() -> None:
    """Record model calls in the database, so the daily budget holds across runs.

    The ledger defaults to memory, which starts every run with a fresh budget. A mocked model
    (tests, offline runs) keeps the memory ledger.
    """
    if get_settings().llm_mock or isinstance(get_ledger(), DbLedger):
        return
    set_ledger(DbLedger())


async def check_budget(*, limit_usd: float | None = None, now: datetime | None = None) -> float:
    """Dollars left in the current UTC day; raises ``BudgetExceeded`` when none.

    A soft cap: the check and the later ``record`` are not atomic, so concurrent calls
    can each pass the check and together overshoot the limit.
    """
    limit = get_settings().daily_budget_usd if limit_usd is None else limit_usd
    moment = now or datetime.now(UTC)
    day_start = moment.astimezone(UTC).replace(hour=0, minute=0, second=0, microsecond=0)
    remaining = limit - await get_ledger().spent_since(day_start)
    if remaining <= 0:
        raise BudgetExceeded(
            f"daily LLM budget of ${limit:.2f} is used up (UTC day starting {day_start:%Y-%m-%d})"
        )
    return remaining

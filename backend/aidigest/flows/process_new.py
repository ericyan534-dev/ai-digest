"""Read and group newly ingested items, so events are current when the daily job runs.

Runs after ingest and enrichment. A model outage or a spent budget is logged and the step
ends cleanly (ingest already succeeded; the next run picks the items up). A configuration
error, such as a rejected key, is a failure and says so.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any

import httpx

from aidigest.config import get_settings
from aidigest.db.repo import Repo
from aidigest.events.assign import assign_pending
from aidigest.events.facts import extract_pending
from aidigest.flows import intake
from aidigest.llm.base import LLMClient
from aidigest.llm.errors import is_transient
from aidigest.llm.ledger import BudgetExceeded

log = logging.getLogger("aidigest.process_new")

EXIT_OK = 0
EXIT_FAILED = 1
EXIT_MIGRATIONS = 2


@dataclass
class ProcessNewResult:
    exit_code: int = EXIT_OK
    counts: dict[str, dict[str, int]] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)


def _label(exc: BaseException) -> str:
    """The failure's type and HTTP status, never its text (which can carry a URL)."""
    if isinstance(exc, httpx.HTTPStatusError):
        return f"{type(exc).__name__} HTTP {exc.response.status_code}"
    return type(exc).__name__


async def process_new(
    repo: Repo,
    *,
    llm: LLMClient,
    now: datetime | None = None,
    budget_usd: float | None = None,
) -> ProcessNewResult:
    """Facts, then assignment, for recent items that lack them.

    Reads at most `intake.MAX_ITEMS_PER_RUN` items, looks back two days on a database with no
    facts yet and three otherwise, and stops once the day's spend reaches half the daily budget,
    so the daily digest keeps the rest. What is left is picked up by the next run.
    """
    result = ProcessNewResult()
    pending = await repo.pending_migrations()
    if pending:
        result.exit_code = EXIT_MIGRATIONS
        result.notes.append(
            f"migrations not applied: {', '.join(pending)}; run `python -m scripts.migrate`"
        )
        return result
    moment = now or datetime.now(UTC)
    # The daily job reads and groups too; whoever holds the lock does the work. This step
    # only asks once and leaves the items for the next run when the lock is taken.
    async with intake.intake_lock(repo) as locked:
        if not locked:
            result.notes.append("another run is reading and grouping items; left for the next run")
            return result
        return await _process_locked(repo, llm, moment, budget_usd, result)


async def _process_locked(
    repo: Repo,
    llm: LLMClient,
    moment: datetime,
    budget_usd: float | None,
    result: ProcessNewResult,
) -> ProcessNewResult:
    since = moment - timedelta(days=await intake.lookback_days(repo))
    budget = get_settings().daily_budget_usd if budget_usd is None else budget_usd
    steps: list[tuple[str, Any]] = [("facts", extract_pending), ("assign", assign_pending)]
    for name, step in steps:
        spent = await intake.spent_today(moment)
        if spent >= intake.INTAKE_BUDGET_SHARE * budget:
            result.notes.append(
                f"{name}: ${spent:.2f} of the ${budget:.2f} daily budget is spent; "
                "the rest is left for the daily digest"
            )
            return result
        try:
            kwargs = {"limit": intake.MAX_ITEMS_PER_RUN} if name == "facts" else {}
            result.counts[name] = dict(await step(repo, llm=llm, since=since, **kwargs))
        except BudgetExceeded:
            result.notes.append(f"{name}: the daily budget is used up; left for the next run")
            log.warning("process_new: %s stopped, budget used up", name)
            return result
        except (httpx.HTTPError, KeyError) as exc:
            if is_transient(exc):
                result.notes.append(
                    f"{name}: the model is unavailable ({_label(exc)}); left for the next run"
                )
                log.warning("process_new: %s stopped, model unavailable: %s", name, _label(exc))
                return result
            result.exit_code = EXIT_FAILED
            result.notes.append(f"{name}: configuration error ({_label(exc)})")
            log.error("process_new: %s failed with a configuration error: %s", name, _label(exc))
            return result
    unread = await intake.unread_items(repo, since)
    if unread:
        result.notes.append(f"{unread} items are still unread; the next run continues")
    return result

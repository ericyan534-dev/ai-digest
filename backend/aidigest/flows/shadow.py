"""Run the new pipeline for one day and write what it produces as files.

Stages run in order inside a call-ledger run scope and an error collector, so each reports
its own spend and the failures adapters note without raising. A stage that raises is
recorded and the stages that depend on it are skipped; the function never raises.
Nothing is sent from here.
"""

from __future__ import annotations

import json
import time as clock
from collections import Counter
from collections.abc import Awaitable, Callable
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any
from uuid import uuid4

import httpx
from pydantic import BaseModel, ConfigDict, Field

from aidigest.events.assign import assign_pending
from aidigest.events.consolidate import consolidate
from aidigest.events.facts import extract_pending
from aidigest.flows import intake
from aidigest.ingest._health import collecting
from aidigest.issue import assemble
from aidigest.issue.document import IssueDocument, all_items
from aidigest.llm.base import LLMClient
from aidigest.llm.errors import is_transient
from aidigest.llm.ledger import BudgetExceeded, get_ledger, run_scope
from aidigest.ranking import memory
from aidigest.ranking.models import RankedDay
from aidigest.ranking.select import rank_and_save
from aidigest.render import email, export, telegram
from aidigest.render import text as email_text

if TYPE_CHECKING:
    from aidigest.db.repo import Repo

STAGES = ("facts", "assign", "consolidate", "rank", "write", "render")
SKIPPABLE = ("facts", "assign", "consolidate", "rank")
UPSTREAM = ("facts", "assign", "consolidate")
CUTOFF = time(15, 0, tzinfo=UTC)
MAX_ERROR_CHARS = 300


class StageResult(BaseModel):
    name: str
    ok: bool
    detail: dict[str, Any] = Field(default_factory=dict)
    seconds: float = 0.0
    cost_usd: float = 0.0


class ShadowResult(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    issue_id: str
    stages: list[StageResult]
    out_dir: Path | None = None
    document: IssueDocument | None = None
    summary_error: str | None = None


def _message(exc: BaseException) -> str:
    return f"{type(exc).__name__}: {exc}"[:MAX_ERROR_CHARS]


class StageRunner:
    """The state of one shadow run: results so far and what has gone wrong."""

    def __init__(self, repo: Repo, issue_id: str) -> None:
        self.repo = repo
        self.issue_id = issue_id
        self.stages: list[StageResult] = []
        self.halted: str | None = None  # why the model stages stopped, once they have
        self.document: IssueDocument | None = None
        self.ranked: RankedDay | None = None

    def failed(self, *names: str) -> list[str]:
        return [s.name for s in self.stages if s.name in names and not s.ok]

    def skip(self, name: str, reason: str) -> None:
        self.stages.append(StageResult(name=name, ok=False, detail={"skipped": reason}))

    async def run(self, name: str, work: Callable[[], Awaitable[dict[str, Any]]]) -> None:
        run_id = f"shadow-{self.issue_id}-{name}-{uuid4().hex[:6]}"
        started = clock.perf_counter()
        ok, detail = True, {}
        with run_scope(run_id), collecting() as errors:
            try:
                detail = await work()
            except BudgetExceeded as exc:
                ok, detail = False, {"error": _message(exc), "budget_exceeded": True}
                self.halted = "the daily budget is used up"
            except (httpx.HTTPError, KeyError) as exc:
                ok, detail = False, {"error": _message(exc)}
                if not is_transient(exc):  # a bad key, a rejected request or an unknown stage
                    detail["configuration_error"] = True
                    self.halted = (
                        f"a model call failed with a configuration error ({_message(exc)})"
                    )
            except Exception as exc:  # a stage failing is a result, not a crash
                ok, detail = False, {"error": _message(exc)}
        if errors.count:
            detail["errors"] = {"count": errors.count, "first": [errors.error]}
        try:
            cost = await get_ledger().spent_in_run(run_id)
        except Exception as exc:  # a ledger failure must not hide the stage's own result
            cost = 0.0
            detail["cost_unavailable"] = _message(exc)
        self.stages.append(
            StageResult(
                name=name,
                ok=ok,
                detail=detail,
                seconds=round(clock.perf_counter() - started, 3),
                cost_usd=cost,
            )
        )


def _counts(counts: dict[str, int]) -> dict[str, Any]:
    return {"counts": dict(counts)}


async def run_shadow(
    repo: Repo,
    *,
    llm: LLMClient,
    day: date,
    window_end: datetime | None = None,
    out_root: Path,
    since_days: int = 3,
    skip: frozenset[str] = frozenset(),
    now: datetime | None = None,
) -> ShadowResult:
    """Run facts, assign, consolidate, rank, write and render for `day`; never raises.

    `skip` names stages among facts, assign and consolidate to leave out (their results
    are already stored). The files go under `out_root/<issue id>/`. A window that would end
    after `now` (the clock, given for tests) is cut back to `now`, so a day is never ranked
    before it has finished; the rank stage records that.
    """
    issue_id = f"daily-{day.isoformat()}"
    wanted = window_end or datetime.combine(day, CUTOFF)
    current = now or datetime.now(UTC)
    end = min(wanted, current)
    clamped = end < wanted
    since = end - timedelta(days=since_days)
    run = StageRunner(repo, issue_id)
    out_dir = out_root / issue_id

    async def facts() -> dict[str, Any]:
        return _counts(await extract_pending(repo, llm=llm, since=since))

    async def assign() -> dict[str, Any]:
        return _counts(await assign_pending(repo, llm=llm, since=since))

    async def merge() -> dict[str, Any]:
        return _counts(await consolidate(repo, llm=llm, since=since))

    async def rank() -> dict[str, Any]:
        run.ranked = await rank_and_save(repo, llm=llm, issue_id=issue_id, window_end=end)
        slots = Counter(slot.placement for slot in run.ranked.slots)
        return {
            "window_end_clamped": clamped,
            "tier": run.ranked.tier,
            "slots": dict(slots),
            "degraded": list(run.ranked.degraded),
            "events_considered": run.ranked.status.get("events_considered"),
            "window_start": run.ranked.window_start.isoformat(),
            "window_end": run.ranked.window_end.isoformat(),
        }

    async def write() -> dict[str, Any]:
        doc = await assemble.build_issue(repo, llm=llm, issue_id=issue_id)
        await assemble.save_document(repo, doc)
        run.document = doc
        ranked = run.ranked or await memory.get_ranked_day(repo, issue_id)
        items = len(all_items(doc))
        return {
            "items": items,
            "dropped": max(len(ranked.slots) - items, 0) if ranked else 0,
            "degraded": list(doc.status.degraded),
            "headline": doc.headline,
        }

    async def render() -> dict[str, Any]:
        doc = run.document
        if doc is None:
            raise RuntimeError("no document to render")
        out_dir.mkdir(parents=True, exist_ok=True)
        keep = email.fitted_item_count(doc)
        files = {
            "email.html": email.render_email_html(
                doc, site_url=None, feedback_base=None, unsubscribe_url=None
            ),
            "email.txt": email_text.render_email_text(doc, site_url=None, max_items=keep),
            "telegram.md": telegram.render_markdown(doc, site_url=None),
            "issue.json": export.issue_json(doc),
        }
        for name, body in files.items():
            (out_dir / name).write_text(body, encoding="utf-8")
        return {"files": sorted(files), "empty": not all_items(doc)}

    model_stages: list[tuple[str, Callable[[], Awaitable[dict[str, Any]]]]] = [
        ("facts", facts),
        ("assign", assign),
        ("consolidate", merge),
    ]
    # Reading and grouping share one lock with the scheduled jobs, so a shadow run never reads
    # or groups the same items at the same time as they do.
    async with intake.intake_lock(repo, wait_seconds=intake.LOCK_WAIT_SECONDS) as locked:
        for name, work in model_stages:
            if name in skip:
                note = "left out of this run; the stored results are used"
                run.stages.append(StageResult(name=name, ok=True, detail={"skipped": note}))
            elif not locked:
                run.skip(name, "another run holds the reading lock")
            elif run.halted:
                run.skip(name, run.halted)
            else:
                await run.run(name, work)

    blocked = run.failed(*UPSTREAM)
    if "rank" in skip:
        run.ranked = await memory.get_ranked_day(repo, issue_id)
        note = "left out of this run; the stored ranked day is used"
        if run.ranked is None:
            note += f" (none is stored for {issue_id})"
        run.stages.append(StageResult(name="rank", ok=True, detail={"skipped": note}))
    elif run.halted:
        run.skip("rank", run.halted)
    elif blocked:
        run.skip("rank", f"{', '.join(blocked)} failed")
    else:
        await run.run("rank", rank)

    if run.halted:
        run.skip("write", run.halted)
    elif run.failed("rank"):
        run.skip("write", "rank failed")
    elif not any(s.name == "rank" and s.ok for s in run.stages):
        run.skip("write", "rank did not run")
    else:
        await run.run("write", write)

    if run.failed("write") or not any(s.name == "write" and s.ok for s in run.stages):
        run.skip("render", "write did not finish")
    else:
        await run.run("render", render)

    result = ShadowResult(issue_id=issue_id, stages=run.stages, document=run.document)
    result.out_dir = out_dir
    summary = {
        "issue_id": issue_id,
        "day": day.isoformat(),
        "window_end": end.isoformat(),
        "skipped_stages": sorted(skip),
        "stages": [s.model_dump(mode="json") for s in result.stages],
        "total_cost_usd": sum(s.cost_usd for s in result.stages),
        "ok": all(s.ok for s in result.stages),
    }
    try:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "summary.json").write_text(
            json.dumps(summary, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
    except OSError as exc:
        result.summary_error = _message(exc)
    return result


__all__ = ["SKIPPABLE", "STAGES", "ShadowResult", "StageResult", "run_shadow"]

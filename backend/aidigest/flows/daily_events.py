"""The daily digest from the event pipeline: read, group, rank, write, publish, deliver.

Runs under the same claim and catch-up rule as the current daily job. A published edition is
never rewritten: when the day's `digests` row exists, nothing is saved over it. If a stage
fails, or the written issue has nothing in it, the current pipeline produces the day instead,
provided this flow has not already saved the day's row. Nothing is sent unless asked.
"""

from __future__ import annotations

import logging
from collections import Counter
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any

import httpx

from aidigest.config import get_settings
from aidigest.db.repo import Repo, get_repo
from aidigest.deliver.email_resend import send_email
from aidigest.deliver.telegram_issue import send_issue
from aidigest.deliver.wiki_export import export_daily as wiki_export_daily
from aidigest.events.assign import assign_pending
from aidigest.events.facts import extract_pending
from aidigest.flows import intake
from aidigest.flows.pipeline import (
    _CLAIM_TTL,
    _delivery_matches,
    _today_iso,
    _warn_if_claim_in_flight,
    run_daily,
    run_daily_if_missing,
    run_process,
)
from aidigest.flows.shadow import StageResult, StageRunner
from aidigest.issue import assemble
from aidigest.issue.document import IssueDocument, all_items
from aidigest.issue.legacy import to_daily_digest
from aidigest.llm.base import LLMClient
from aidigest.llm.factory import get_llm
from aidigest.llm.ledger import (
    BudgetExceeded,
    MemoryLedger,
    check_budget,
    get_ledger,
    set_ledger,
    use_database_ledger,
)
from aidigest.llm.staged import staged
from aidigest.models import DailyDigest, DigestKind
from aidigest.ranking.select import rank_and_save
from aidigest.render import common, email
from aidigest.render import text as email_text

log = logging.getLogger("aidigest.daily_events")

# The window never starts more than this far before the run, whatever the issue memory says.
MAX_WINDOW_HOURS = 36
# Fall back to the current pipeline when a model outage left more than this share of the items
# that facts or assignment had to process unread or unplaced.
MAX_SKIPPED_SHARE = 0.20
# Ranking steps whose fallback means the order is not the editor's: such a day is not published.
BLOCKING_DEGRADED = frozenset({"rank_list", "checklist"})
# The legacy story-building step runs only when at least this much of the day's budget is left.
STORIES_MIN_BUDGET_USD = 1.0


class MigrationsPending(RuntimeError):
    """The numbered migrations this flow needs have not all been applied."""


class PastDateRefused(ValueError):
    """The event pipeline ranks the news of now; it will not publish it under another date."""


@dataclass
class Senders:
    """The delivery channels; replaced in tests."""

    email: Callable[..., Awaitable[bool]] = send_email
    telegram: Callable[[IssueDocument], Awaitable[bool]] = send_issue


@dataclass
class DailyEventsResult:
    """What one run of the flow did.

    `path` is `events` when the event pipeline saved the day, `legacy` when the current
    pipeline did (see `fallback_reason`), and `skipped` when nothing needed doing.
    """

    path: str
    date: str
    digest: DailyDigest | None = None
    stages: list[StageResult] = field(default_factory=list)
    fallback_reason: str | None = None
    skipped_reason: str | None = None
    delivered: bool | None = None
    delivery_error: str | None = None

    @property
    def ok(self) -> bool:
        return self.delivery_error is None and self.delivered is not False


def _safe_error(exc: BaseException) -> str:
    """The failure's type, and the HTTP status when there is one: never its text or URL."""
    if isinstance(exc, httpx.HTTPStatusError):
        return f"{type(exc).__name__} HTTP {exc.response.status_code}"
    return type(exc).__name__


async def _require_migrations(repo: Repo) -> None:
    pending = await repo.pending_migrations()
    if pending:
        raise MigrationsPending(
            f"database migrations not applied: {', '.join(pending)}. "
            "Run `python -m scripts.migrate` first."
        )


async def _next_number(repo: Repo, date: str) -> int:
    """The issue number: published daily digests dated before `date`, plus one."""
    async with repo.connection() as conn:
        cur = await conn.execute(
            "SELECT count(*) FROM digests WHERE kind = 'daily' AND date < %s::date", (date,)
        )
        row = await cur.fetchone()
    return (int(row[0]) if row else 0) + 1


async def _mark_published(repo: Repo, doc: IssueDocument, when: datetime) -> IssueDocument:
    published = doc.model_copy(update={"published_at": when})
    await assemble.save_document(repo, published)
    async with repo.connection() as conn:
        await conn.execute("UPDATE issues SET published_at = %s WHERE id = %s", (when, doc.id))
    return published


async def _deliver(
    repo: Repo, doc: IssueDocument, digest: DailyDigest, senders: Senders
) -> tuple[bool, str | None]:
    """Send the issue and record the outcome the way the current job does."""
    settings = get_settings()
    errors: list[str] = []
    emailed = telegrammed = False
    try:
        emailed = await senders.email(
            subject=common.subject(doc),
            html=email.render_email_html(doc),
            text=email_text.render_email_text(doc, max_items=email.fitted_item_count(doc)),
        )
    except Exception as exc:  # a failed channel is reported, never allowed to hide the other
        errors.append(f"email: {_safe_error(exc)}")
    try:
        telegrammed = await senders.telegram(doc)
    except Exception as exc:
        errors.append(f"telegram: {_safe_error(exc)}")
    configured = settings.email_enabled or settings.telegram_enabled
    delivered = emailed or telegrammed or not configured
    await repo.record_delivery(
        DigestKind.DAILY, digest.date, email=emailed, telegram=telegrammed, delivered=delivered
    )
    if settings.wiki_dir:
        try:
            wiki_export_daily(digest, wiki_dir=settings.wiki_dir)
        except Exception as exc:
            errors.append(f"wiki: {_safe_error(exc)}")
    return delivered, "; ".join(errors) or None


class _CurrentPipelineLedger:
    """Runs the current pipeline as it runs on its own: in-memory ledger, a fresh allowance.

    The event pipeline keeps its spend in the database against the daily budget; the current
    pipeline never was under that cap, and a day that ran out of budget must still get a digest.
    """

    def __enter__(self) -> None:
        self._previous = get_ledger()
        set_ledger(MemoryLedger())

    def __exit__(self, *_: object) -> None:
        set_ledger(self._previous)


async def _legacy(date: str, deliver: bool) -> DailyDigest:
    """The current daily flow, called exactly as the script calls it. The claim is held."""
    with _CurrentPipelineLedger():
        return await run_daily(date=date, deliver=deliver, _claim_already_acquired=True)


async def _legacy_if_missing(date: str, deliver: bool) -> DailyDigest | None:
    """The current job's catch-up, for a day whose stored digest is not from this pipeline."""
    with _CurrentPipelineLedger():
        return await run_daily_if_missing(date=date, deliver=deliver)


async def _latest_daily_digest_time(repo: Repo, exclude_id: str) -> datetime | None:
    async with repo.connection() as conn:
        cur = await conn.execute(
            "SELECT max(created_at) FROM digests WHERE kind = 'daily' AND id <> %s", (exclude_id,)
        )
        row = await cur.fetchone()
    return row[0] if row and row[0] else None


def _is_from_issue(stored: DailyDigest, document: IssueDocument | None, issue_id: str) -> bool:
    """Whether the stored digest was built from this stored issue document.

    The link is the issue id in the row's `eval_scores` (`event_issue`) and the same events.
    """
    if document is None or stored.eval_scores.get("event_issue") != issue_id:
        return False
    return stored.story_ids == [item.event_id for item in all_items(document)]


async def run_daily_events(
    *,
    date: str | None = None,
    deliver: bool = False,
    if_missing: bool = False,
    repo: Repo | None = None,
    llm: LLMClient | None = None,
    now: datetime | None = None,
    senders: Senders | None = None,
    fallback: Callable[[str, bool], Awaitable[DailyDigest]] = _legacy,
    fallback_if_missing: Callable[[str, bool], Awaitable[DailyDigest | None]] = _legacy_if_missing,
    keep_stories: bool | None = None,
    allow_past: bool = False,
) -> DailyEventsResult:
    """Produce the day's digest with the event pipeline, falling back to the current one.

    Raises `PastDateRefused` for a date other than today (unless `allow_past`) and
    `MigrationsPending` when the database is behind. Budget and configuration errors from the
    model stop the model stages; the flow then falls back. The current pipeline is never held
    to the event pipeline's budget.
    """
    day = date or _today_iso()
    today = {(now or datetime.now(UTC)).date().isoformat(), _today_iso()}
    if day not in today and not allow_past:
        raise PastDateRefused(
            f"the event pipeline ranks the news of now and will not publish it as {day}; "
            f"today is {' / '.join(sorted(today))}"
        )
    digest_id = f"daily-{day}"
    repo = repo or await get_repo()
    llm = llm or get_llm()
    senders = senders or Senders()
    settings = get_settings()
    keep = settings.daily_keep_stories if keep_stories is None else keep_stories
    await _require_migrations(repo)
    use_database_ledger()  # only the event path keeps its spend in the database

    stored = await repo.get_digest(digest_id)
    if stored is not None:
        shipped = not deliver or await _delivery_matches(repo, DigestKind.DAILY, day)
        document = await assemble.load_document(repo, digest_id)
        ours = isinstance(stored, DailyDigest) and _is_from_issue(stored, document, digest_id)
        if shipped:
            log.info("daily events: skip date=%s reason=already_shipped", day)
            return DailyEventsResult(
                path="skipped",
                date=day,
                digest=stored if isinstance(stored, DailyDigest) else None,
                skipped_reason="already shipped",
            )
        if not ours:
            if not if_missing:
                reason = "a published digest exists and is never rewritten"
                return DailyEventsResult(path="skipped", date=day, skipped_reason=reason)
            # Not built from a stored issue: the current job's catch-up, unchanged.
            digest = await fallback_if_missing(day, deliver)
            if digest is None:
                return DailyEventsResult(
                    path="skipped", date=day, skipped_reason="already shipped or a run is in flight"
                )
            return DailyEventsResult(path="legacy", date=day, digest=digest)
        assert document is not None and isinstance(stored, DailyDigest)
        # Saved from this issue but never delivered: send what was saved, not a new edition.
        if if_missing and not await repo.try_claim_digest_run(
            DigestKind.DAILY, day, ttl=_CLAIM_TTL
        ):
            return DailyEventsResult(path="skipped", date=day, skipped_reason="a run is in flight")
        delivered, error = await _deliver(repo, document, stored, senders)
        if delivered:
            await _mark_published(repo, document, now or datetime.now(UTC))
        return DailyEventsResult(
            path="events", date=day, digest=stored, delivered=delivered, delivery_error=error
        )

    if if_missing:
        if not await repo.try_claim_digest_run(DigestKind.DAILY, day, ttl=_CLAIM_TTL):
            log.info("daily events: skip date=%s reason=in_flight", day)
            return DailyEventsResult(path="skipped", date=day, skipped_reason="a run is in flight")
    else:
        await _warn_if_claim_in_flight(repo, DigestKind.DAILY, day)
        await repo.claim_digest_run(DigestKind.DAILY, day)

    started = now or datetime.now(UTC)
    since = started - timedelta(days=await intake.lookback_days(repo))
    floor = max(
        await _latest_daily_digest_time(repo, digest_id)
        or started - timedelta(hours=MAX_WINDOW_HOURS),
        started - timedelta(hours=MAX_WINDOW_HOURS),
    )
    run = StageRunner(repo, digest_id)
    state: dict[str, Any] = {"notes": []}

    async def facts() -> dict[str, Any]:
        counts = dict(
            await extract_pending(repo, llm=llm, since=since, limit=intake.MAX_ITEMS_PER_RUN)
        )
        unread = await intake.unread_items(repo, since)
        in_window = await intake.unread_items(repo, floor, started)
        read = sum(counts.get(key, 0) for key in ("rule", "llm", "failed", "gave_up"))
        # Unread items of the window itself, and those a model outage left unread, are both
        # items the issue lacks; they never reach a later issue, whose window starts after them.
        skipped = max(in_window, counts.get("transient", 0))
        state["facts_skip"] = (skipped, read + skipped)
        if unread:
            state["notes"].append(f"facts_backlog:{unread}")
        return {"counts": counts, "unread": unread, "unread_in_window": in_window}

    async def assign() -> dict[str, Any]:
        counts = dict(await assign_pending(repo, llm=llm, since=since))
        unplaced = counts.get("unassigned", 0)
        state["assign_skip"] = (unplaced, sum(counts.values()))
        if unplaced:
            state["notes"].append(f"assign_unplaced:{unplaced}")
        return {"counts": counts}

    async def rank() -> dict[str, Any]:
        ranked = await rank_and_save(
            repo, llm=llm, issue_id=digest_id, window_end=started, window_start_floor=floor
        )
        state["ranked"] = ranked
        return {
            "tier": ranked.tier,
            "slots": dict(Counter(slot.placement for slot in ranked.slots)),
            "degraded": list(ranked.degraded),
            "window_start": ranked.window_start.isoformat(),
        }

    async def write() -> dict[str, Any]:
        doc = await assemble.build_issue(repo, llm=llm, issue_id=digest_id)
        status = doc.status.model_copy(update={"degraded": [*doc.status.degraded, *state["notes"]]})
        doc = doc.model_copy(update={"number": await _next_number(repo, day), "status": status})
        state["doc"] = doc
        if all_items(doc):  # a document with nothing in it is never stored
            await assemble.save_document(repo, doc)
        return {"items": len(all_items(doc)), "degraded": list(doc.status.degraded)}

    # Facts and assignment share one lock with the ingest-time step, so the two never read or
    # group the same items at once; waiting is bounded, and failing to get it falls back.
    async with intake.intake_lock(repo, wait_seconds=intake.LOCK_WAIT_SECONDS) as locked:
        for name, work in (("facts", facts), ("assign", assign)):
            if not locked:
                run.skip(name, "another run holds the reading lock")
            elif run.halted:
                run.skip(name, run.halted)
            else:
                await run.run(name, work)
    for name, work in (("rank", rank), ("write", write)):
        blocked = run.failed("facts", "assign", "rank")
        if run.halted:
            run.skip(name, run.halted)
        elif blocked:
            run.skip(name, f"{', '.join(blocked)} failed")
        else:
            await run.run(name, work)

    result = DailyEventsResult(path="events", date=day, stages=run.stages)
    doc: IssueDocument | None = state.get("doc")
    failed = [s.name for s in run.stages if not s.ok]
    unpublishable = _unpublishable(failed, doc, state)
    if unpublishable is not None:
        return await _fall_back(repo, result, day, deliver, fallback, unpublishable)
    assert doc is not None

    digest = to_daily_digest(doc).model_copy(update={"eval_scores": {"event_issue": doc.id}})
    if not await repo.save_daily_if_absent(digest):
        result.path, result.skipped_reason = "skipped", "a digest for the day appeared meanwhile"
        return result
    result.digest = digest

    if deliver:
        result.delivered, result.delivery_error = await _deliver(repo, doc, digest, senders)
        if result.delivered:
            await _mark_published(repo, doc, datetime.now(UTC))
    if keep:
        await _keep_stories(run, result, llm, settings.daily_budget_usd)
    return result


def _unpublishable(
    failed: list[str], doc: IssueDocument | None, state: dict[str, Any]
) -> str | None:
    """Why the day must not be published from the event pipeline, or None when it may."""
    if failed:
        return f"{', '.join(failed)} failed"
    if doc is None or not all_items(doc):
        return "the issue has no items"
    for stage in ("facts", "assign"):
        skipped, due = state.get(f"{stage}_skip", (0, 0))
        # With only a few items due, one skipped item is recorded but is not a reason to fall back.
        if due >= intake.MIN_ITEMS_FOR_SKIP_RULE and skipped / due > MAX_SKIPPED_SHARE:
            return f"{stage} left {skipped / due:.0%} of its items unread or unplaced"
    ranked = state.get("ranked")
    blocking = sorted(BLOCKING_DEGRADED.intersection(ranked.degraded if ranked else []))
    if blocking:
        return f"ranking fell back ({', '.join(blocking)})"
    return None


async def _keep_stories(
    run: StageRunner, result: DailyEventsResult, llm: LLMClient, budget_usd: float
) -> None:
    """Keep filling the legacy `stories` rows, which the weekly digest reads.

    Runs only with what is left of the day's budget (at least `STORIES_MIN_BUDGET_USD`). Its one
    model call is named `stories_curate` in the ledger. A failure or a budget stop here is
    logged and never changes the outcome of the day.
    """
    reason: str | None = None
    try:
        remaining = await check_budget(limit_usd=budget_usd)
        if remaining < STORIES_MIN_BUDGET_USD:
            reason = f"only ${remaining:.2f} of the daily budget is left"
    except BudgetExceeded:
        reason = "the daily budget is used up"
    except Exception as exc:  # the budget could not be read; do without
        reason = f"the budget could not be read ({_safe_error(exc)})"
    if reason is not None:
        log.warning("daily events: legacy stories skipped: %s", reason)
        run.stages.append(StageResult(name="stories", ok=True, detail={"skipped": reason}))
        result.stages = run.stages
        return

    async def stories() -> dict[str, Any]:
        return {"stories": await run_process(llm=staged(llm, "stories_curate"))}

    await run.run("stories", stories)
    if not run.stages[-1].ok:
        log.warning("daily events: legacy stories failed: %s", run.stages[-1].detail.get("error"))
    result.stages = run.stages


async def _fall_back(
    repo: Repo,
    result: DailyEventsResult,
    day: str,
    deliver: bool,
    fallback: Callable[[str, bool], Awaitable[DailyDigest]],
    reason: str,
) -> DailyEventsResult:
    if await repo.get_digest(f"daily-{day}") is not None:
        result.path, result.skipped_reason = "skipped", "a digest for the day appeared meanwhile"
        return result
    log.warning("daily events: falling back to the current pipeline: %s", reason)
    result.path, result.fallback_reason = "legacy", reason
    result.digest = await fallback(day, deliver)
    return result


__all__ = [
    "DailyEventsResult",
    "MigrationsPending",
    "PastDateRefused",
    "Senders",
    "run_daily_events",
]

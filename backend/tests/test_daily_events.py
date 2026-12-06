"""The event-based daily flow: publish, deliver, catch-up and fall back."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import Any

import httpx
import pytest

from aidigest.db.repo import Repo
from aidigest.flows import daily_events
from aidigest.flows.daily_events import MigrationsPending, Senders, run_daily_events
from aidigest.issue import assemble
from aidigest.llm.ledger import BudgetExceeded
from aidigest.models import DailyDigest, DigestKind, ImportanceTier
from aidigest.ranking import memory
from tests.events_fakes import FakeLLM
from tests.test_issue_assemble import ledger, save_day, scripts, seed  # noqa: F401

DAY = "2026-12-05"
ISSUE_ID = f"daily-{DAY}"
START = datetime(2026, 12, 5, 15, 0, tzinfo=UTC)


class Env:
    """Fakes for every model stage, sender and the legacy fallback."""

    def __init__(self, repo: Repo) -> None:
        self.repo = repo
        self.slots: list[tuple[Any, str]] = []
        self.calls: list[str] = []
        self.fail: dict[str, Exception] = {}
        self.emails: list[dict[str, Any]] = []
        self.telegrams: list[Any] = []
        self.email_result: bool | Exception = True
        self.telegram_result: bool | Exception = True
        self.fallbacks: list[tuple[str, bool]] = []
        self.catch_ups: list[tuple[str, bool]] = []
        self.processed = 0
        self.since: dict[str, datetime] = {}
        self.limits: dict[str, Any] = {}
        self.floors: list[datetime | None] = []
        self.facts_counts: dict[str, int] = {"rule": 1, "llm": 2}
        self.assign_counts: dict[str, int] = {"attach": 1}
        self.rank_degraded: list[str] = []

    async def facts(self, repo: Repo, *, llm: Any, since: datetime, **kw: Any) -> dict[str, int]:
        self.calls.append("facts")
        self.since["facts"] = since
        self.limits["facts"] = kw.get("limit")
        if "facts" in self.fail:
            raise self.fail["facts"]
        return dict(self.facts_counts)

    async def assign(self, repo: Repo, *, llm: Any, since: datetime, **_: Any) -> dict[str, int]:
        self.calls.append("assign")
        return dict(self.assign_counts)

    async def rank(
        self, repo: Repo, *, llm: Any, issue_id: str, window_end: datetime, **kw: Any
    ) -> Any:
        self.calls.append("rank")
        self.floors.append(kw.get("window_start_floor"))
        if "rank" in self.fail:
            raise self.fail["rank"]
        await save_day(repo, self.slots, issue_id=issue_id, end=window_end)
        day = await memory.get_ranked_day(repo, issue_id)
        assert day is not None
        return day.model_copy(update={"degraded": list(self.rank_degraded)})

    async def send_email(self, **kwargs: Any) -> bool:
        self.emails.append(kwargs)
        if isinstance(self.email_result, Exception):
            raise self.email_result
        return self.email_result

    async def send_telegram(self, doc: Any) -> bool:
        self.telegrams.append(doc)
        if isinstance(self.telegram_result, Exception):
            raise self.telegram_result
        return self.telegram_result

    async def fallback(self, day: str, deliver: bool) -> DailyDigest:
        self.fallbacks.append((day, deliver))
        return DailyDigest(
            id=f"daily-{day}", date=day, tldr="legacy", overall_tier=ImportanceTier.MINOR
        )

    async def fallback_if_missing(self, day: str, deliver: bool) -> DailyDigest | None:
        self.catch_ups.append((day, deliver))
        return DailyDigest(
            id=f"daily-{day}", date=day, tldr="legacy catch-up", overall_tier=ImportanceTier.MINOR
        )

    async def process(self, *, llm: Any = None) -> int:
        self.processed += 1
        return 7

    def senders(self) -> Senders:
        return Senders(email=self.send_email, telegram=self.send_telegram)


@pytest.fixture
def env(repo: Repo, monkeypatch: pytest.MonkeyPatch) -> Env:
    fakes = Env(repo)
    monkeypatch.setattr(daily_events, "extract_pending", fakes.facts)
    monkeypatch.setattr(daily_events, "assign_pending", fakes.assign)
    monkeypatch.setattr(daily_events, "rank_and_save", fakes.rank)
    monkeypatch.setattr(daily_events, "run_process", fakes.process)
    return fakes


async def run(env: Env, **kw: Any) -> daily_events.DailyEventsResult:
    kw.setdefault("deliver", False)
    return await run_daily_events(
        date=DAY,
        repo=env.repo,
        llm=FakeLLM(scripts()),
        now=START,
        senders=env.senders(),
        fallback=env.fallback,
        fallback_if_missing=env.fallback_if_missing,
        keep_stories=False,
        **kw,
    )


async def seed_day(env: Env) -> None:
    env.slots = [
        (await seed(env.repo, "Acme", "Orion"), "lead"),
        (await seed(env.repo, "Zento", "Kite"), "top"),
    ]


async def digest_rows(repo: Repo) -> list[tuple[str, str, int]]:
    async with repo.connection() as conn:
        cur = await conn.execute(
            "SELECT id, kind, jsonb_array_length(content->'sections') FROM digests ORDER BY id"
        )
        return [(r[0], r[1], r[2]) for r in await cur.fetchall()]


async def issue_row(repo: Repo) -> tuple[bool, Any]:
    async with repo.connection() as conn:
        cur = await conn.execute(
            "SELECT document IS NOT NULL, published_at FROM issues WHERE id = %s", (ISSUE_ID,)
        )
        row = await cur.fetchone()
    assert row is not None
    return row[0], row[1]


async def earlier_digest(repo: Repo, day: str) -> None:
    await repo.save_daily(
        DailyDigest(id=f"daily-{day}", date=day, tldr="old", overall_tier=ImportanceTier.MINOR)
    )


@pytest.mark.db
async def test_the_full_path_publishes_and_delivers_once(env: Env) -> None:
    await seed_day(env)
    await earlier_digest(env.repo, "2026-12-03")
    await earlier_digest(env.repo, "2026-12-04")
    result = await run(env, deliver=True)
    assert result.path == "events" and result.ok and result.delivered is True
    assert env.calls == ["facts", "assign", "rank"]

    has_document, published_at = await issue_row(env.repo)
    assert has_document and published_at is not None
    doc = await assemble.load_document(env.repo, ISSUE_ID)
    assert doc is not None and doc.number == 3 and doc.published_at == published_at

    stored = await env.repo.get_digest(ISSUE_ID)
    assert isinstance(stored, DailyDigest) and stored.date == DAY and stored.sections
    assert stored.tldr.startswith(doc.headline)
    assert (await digest_rows(env.repo))[-1][:2] == (ISSUE_ID, "daily")

    assert len(env.emails) == 1 and len(env.telegrams) == 1
    mail = env.emails[0]
    assert mail["subject"] == doc.headline and "Acme releases Orion" in mail["html"]
    assert "Unsubscribe" not in mail["html"] and "Acme releases Orion" in mail["text"]
    delivery = await env.repo.get_delivery(DigestKind.DAILY)
    assert delivery and delivery["date"] == DAY and delivery["delivered"] is True
    assert env.fallbacks == []


@pytest.mark.db
async def test_nothing_is_sent_without_deliver(env: Env) -> None:
    await seed_day(env)
    result = await run(env)
    assert result.path == "events" and result.delivered is None
    assert env.emails == [] and env.telegrams == []
    assert await env.repo.get_delivery(DigestKind.DAILY) is None
    _, published_at = await issue_row(env.repo)
    assert published_at is None
    assert isinstance(await env.repo.get_digest(ISSUE_ID), DailyDigest)


@pytest.mark.db
async def test_a_second_scheduled_run_does_nothing(env: Env) -> None:
    await seed_day(env)
    await run(env, deliver=True, if_missing=True)
    before = (await env.repo.get_digest(ISSUE_ID)).model_dump(mode="json")  # type: ignore[union-attr]
    env.calls.clear()
    again = await run(env, deliver=True, if_missing=True)
    assert again.path == "skipped" and "already shipped" in (again.skipped_reason or "")
    assert env.calls == [] and len(env.emails) == 1 and len(env.telegrams) == 1
    assert env.fallbacks == []
    assert (await env.repo.get_digest(ISSUE_ID)).model_dump(mode="json") == before  # type: ignore[union-attr]


@pytest.mark.db
async def test_an_existing_digest_is_never_rewritten_by_the_event_path(env: Env) -> None:
    await seed_day(env)
    await earlier_digest(env.repo, DAY)  # a row from another pipeline
    before = (await env.repo.get_digest(ISSUE_ID)).model_dump(mode="json")  # type: ignore[union-attr]
    for kwargs in ({}, {"if_missing": True}, {"deliver": True}):
        result = await run(env, **kwargs)
        assert result.path == "skipped", kwargs
    assert env.calls == [] and env.emails == [] and env.fallbacks == []
    assert (await env.repo.get_digest(ISSUE_ID)).model_dump(mode="json") == before  # type: ignore[union-attr]
    assert not await env.repo.save_daily_if_absent(
        DailyDigest(id=ISSUE_ID, date=DAY, tldr="other", overall_tier=ImportanceTier.MINOR)
    )


@pytest.mark.db
async def test_an_undelivered_row_from_another_pipeline_gets_the_current_catch_up(env: Env) -> None:
    await earlier_digest(env.repo, DAY)
    result = await run(env, deliver=True, if_missing=True)
    assert result.path == "legacy" and env.catch_ups == [(DAY, True)]
    assert env.calls == [] and env.emails == [] and env.telegrams == []


@pytest.mark.db
async def test_a_row_the_current_pipeline_wrote_after_a_failed_day_is_not_resent_as_the_event_issue(
    env: Env,
) -> None:
    env.slots = []  # the written issue will have no items: it falls back
    first = await run(env, deliver=True, if_missing=True)
    assert first.path == "legacy"
    await env.repo.save_daily(await env.fallback(DAY, True))  # the current pipeline saved its row
    env.calls.clear()
    again = await run(env, deliver=True, if_missing=True)
    assert again.path == "legacy" and env.catch_ups == [(DAY, True)]
    assert env.emails == [] and env.telegrams == []
    has_document, _ = await issue_row_or_none(env.repo)
    assert has_document is False


@pytest.mark.db
async def test_a_failing_stage_falls_back_to_the_current_pipeline(env: Env) -> None:
    await seed_day(env)
    env.fail["rank"] = RuntimeError("ranking broke")
    result = await run(env, deliver=True)
    assert result.path == "legacy" and "rank" in (result.fallback_reason or "")
    assert env.fallbacks == [(DAY, True)]
    assert env.emails == [] and env.telegrams == []
    assert await digest_rows(env.repo) == []
    _, published_at = await issue_row_or_none(env.repo)
    assert published_at is None


async def issue_row_or_none(repo: Repo) -> tuple[bool, Any]:
    async with repo.connection() as conn:
        cur = await conn.execute(
            "SELECT document IS NOT NULL, published_at FROM issues WHERE id = %s", (ISSUE_ID,)
        )
        row = await cur.fetchone()
    return (row[0], row[1]) if row else (False, None)


@pytest.mark.db
async def test_an_issue_with_no_items_falls_back(env: Env) -> None:
    env.slots = []
    result = await run(env)
    assert result.path == "legacy" and result.fallback_reason == "the issue has no items"
    assert env.fallbacks == [(DAY, False)]
    assert await digest_rows(env.repo) == []


@pytest.mark.db
async def test_the_fallback_never_runs_over_a_saved_row(env: Env) -> None:
    await earlier_digest(env.repo, DAY)
    result = daily_events.DailyEventsResult(path="events", date=DAY)
    out = await daily_events._fall_back(env.repo, result, DAY, False, env.fallback, "x")
    assert out.path == "skipped" and env.fallbacks == []


@pytest.mark.db
async def test_a_budget_error_stops_the_model_stages_then_falls_back(env: Env) -> None:
    from aidigest.llm.ledger import BudgetExceeded

    await seed_day(env)
    env.fail["facts"] = BudgetExceeded("daily LLM budget of $8.00 is used up")
    result = await run(env)
    assert env.calls == ["facts"] and result.path == "legacy"
    assert "budget" in result.stages[1].detail["skipped"]


@pytest.mark.db
async def test_a_delivery_failure_keeps_the_row_and_is_reported(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    await seed_day(env)
    settings = SimpleNamespace(
        email_enabled=True, telegram_enabled=True, wiki_dir="", daily_keep_stories=False
    )
    monkeypatch.setattr(daily_events, "get_settings", lambda: settings)
    request = httpx.Request("POST", "https://api.example/send?key=SECRET")
    env.email_result = httpx.HTTPStatusError(
        "boom https://api.example/send?key=SECRET",
        request=request,
        response=httpx.Response(500, request=request),
    )
    env.telegram_result = False
    result = await run(env, deliver=True)
    assert result.path == "events" and result.ok is False and result.delivered is False
    assert result.delivery_error == "email: HTTPStatusError HTTP 500"
    assert "SECRET" not in repr(result.delivery_error)
    assert isinstance(await env.repo.get_digest(ISSUE_ID), DailyDigest)
    _, published_at = await issue_row(env.repo)
    assert published_at is None
    delivery = await env.repo.get_delivery(DigestKind.DAILY)
    assert delivery and delivery["delivered"] is False

    # The next scheduled run sends what was saved; it does not write a new edition.
    env.email_result = True
    before = (await env.repo.get_digest(ISSUE_ID)).model_dump(mode="json")  # type: ignore[union-attr]
    # The failed run's claim is still fresh, so a catch-up inside the window stands aside.
    waiting = await run(env, deliver=True, if_missing=True)
    assert waiting.path == "skipped" and "in flight" in (waiting.skipped_reason or "")
    retry = await run(env, deliver=True)
    assert (
        retry.path == "events"
        and retry.delivered is True
        and env.calls == ["facts", "assign", "rank"]
    )
    assert (await env.repo.get_digest(ISSUE_ID)).model_dump(mode="json") == before  # type: ignore[union-attr]
    _, published_at = await issue_row(env.repo)
    assert published_at is not None


@pytest.mark.db
async def test_pending_migrations_stop_the_run_with_a_clear_message(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def pending() -> list[str]:
        return ["006_next"]

    monkeypatch.setattr(env.repo, "pending_migrations", pending)
    with pytest.raises(MigrationsPending, match="scripts.migrate"):
        await run(env)
    assert env.calls == [] and env.fallbacks == []


async def run_keeping_stories(env: Env, monkeypatch: pytest.MonkeyPatch, **settings: Any) -> Any:
    values = {
        "email_enabled": False,
        "telegram_enabled": False,
        "wiki_dir": "",
        "daily_keep_stories": True,
        "daily_budget_usd": 8.0,
    }
    monkeypatch.setattr(
        daily_events, "get_settings", lambda: SimpleNamespace(**{**values, **settings})
    )
    return await run_daily_events(
        date=DAY, repo=env.repo, llm=FakeLLM(scripts()), now=START,
        senders=env.senders(), fallback=env.fallback, deliver=True,
    )  # fmt: skip


def stage_named(result: Any, name: str) -> Any:
    return next((s for s in result.stages if s.name == name), None)


@pytest.mark.db
async def test_legacy_stories_are_built_after_delivery_with_the_budget_left(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    await seed_day(env)
    result = await run_keeping_stories(env, monkeypatch)
    assert env.processed == 1 and result.ok and result.delivered is True
    stories = stage_named(result, "stories")
    assert stories.ok and stories.detail["stories"] == 7
    assert len(env.emails) == 1


@pytest.mark.db
async def test_legacy_stories_are_skipped_when_little_budget_is_left(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    from aidigest.llm.ledger import LLMCall, get_ledger

    await seed_day(env)
    await get_ledger().record(LLMCall(at=datetime.now(UTC), model="m", cost_usd=7.5))
    result = await run_keeping_stories(env, monkeypatch)
    skipped = stage_named(result, "stories")
    assert env.processed == 0 and skipped.ok and "$0.50" in skipped.detail["skipped"]
    assert result.ok and result.delivered is True


@pytest.mark.db
async def test_legacy_stories_are_skipped_when_the_budget_is_spent(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    from aidigest.llm.ledger import LLMCall, get_ledger

    await seed_day(env)
    await get_ledger().record(LLMCall(at=datetime.now(UTC), model="m", cost_usd=9.0))
    result = await run_keeping_stories(env, monkeypatch)
    assert env.processed == 0 and "used up" in stage_named(result, "stories").detail["skipped"]
    assert result.ok


@pytest.mark.db
@pytest.mark.parametrize(
    "error",
    [RuntimeError("clustering failed"), BudgetExceeded("daily LLM budget of $8.00 is used up")],
)
async def test_a_failure_or_budget_stop_in_legacy_stories_never_affects_the_day(
    env: Env, monkeypatch: pytest.MonkeyPatch, error: Exception
) -> None:
    await seed_day(env)

    async def broken(*, llm: Any = None) -> int:
        raise error

    monkeypatch.setattr(daily_events, "run_process", broken)
    result = await run_keeping_stories(env, monkeypatch)
    stories = stage_named(result, "stories")
    assert not stories.ok and result.ok and result.delivered is True and result.path == "events"
    assert isinstance(await env.repo.get_digest(ISSUE_ID), DailyDigest)


@pytest.mark.db
async def test_legacy_stories_can_be_switched_off(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    await seed_day(env)
    result = await run_keeping_stories(env, monkeypatch, daily_keep_stories=False)
    assert env.processed == 0 and stage_named(result, "stories") is None


@pytest.mark.db
async def test_the_window_ends_when_the_run_started(env: Env) -> None:
    await seed_day(env)
    seen: dict[str, Any] = {}
    real = env.rank

    async def spy(repo: Repo, *, llm: Any, issue_id: str, window_end: datetime, **kw: Any) -> Any:
        seen["end"] = window_end
        return await real(repo, llm=llm, issue_id=issue_id, window_end=window_end, **kw)

    daily_events.rank_and_save = spy  # type: ignore[assignment]
    await run(env)
    assert seen["end"] == START


@pytest.mark.db
async def test_pending_migrations_are_read_without_applying_them(repo: Repo) -> None:
    assert await repo.pending_migrations() == []
    async with repo.connection() as conn:
        await conn.execute("DELETE FROM schema_migrations WHERE version = '005_source_run_detail'")
    assert await repo.pending_migrations() == ["005_source_run_detail"]
    assert await repo.pending_migrations() == ["005_source_run_detail"]  # nothing was applied


@pytest.mark.db
async def test_migrations_run_under_an_advisory_lock_and_give_up_loudly(
    repo: Repo, monkeypatch: pytest.MonkeyPatch
) -> None:
    import aidigest.db.repo as repo_module

    async with repo.connection() as holder:
        await holder.execute("SELECT pg_advisory_lock(%s)", (repo_module.MIGRATION_LOCK_KEY,))
        monkeypatch.setattr(repo_module, "MIGRATION_LOCK_TIMEOUT", "300ms")
        with pytest.raises(repo_module.MigrationLockError, match="another migration run"):
            await repo.apply_migrations()
        await holder.execute("SELECT pg_advisory_unlock(%s)", (repo_module.MIGRATION_LOCK_KEY,))
    assert await repo.apply_migrations() == []  # the lock is free again and nothing is pending


@pytest.mark.db
async def test_migrations_apply_and_release_the_lock(repo: Repo) -> None:
    import aidigest.db.repo as repo_module

    async with repo.connection() as conn:
        await conn.execute("DELETE FROM schema_migrations WHERE version = '005_source_run_detail'")
    assert await repo.apply_migrations() == ["005_source_run_detail"]
    async with repo.connection() as conn:
        cur = await conn.execute(
            "SELECT pg_try_advisory_lock(%s)", (repo_module.MIGRATION_LOCK_KEY,)
        )
        row = await cur.fetchone()
        assert row is not None and row[0] is True
        await conn.execute("SELECT pg_advisory_unlock(%s)", (repo_module.MIGRATION_LOCK_KEY,))


# ------------------------------- fallback ledger, reading limits, window and publishing rules
@pytest.mark.db
async def test_the_fallback_runs_on_its_own_memory_ledger_and_restores_the_event_ledger(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from aidigest.llm.ledger import LLMCall, MemoryLedger, get_ledger, set_ledger

    event_ledger = MemoryLedger()
    await event_ledger.record(LLMCall(at=datetime.now(UTC), model="m", cost_usd=50.0))
    previous = get_ledger()
    set_ledger(event_ledger)
    seen: dict[str, Any] = {}

    async def fake_run_daily(**kwargs: Any) -> DailyDigest:
        current = get_ledger()
        seen["fresh"] = (
            current is not event_ledger
            and await current.spent_since(datetime(2000, 1, 1, tzinfo=UTC)) == 0
        )
        seen["kwargs"] = kwargs
        return DailyDigest(id="daily-x", date=DAY, tldr="t", overall_tier=ImportanceTier.MINOR)

    monkeypatch.setattr(daily_events, "run_daily", fake_run_daily)
    try:
        await daily_events._legacy(DAY, True)
        assert seen["fresh"] is True
        assert seen["kwargs"] == {"date": DAY, "deliver": True, "_claim_already_acquired": True}
        assert get_ledger() is event_ledger
    finally:
        set_ledger(previous)


@pytest.mark.db
async def test_facts_are_capped_per_run_look_back_two_days_first_and_note_the_backlog(
    env: Env,
) -> None:
    from aidigest.flows import intake

    await seed_day(env)  # two items with no facts: both stay unread because the fake reads none
    await run(env)
    assert env.limits["facts"] == intake.MAX_ITEMS_PER_RUN == 400
    assert env.since["facts"] == START - timedelta(days=2)
    doc = await assemble.load_document(env.repo, ISSUE_ID)
    assert doc is not None and "facts_backlog:2" in doc.status.degraded


@pytest.mark.db
async def test_the_look_back_is_three_days_once_facts_exist(env: Env) -> None:
    await seed_day(env)
    async with env.repo.connection() as conn:
        await conn.execute(
            "INSERT INTO item_facts (item_id, relevant, kind, event_type, what, entities, topic, method) "
            "SELECT id, true, 'announcement', 'other', 'x', '{}', 'other', 'rule' FROM items"
        )
    await run(env)
    assert env.since["facts"] == START - timedelta(days=3)
    doc = await assemble.load_document(env.repo, ISSUE_ID)
    assert doc is not None and not any(d.startswith("facts_backlog") for d in doc.status.degraded)


@pytest.mark.db
async def test_a_document_with_no_items_is_never_stored(env: Env) -> None:
    env.slots = []
    result = await run(env)
    assert result.path == "legacy"
    has_document, _ = await issue_row_or_none(env.repo)
    assert has_document is False
    assert await assemble.load_document(env.repo, ISSUE_ID) is None


@pytest.mark.db
async def test_a_write_that_raises_marks_nothing_done(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    await seed_day(env)

    async def broken(*_: Any, **__: Any) -> Any:
        raise RuntimeError("writing broke")

    async def failing_fallback(day: str, deliver: bool) -> DailyDigest:
        raise RuntimeError("the current pipeline failed too")

    monkeypatch.setattr(assemble, "build_issue", broken)
    with pytest.raises(RuntimeError, match="failed too"):
        await run_daily_events(
            date=DAY, repo=env.repo, llm=FakeLLM(scripts()), now=START, senders=env.senders(),
            fallback=failing_fallback, keep_stories=False, deliver=True,
        )  # fmt: skip
    assert await digest_rows(env.repo) == []
    assert await env.repo.get_delivery(DigestKind.DAILY) is None
    monkeypatch.undo()
    monkeypatch.setattr(daily_events, "extract_pending", env.facts)
    monkeypatch.setattr(daily_events, "assign_pending", env.assign)
    monkeypatch.setattr(daily_events, "rank_and_save", env.rank)
    again = await run(env, deliver=True)  # a later run is not blocked by the failed one
    assert again.path == "events" and again.delivered is True


@pytest.mark.db
async def test_the_window_never_starts_before_the_latest_published_digest(env: Env) -> None:
    from aidigest.ranking import select

    await seed_day(env)
    legacy = DailyDigest(
        id="daily-2026-12-04", date="2026-12-04", tldr="old", overall_tier=ImportanceTier.MINOR,
        created_at=START - timedelta(hours=1),
    )  # fmt: skip
    await env.repo.save_daily(legacy)
    await run(env)
    assert env.floors == [START - timedelta(hours=1)]
    assert await select.window_start_for(env.repo, START, floor=env.floors[0]) == START - timedelta(
        hours=1
    )
    assert await select.window_start_for(env.repo, START) == START - timedelta(hours=36)


@pytest.mark.db
async def test_the_window_floor_is_never_more_than_36_hours_back(env: Env) -> None:
    await seed_day(env)
    await run(env)  # no daily row at all
    assert env.floors == [START - timedelta(hours=36)]


@pytest.mark.db
async def test_an_old_digest_does_not_widen_the_window_past_36_hours(env: Env) -> None:
    await seed_day(env)
    await env.repo.save_daily(
        DailyDigest(
            id="daily-2026-11-20", date="2026-11-20", tldr="old", overall_tier=ImportanceTier.MINOR,
            created_at=START - timedelta(days=10),
        )
    )  # fmt: skip
    await run(env)
    assert env.floors == [START - timedelta(hours=36)]


@pytest.mark.db
async def test_a_date_other_than_today_is_refused_unless_allowed(env: Env) -> None:
    from aidigest.flows.daily_events import PastDateRefused

    await seed_day(env)
    with pytest.raises(PastDateRefused, match="2026-12-01"):
        await run_daily_events(
            date="2026-12-01", repo=env.repo, llm=FakeLLM(scripts()), now=START,
            senders=env.senders(), fallback=env.fallback, keep_stories=False,
        )  # fmt: skip
    assert env.calls == [] and await digest_rows(env.repo) == []
    await save_day(env.repo, env.slots, issue_id="daily-2026-12-01", end=START)
    ok = await run_daily_events(
        date="2026-12-01", repo=env.repo, llm=FakeLLM(scripts()), now=START, senders=env.senders(),
        fallback=env.fallback, keep_stories=False, allow_past=True,
    )  # fmt: skip
    assert ok.path in ("events", "legacy") and env.calls


@pytest.mark.db
@pytest.mark.parametrize(
    ("facts", "assign", "degraded", "falls_back"),
    [
        ({"rule": 10, "llm": 10, "transient": 4}, {"attach": 20}, [], False),  # 17%: publish
        ({"rule": 10, "llm": 10, "transient": 6}, {"attach": 20}, [], True),  # 23%
        ({"rule": 10, "llm": 10}, {"attach": 15, "unassigned": 6}, [], True),
        ({"rule": 10, "llm": 10}, {"attach": 18, "unassigned": 2}, [], False),
        ({"rule": 4, "transient": 3}, {"attach": 2, "unassigned": 3}, [], False),  # under 20 due
        ({"rule": 5}, {"attach": 5}, ["rank_list"], True),
        ({"rule": 5}, {"attach": 5}, ["checklist"], True),
        ({"rule": 5}, {"attach": 5}, ["personal_rerank", "papers"], False),
    ],
)
async def test_a_day_made_in_an_outage_is_not_published(
    env: Env, facts: dict[str, int], assign: dict[str, int], degraded: list[str], falls_back: bool
) -> None:
    await seed_day(env)
    env.facts_counts, env.assign_counts, env.rank_degraded = facts, assign, degraded
    result = await run(env)
    assert (result.path == "legacy") is falls_back
    assert (len(env.fallbacks) == 1) is falls_back
    assert (await env.repo.get_digest(ISSUE_ID) is not None) is (not falls_back)
    if falls_back:
        assert result.fallback_reason


@pytest.mark.db
async def test_few_items_skipped_are_recorded_but_do_not_force_a_fallback(env: Env) -> None:
    await seed_day(env)
    env.assign_counts = {"attach": 2, "unassigned": 3}
    result = await run(env)
    assert result.path == "events"
    doc = await assemble.load_document(env.repo, ISSUE_ID)
    assert doc is not None and "assign_unplaced:3" in doc.status.degraded


@pytest.mark.db
async def test_unread_items_of_the_window_count_toward_the_skipped_share(env: Env) -> None:
    from aidigest.models import Family, Item

    await seed_day(env)
    # A backlog the cap left behind: items of the window nothing has read.
    await env.repo.upsert_items(
        [
            Item(
                id=f"late{n}", source="rss:x", family=Family.INDUSTRY,
                url=f"https://x.example/{n}", title=f"Late {n}",
                published_at=START - timedelta(hours=1, minutes=n),
            )
            for n in range(30)
        ]
    )  # fmt: skip
    env.facts_counts = {"rule": 10, "llm": 10}
    result = await run(env)
    assert result.path == "legacy" and "facts left" in (result.fallback_reason or "")
    facts = next(s for s in result.stages if s.name == "facts")
    assert facts.detail["unread_in_window"] == 32  # the thirty and the two seeded items


@pytest.mark.db
async def test_the_daily_waits_for_the_reading_lock_then_goes_on(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    import asyncio

    from aidigest.flows import intake

    await seed_day(env)
    monkeypatch.setattr(intake, "LOCK_POLL_SECONDS", 0.05)
    async with env.repo.connection() as holder:
        await holder.execute("SELECT pg_advisory_lock(%s)", (intake.INTAKE_LOCK_KEY,))

        async def release_soon() -> None:
            await asyncio.sleep(0.2)
            await holder.execute("SELECT pg_advisory_unlock(%s)", (intake.INTAKE_LOCK_KEY,))

        releasing = asyncio.create_task(release_soon())
        result = await run(env)
        await releasing
    assert result.path == "events" and env.calls[:2] == ["facts", "assign"]


@pytest.mark.db
async def test_a_lock_that_never_frees_fails_the_reading_stages_and_falls_back(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    from aidigest.flows import intake

    await seed_day(env)
    monkeypatch.setattr(intake, "LOCK_POLL_SECONDS", 0.05)
    monkeypatch.setattr(intake, "LOCK_WAIT_SECONDS", 0.15)
    async with env.repo.connection() as holder:
        await holder.execute("SELECT pg_advisory_lock(%s)", (intake.INTAKE_LOCK_KEY,))
        result = await run(env)
        await holder.execute("SELECT pg_advisory_unlock(%s)", (intake.INTAKE_LOCK_KEY,))
    assert result.path == "legacy" and env.calls == []
    assert "reading lock" in result.stages[0].detail["skipped"]

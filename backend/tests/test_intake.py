"""Reading and grouping: newest items first within a cap, one run at a time."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest

from aidigest.db.repo import Repo
from aidigest.events import store
from aidigest.events.models import ItemFacts
from aidigest.flows import intake
from aidigest.flows import process_new as flow
from aidigest.models import Family, Item
from tests.events_fakes import FakeLLM

NOW = datetime(2026, 12, 5, 12, 0, tzinfo=UTC)


def _items(count: int) -> list[Item]:
    """Items published one hour apart; item 0 is the oldest."""
    return [
        Item(
            id=f"i{n}", source="rss:x", family=Family.INDUSTRY, url=f"https://x.example/{n}",
            title=f"Item {n}", published_at=NOW - timedelta(hours=count - n),
        )
        for n in range(count)
    ]  # fmt: skip


@pytest.mark.db
async def test_with_more_items_than_the_cap_the_newest_are_read_oldest_first(repo: Repo) -> None:
    await repo.upsert_items(_items(6))
    got = await store.items_without_facts(repo, since=NOW - timedelta(days=1), limit=3)
    assert [i.id for i in got] == ["i3", "i4", "i5"]  # the newest three, in order of publication
    everything = await store.items_without_facts(repo, since=NOW - timedelta(days=1), limit=50)
    assert [i.id for i in everything] == [f"i{n}" for n in range(6)]


@pytest.mark.db
async def test_assignment_takes_the_newest_items_but_in_chronological_order(repo: Repo) -> None:
    items = _items(6)
    await repo.upsert_items(items)
    await store.save_facts(
        repo,
        [
            ItemFacts(item_id=i.id, relevant=True, kind="announcement", what="x", method="rule")
            for i in items
        ],
    )
    got = await store.facts_without_event(repo, since=NOW - timedelta(days=1), limit=4)
    assert [item.id for item, _ in got] == ["i2", "i3", "i4", "i5"]


@pytest.mark.db
async def test_the_lock_is_exclusive_and_released(repo: Repo) -> None:
    async with intake.intake_lock(repo) as first:
        assert first is True
        async with intake.intake_lock(repo) as second:
            assert second is False
    async with intake.intake_lock(repo) as again:
        assert again is True


@pytest.mark.db
async def test_a_waiting_caller_gets_the_lock_when_it_is_freed(repo: Repo) -> None:
    async with intake.intake_lock(repo) as held:
        assert held

        async def free_soon() -> None:
            await asyncio.sleep(0.2)

        waiter = asyncio.create_task(_wait_for_lock(repo))
        await free_soon()
    assert await waiter is True


async def _wait_for_lock(repo: Repo) -> bool:
    async with intake.intake_lock(repo, wait_seconds=3.0, poll_seconds=0.05) as got:
        return got


@pytest.mark.db
async def test_two_scheduled_steps_at_once_do_the_work_once(
    repo: Repo, monkeypatch: pytest.MonkeyPatch
) -> None:
    runs: list[str] = []

    def make(name: str) -> Any:
        async def step(repo: Repo, *, llm: Any, since: datetime, **_: Any) -> dict[str, int]:
            runs.append(name)
            await asyncio.sleep(0.3)  # the other caller starts while this one is working
            return {"done": 1}

        return step

    monkeypatch.setattr(flow, "extract_pending", make("facts"))
    monkeypatch.setattr(flow, "assign_pending", make("assign"))
    first, second = await asyncio.gather(
        flow.process_new(repo, llm=FakeLLM({}), now=NOW),
        flow.process_new(repo, llm=FakeLLM({}), now=NOW),
    )
    assert sorted(runs) == ["assign", "facts"]  # one caller did both steps, once
    outcomes = [r.notes for r in (first, second)]
    assert any("another run is reading" in " ".join(n) for n in outcomes)
    assert first.exit_code == second.exit_code == 0


@pytest.mark.db
async def test_the_ingest_step_leaves_the_work_to_a_daily_that_holds_the_lock(
    repo: Repo, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def never(*_: Any, **__: Any) -> dict[str, int]:
        raise AssertionError("must not read while another run holds the lock")

    monkeypatch.setattr(flow, "extract_pending", never)
    monkeypatch.setattr(flow, "assign_pending", never)
    async with intake.intake_lock(repo) as held:
        assert held
        result = await flow.process_new(repo, llm=FakeLLM({}), now=NOW)
    assert result.exit_code == 0 and "another run is reading" in result.notes[0]


async def _holder_state(repo: Repo) -> tuple[str, int] | None:
    """(session state, pid) of the session holding the intake lock, seen from another session."""
    async with repo.connection() as other:
        cur = await other.execute(
            "SELECT a.state, a.pid FROM pg_locks l JOIN pg_stat_activity a ON a.pid = l.pid "
            "WHERE l.locktype = 'advisory' AND l.objid = %s AND l.granted",
            (intake.INTAKE_LOCK_KEY,),
        )
        row = await cur.fetchone()
    return (row[0], row[1]) if row else None


@pytest.mark.db
async def test_the_lock_is_held_on_an_autocommit_connection_never_idle_in_a_transaction(
    repo: Repo,
) -> None:
    async with intake.intake_lock(repo) as got:
        assert got
        state = await _holder_state(repo)
        assert state is not None and state[0] == "idle"  # not "idle in transaction"


@pytest.mark.db
async def test_the_connection_is_returned_to_the_pool_in_its_normal_mode(repo: Repo) -> None:
    async with intake.intake_lock(repo):
        pass
    async with repo.connection() as conn:
        assert conn.autocommit is False


@pytest.mark.db
async def test_a_lock_connection_that_died_does_not_fail_the_work(
    repo: Repo, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level("WARNING", logger="aidigest.intake"):
        async with intake.intake_lock(repo) as got:
            assert got
            state = await _holder_state(repo)
            assert state is not None
            async with repo.connection() as other:
                await other.execute("SELECT pg_terminate_backend(%s)", (state[1],))
            ran = True  # the work goes on after the session is gone
    assert ran
    assert "lock connection was lost" in caplog.text
    async with intake.intake_lock(repo) as again:  # and the lock can be taken again
        assert again is True

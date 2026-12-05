"""Production snapshot tool: copy a recent window into a local database."""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any

import psycopg
import pytest
from pgvector import Vector
from psycopg.conninfo import conninfo_to_dict, make_conninfo

from aidigest.db.repo import Repo
from aidigest.db.snapshot import _open_source, copy_window
from aidigest.devdb import RemoteDatabaseRefused
from tests.conftest import migrated_empty_repo, unit_basis_vector


@pytest.fixture
async def second_db(test_dsn: str) -> AsyncIterator[Repo]:
    """A migrated, emptied ``<test database>_b`` (same guard as ``repo``)."""
    second_dsn = make_conninfo(test_dsn, dbname=f"{conninfo_to_dict(test_dsn)['dbname']}_b")
    async for r in migrated_empty_repo(second_dsn):
        yield r


async def _seed(src: Repo) -> None:
    vec = Vector(unit_basis_vector(3))
    async with src.connection() as conn:
        for item_id, age in (("a", 1), ("b", 2), ("old", 40)):
            await conn.execute(
                "INSERT INTO items (id, source, family, url, title, published_at, fetched_at,"
                " raw_text, embedding, metrics, raw) VALUES (%s, 'hn', 'community', %s, %s,"
                " now() - make_interval(days => %s), now() - make_interval(days => %s),"
                " 'text', %s, '{\"upvotes\": 5}'::jsonb, '{\"k\": [1, 2]}'::jsonb)",
                (item_id, f"https://x/{item_id}", f"title {item_id}", age, age, vec),
            )
        for sid, rep, age in (("s1", "a", 1), ("s2", "old", 2), ("s_old", "old", 40)):
            await conn.execute(
                "INSERT INTO stories (id, title, family, representative_item_id, embedding,"
                " created_at) VALUES (%s, %s, 'community', %s, %s,"
                " now() - make_interval(days => %s))",
                (sid, f"story {sid}", rep, vec, age),
            )
        for sid, iid in (("s1", "a"), ("s1", "b"), ("s2", "old"), ("s_old", "old")):
            await conn.execute("INSERT INTO story_items VALUES (%s, %s)", (sid, iid))
        for did, age in (("daily-new", 1), ("daily-old", 40)):
            await conn.execute(
                "INSERT INTO digests (id, kind, date, story_ids, content, model)"
                " VALUES (%s, 'daily', current_date - %s, ARRAY['s1','s2'],"
                " '{\"tldr\": \"hi\"}'::jsonb, 'm')",
                (did, age),
            )
        # An in-window eval run whose digest is outside the window must be skipped (FK).
        for did, age in (("daily-new", 1), ("daily-old", 1)):
            await conn.execute(
                "INSERT INTO eval_runs (digest_id, judge_model, scores, created_at)"
                " VALUES (%s, 'j', '{\"insight\": 4}'::jsonb, now() - make_interval(days => %s))",
                (did, age),
            )
        for target, age in (("s1", 1), ("s_old", 40)):
            await conn.execute(
                "INSERT INTO feedback (target_id, target_kind, signal, created_at)"
                " VALUES (%s, 'story', 'up', now() - make_interval(days => %s))",
                (target, age),
            )
        for key in ("interest_vector", "profile_override", "delivery_daily", "claim:x"):
            await conn.execute(
                "INSERT INTO app_state (key, value) VALUES (%s, '{\"v\": 1}'::jsonb)", (key,)
            )


async def _scalars(db: Repo, query: str) -> list[Any]:
    async with db.connection() as conn:
        cur = await conn.execute(query)  # type: ignore[call-overload]
        return [row[0] for row in await cur.fetchall()]


async def test_snapshot_refuses_remote_target(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("AIDIGEST_ALLOW_REMOTE_DB", raising=False)
    with pytest.raises(RemoteDatabaseRefused):
        await copy_window(
            "postgresql://u:p@127.0.0.1:54329/a", "postgresql://u:p@db.example.com/b", days=7
        )


@pytest.mark.db
async def test_snapshot_copies_window_and_skips_delivery_state(
    repo: Repo, second_db: Repo
) -> None:
    await _seed(repo)
    counts = await copy_window(repo.dsn, second_db.dsn, days=30, batch=1)
    assert counts == {
        "items": 2, "stories": 2, "story_items": 2, "digests": 1, "eval_runs": 1,
        "feedback": 1, "app_state": 2,
    }
    assert await _scalars(second_db, "SELECT id FROM items ORDER BY id") == ["a", "b"]
    assert await _scalars(second_db, "SELECT key FROM app_state ORDER BY key") == [
        "interest_vector", "profile_override",
    ]
    assert await _scalars(second_db, "SELECT id FROM digests") == ["daily-new"]
    # A story whose representative item fell outside the window keeps the story, drops the link.
    assert await _scalars(
        second_db, "SELECT representative_item_id FROM stories ORDER BY id"
    ) == ["a", None]
    # Vectors, JSONB and arrays round-trip.
    assert await _scalars(second_db, "SELECT vector_dims(embedding) FROM items WHERE id = 'a'") == [1536]
    assert await _scalars(second_db, "SELECT embedding <-> (SELECT embedding FROM items WHERE id = 'b') FROM items WHERE id = 'a'") == [0.0]
    async with second_db.connection() as conn:
        cur = await conn.execute("SELECT embedding FROM items WHERE id = 'a'")
        row = await cur.fetchone()
    assert row is not None and list(row[0]) == unit_basis_vector(3)
    assert await _scalars(second_db, "SELECT metrics->>'upvotes' FROM items WHERE id = 'a'") == ["5"]
    assert await _scalars(second_db, "SELECT story_ids FROM digests") == [["s1", "s2"]]
    assert await copy_window(repo.dsn, second_db.dsn, days=30, batch=1) == counts  # idempotent
    assert await _scalars(second_db, "SELECT count(*) FROM feedback") == [1]
    assert await _scalars(second_db, "SELECT count(*) FROM eval_runs") == [1]


@pytest.mark.db
async def test_snapshot_rerun_updates_changed_rows(repo: Repo, second_db: Repo) -> None:
    await _seed(repo)
    await copy_window(repo.dsn, second_db.dsn, days=30)
    async with repo.connection() as conn:
        await conn.execute("UPDATE items SET title = 'changed' WHERE id = 'a'")
    await copy_window(repo.dsn, second_db.dsn, days=30)
    assert await _scalars(second_db, "SELECT title FROM items WHERE id = 'a'") == ["changed"]


@pytest.mark.db
async def test_snapshot_never_writes_to_source(repo: Repo, second_db: Repo) -> None:
    await _seed(repo)
    before = await _scalars(repo, "SELECT count(*) FROM items")
    await copy_window(repo.dsn, second_db.dsn, days=30)
    assert await _scalars(repo, "SELECT count(*) FROM items") == before


async def test_snapshot_refuses_remote_target_even_with_override(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("AIDIGEST_ALLOW_REMOTE_DB", "1")
    with pytest.raises(RemoteDatabaseRefused):
        await copy_window(
            "postgresql://u:p@127.0.0.1:54329/a", "postgresql://u:p@db.example.com/b", days=7
        )


@pytest.mark.parametrize(
    "target",
    [
        "postgresql://u:p@127.0.0.1:54329/a",
        "postgresql://x:y@localhost:54329/a",
    ],
)
async def test_snapshot_refuses_same_source_and_target(target: str) -> None:
    with pytest.raises(RemoteDatabaseRefused, match="same database"):
        await copy_window("postgresql://u:p@127.0.0.1:54329/a", target, days=7)


@pytest.mark.db
async def test_snapshot_source_connection_rejects_writes(repo: Repo) -> None:
    conn = await _open_source(repo.dsn)
    try:
        with pytest.raises(psycopg.errors.ReadOnlySqlTransaction):
            await conn.execute(
                "INSERT INTO app_state (key, value) VALUES ('x', '{}'::jsonb)"
            )
    finally:
        await conn.close()

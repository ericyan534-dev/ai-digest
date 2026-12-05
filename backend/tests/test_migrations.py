"""Migration runner tests (the db-marked ones need the local test database)."""

from __future__ import annotations

from pathlib import Path

import psycopg
import pytest

from aidigest.db import repo as repo_module
from aidigest.db.repo import Repo


@pytest.mark.db
async def test_migrations_apply_once_and_create_tables(repo: Repo) -> None:
    assert await repo.apply_migrations() == []  # fixture already applied them
    async with repo.connection() as conn:
        cur = await conn.execute("select version from schema_migrations order by 1")
        assert [r[0] for r in await cur.fetchall()][0] == "001_foundation"
        cur = await conn.execute(
            "select to_regclass('public.llm_calls'), to_regclass('public.consensus_events')"
        )
        assert all(await cur.fetchone())


@pytest.mark.db
async def test_failing_migration_rolls_back_and_is_not_recorded(
    repo: Repo, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    (tmp_path / "002_bad.sql").write_text(
        "CREATE TABLE half_done (x INTEGER);\nSELECT 1/0;\n", encoding="utf-8"
    )
    monkeypatch.setattr(repo_module, "_MIGRATIONS_DIR", tmp_path)
    with pytest.raises(psycopg.errors.DivisionByZero):
        await repo.apply_migrations()
    async with repo.connection() as conn:
        cur = await conn.execute("select to_regclass('public.half_done')")
        assert (await cur.fetchone()) == (None,)
        cur = await conn.execute("select count(*) from schema_migrations where version = '002_bad'")
        assert (await cur.fetchone()) == (0,)


async def test_connection_requires_connect() -> None:
    with pytest.raises(RuntimeError):
        async with Repo("postgresql://u:p@localhost/d").connection():
            pass

"""The migrate script applies the schema and the numbered migrations."""

from __future__ import annotations

import pytest

from aidigest.db.repo import Repo
from scripts import migrate as migrate_script


@pytest.mark.db
async def test_script_reports_no_pending_migrations(
    repo: Repo, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    async def _get_repo() -> Repo:
        return repo

    monkeypatch.setattr(migrate_script, "get_repo", _get_repo)
    await migrate_script._main()
    assert "no pending migrations" in capsys.readouterr().out
    async with repo.connection() as conn:
        cur = await conn.execute("select version from schema_migrations")
        assert "001_foundation" in [r[0] for r in await cur.fetchall()]

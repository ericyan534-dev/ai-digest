"""Local-database guard tests (no database needed)."""

from __future__ import annotations

from pathlib import Path

import pytest

from aidigest.devdb import (
    RemoteDatabaseRefused,
    database_name_for_checkout,
    is_local_dsn,
    require_local_db,
    require_local_test_db,
)


@pytest.mark.parametrize(
    "dsn,local",
    [
        ("postgresql://u:p@localhost:5432/d", True),
        ("postgresql://u:p@127.0.0.1:54329/d", True),
        ("postgresql://u:p@[::1]/d", True),
        ("postgresql:///d?host=/tmp", True),
        ("postgresql://u:p@aws-1-ap-southeast-2.pooler.supabase.com:5432/postgres", False),
        ("postgresql://u:p@db.internal/d", False),
        ("postgresql://u:p@localhost/d?hostaddr=10.1.2.3", False),
        ("host=localhost hostaddr=52.1.1.1 dbname=d", False),
        ("host=localhost hostaddr=127.0.0.1 dbname=d", True),
        ("host=127.0.0.1,db.internal dbname=d", False),
    ],
)
def test_is_local_dsn(dsn: str, local: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("PGHOST", raising=False)
    monkeypatch.delenv("PGHOSTADDR", raising=False)
    assert is_local_dsn(dsn) is local


def test_require_local_db_refuses_remote(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("AIDIGEST_ALLOW_REMOTE_DB", raising=False)
    with pytest.raises(RemoteDatabaseRefused) as e:
        require_local_db("postgresql://u:secret@db.example.com/d")
    assert "db.example.com" in str(e.value) and "secret" not in str(e.value)


def test_require_local_db_allows_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AIDIGEST_ALLOW_REMOTE_DB", "1")
    require_local_db("postgresql://u:p@db.example.com/d")


def test_empty_host_follows_pghost(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("PGHOST", raising=False)
    monkeypatch.delenv("PGHOSTADDR", raising=False)
    assert is_local_dsn("postgresql:///d") is True
    monkeypatch.setenv("PGHOST", "db.example.com")
    assert is_local_dsn("postgresql:///d") is False
    monkeypatch.setenv("PGHOST", "localhost")
    assert is_local_dsn("postgresql:///d") is True
    monkeypatch.setenv("PGHOSTADDR", "10.0.0.5")
    assert is_local_dsn("postgresql://u:p@localhost/d") is False


def test_require_local_test_db_ignores_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AIDIGEST_ALLOW_REMOTE_DB", "1")
    with pytest.raises(RemoteDatabaseRefused) as e:
        require_local_test_db("postgresql://u:secret@db.example.com/d")
    assert "db.example.com" in str(e.value) and "secret" not in str(e.value)
    require_local_test_db("postgresql://u:p@127.0.0.1:54329/d")


@pytest.mark.parametrize(
    "root,name",
    [
        (Path("/x/.worktrees/core"), "aidigest_test_core"),
        (Path("/x/AI-Digest.v2"), "aidigest_test_ai_digest_v2"),
    ],
)
def test_database_name_for_checkout(root: Path, name: str) -> None:
    assert database_name_for_checkout(root) == name


def test_same_database() -> None:
    from aidigest.devdb import same_database

    base = "postgresql://u:p@127.0.0.1:54329/a"
    assert same_database(base, "postgresql://x:y@localhost:54329/a")
    assert not same_database(base, "postgresql://u:p@127.0.0.1:54329/b")
    assert not same_database(base, "postgresql://u:p@127.0.0.1:5432/a")
    assert not same_database(base, "postgresql://u:p@db.example.com:54329/a")

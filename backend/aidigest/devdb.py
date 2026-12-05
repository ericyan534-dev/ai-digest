"""Guard against running development/test code against a remote database."""

from __future__ import annotations

import os
import re
from pathlib import Path

from psycopg.conninfo import conninfo_to_dict

from aidigest.config import get_settings

_LOOPBACK = frozenset({"localhost", "127.0.0.1", "::1"})


class RemoteDatabaseRefused(RuntimeError):  # noqa: N818 - the name deliberately does not end in "Error"
    """Raised when a non-local database is used without an explicit override."""


def _targets(dsn: str) -> list[str]:
    """Every host and hostaddr libpq could connect to, including env defaults.

    ``hostaddr`` wins over ``host`` when connecting, and empty values fall back to
    ``PGHOST`` / ``PGHOSTADDR`` from the environment, so all of them are checked.
    """
    info = conninfo_to_dict(dsn)
    host = str(info.get("host") or os.environ.get("PGHOST", ""))
    addr = str(info.get("hostaddr") or os.environ.get("PGHOSTADDR", ""))
    return [t for t in (p.strip() for p in f"{host},{addr}".split(",")) if t]


def _is_local_target(target: str) -> bool:
    return target in _LOOPBACK or target.startswith("/")


def is_local_dsn(dsn: str) -> bool:
    """True when every host/hostaddr is loopback or a unix socket directory.

    No host at all means the default unix socket, unless ``PGHOST`` or
    ``PGHOSTADDR`` in the environment point somewhere else.
    """
    return all(_is_local_target(t) for t in _targets(dsn))


def require_local_db(dsn: str | None = None) -> None:
    """Refuse a non-local DSN unless ``AIDIGEST_ALLOW_REMOTE_DB=1``.

    Defaults to ``get_settings().database_url``. The message names the host only,
    never the credentials.
    """
    target = dsn if dsn is not None else get_settings().database_url
    if is_local_dsn(target) or os.environ.get("AIDIGEST_ALLOW_REMOTE_DB") == "1":
        return
    raise RemoteDatabaseRefused(_message(target))


def require_local_test_db(dsn: str) -> None:
    """Like ``require_local_db`` but with no override: tests truncate every table."""
    if not is_local_dsn(dsn):
        raise RemoteDatabaseRefused(_message(dsn))


def same_database(a: str, b: str) -> bool:
    """True when two DSNs name the same server (host and port) and database."""

    def identity(dsn: str) -> tuple[frozenset[str], str, str]:
        info = conninfo_to_dict(dsn)
        hosts = frozenset("localhost" if t in _LOOPBACK else t for t in _targets(dsn))
        return (
            hosts or frozenset({"localhost"}),
            str(info.get("port") or os.environ.get("PGPORT", "5432")),
            str(info.get("dbname") or info.get("user") or ""),
        )

    return identity(a) == identity(b)


def _message(dsn: str) -> str:
    hosts = ", ".join(t for t in _targets(dsn) if not _is_local_target(t))
    return (
        f"Refusing to use remote database host {hosts!r}. Point the DSN at a local "
        "Postgres (the test database cannot be overridden; for other code set "
        "AIDIGEST_ALLOW_REMOTE_DB=1)."
    )


def database_name_for_checkout(root: Path) -> str:
    """``aidigest_test_<dir>``: the checkout directory name, sanitised, so parallel
    worktrees never share a test database."""
    return "aidigest_test_" + re.sub(r"[^a-z0-9]", "_", root.name.lower())

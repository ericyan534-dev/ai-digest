"""Copy a recent window of production data into a local development database.

The source is opened read-only and streamed through server-side cursors in
batches; the target is upserted, so re-running is safe. Delivery and claim state
(``app_state`` keys other than the learned profile) is never copied, so a
development run cannot mistake itself for a delivered production run.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import psycopg
from psycopg import AsyncConnection, sql
from psycopg.types.json import Jsonb

from aidigest.devdb import RemoteDatabaseRefused, require_local_test_db, same_database

_APP_STATE_KEYS = ("interest_vector", "profile_override")

Row = tuple[Any, ...]


@dataclass(frozen=True)
class _Table:
    """One table's copy recipe. ``select`` yields exactly ``columns``, in order."""

    name: str
    columns: tuple[str, ...]
    key: tuple[str, ...]
    select: str
    jsonb: frozenset[str] = frozenset()
    identity: bool = False  # GENERATED ALWAYS id: keep production ids, then advance the sequence
    params: dict[str, Any] = field(default_factory=dict)


_WINDOW = "now() - make_interval(days => %(days)s)"

_TABLES: tuple[_Table, ...] = (
    _Table(
        "items",
        ("id", "source", "family", "url", "title", "author", "published_at", "fetched_at",
         "raw_text", "embedding", "metrics", "raw"),
        ("id",),
        f"SELECT id, source, family, url, title, author, published_at, fetched_at, raw_text,"
        f" embedding, metrics, raw FROM items WHERE fetched_at >= {_WINDOW} ORDER BY id",
        jsonb=frozenset({"metrics", "raw"}),
    ),
    # A representative item outside the window is not copied, so the link is dropped
    # (the column is nullable and ON DELETE SET NULL) rather than violating the FK.
    _Table(
        "stories",
        ("id", "title", "family", "representative_item_id", "embedding", "importance",
         "personal", "final_rank", "tier", "mention_count", "created_at"),
        ("id",),
        f"SELECT s.id, s.title, s.family, i.id, s.embedding, s.importance, s.personal,"
        f" s.final_rank, s.tier, s.mention_count, s.created_at FROM stories s"
        f" LEFT JOIN items i ON i.id = s.representative_item_id AND i.fetched_at >= {_WINDOW}"
        f" WHERE s.created_at >= {_WINDOW} ORDER BY s.id",
    ),
    _Table(
        "story_items",
        ("story_id", "item_id"),
        ("story_id", "item_id"),
        f"SELECT si.story_id, si.item_id FROM story_items si"
        f" JOIN stories s ON s.id = si.story_id AND s.created_at >= {_WINDOW}"
        f" JOIN items i ON i.id = si.item_id AND i.fetched_at >= {_WINDOW}"
        f" ORDER BY si.story_id, si.item_id",
    ),
    _Table(
        "digests",
        ("id", "kind", "date", "tier", "quiet", "story_ids", "content", "model", "cost_usd",
         "eval_scores", "created_at"),
        ("id",),
        f"SELECT id, kind, date, tier, quiet, story_ids, content, model, cost_usd,"
        f" eval_scores, created_at FROM digests WHERE date >= ({_WINDOW})::date ORDER BY id",
        jsonb=frozenset({"content", "eval_scores"}),
    ),
    _Table(
        "eval_runs",
        ("id", "digest_id", "judge_model", "scores", "notes", "created_at"),
        ("id",),
        f"SELECT id, digest_id, judge_model, scores, notes, created_at FROM eval_runs"
        f" WHERE created_at >= {_WINDOW} ORDER BY id",
        jsonb=frozenset({"scores"}),
        identity=True,
    ),
    _Table(
        "feedback",
        ("id", "user", "target_id", "target_kind", "signal", "value", "text", "created_at"),
        ("id",),
        f'SELECT id, "user", target_id, target_kind, signal, value, text, created_at'
        f" FROM feedback WHERE created_at >= {_WINDOW} ORDER BY id",
        identity=True,
    ),
    _Table(
        "app_state",
        ("key", "value", "updated_at"),
        ("key",),
        "SELECT key, value, updated_at FROM app_state WHERE key = ANY(%(keys)s) ORDER BY key",
        jsonb=frozenset({"value"}),
        params={"keys": list(_APP_STATE_KEYS)},
    ),
)


def _upsert_sql(table: _Table) -> sql.Composed:
    cols = sql.SQL(", ").join(sql.Identifier(c) for c in table.columns)
    marks = sql.SQL(", ").join(sql.Placeholder() for _ in table.columns)
    keys = sql.SQL(", ").join(sql.Identifier(c) for c in table.key)
    updates = [c for c in table.columns if c not in table.key]
    action: sql.Composable = (
        sql.SQL("DO UPDATE SET ")
        + sql.SQL(", ").join(
            sql.SQL("{c} = EXCLUDED.{c}").format(c=sql.Identifier(c)) for c in updates
        )
        if updates
        else sql.SQL("DO NOTHING")
    )
    overriding = sql.SQL(" OVERRIDING SYSTEM VALUE" if table.identity else "")
    return sql.SQL("INSERT INTO {t} ({cols}){ov} VALUES ({marks}) ON CONFLICT ({keys}) {action}").format(
        t=sql.Identifier(table.name), cols=cols, ov=overriding, marks=marks, keys=keys,
        action=action,
    )


def _adapt(table: _Table, row: Row) -> Row:
    """Wrap JSONB values so psycopg writes them as JSON rather than guessing."""
    return tuple(
        Jsonb(v) if col in table.jsonb and v is not None else v
        for col, v in zip(table.columns, row, strict=True)
    )


async def _advance_sequence(dst: AsyncConnection, table: _Table) -> None:
    """After inserting production ids, make the target's next generated id exceed them."""
    await dst.execute(
        sql.SQL(
            "SELECT setval(s, m) FROM (SELECT pg_get_serial_sequence({t}, 'id') AS s,"
            " max(id) AS m FROM {i}) q"
            " WHERE m IS NOT NULL AND m > COALESCE(pg_sequence_last_value(s::regclass), 0)"
        ).format(t=sql.Literal(table.name), i=sql.Identifier(table.name))
    )


async def _copy_table(
    src: AsyncConnection,
    dst: AsyncConnection,
    table: _Table,
    *,
    days: int,
    batch: int,
    keep: Callable[[Row], bool] | None = None,
    collect: Callable[[Row], None] | None = None,
) -> int:
    upsert = _upsert_sql(table)
    params = {"days": days, **table.params}
    copied = 0
    async with src.cursor(name=f"snapshot_{table.name}") as cur:
        await cur.execute(table.select, params)  # type: ignore[call-overload]
        while rows := await cur.fetchmany(batch):
            if keep is not None:
                rows = [r for r in rows if keep(r)]
            if not rows:
                continue
            async with dst.cursor() as out:
                await out.executemany(upsert, [_adapt(table, r) for r in rows])
            if collect is not None:
                for r in rows:
                    collect(r)
            copied += len(rows)
    if table.identity:
        await _advance_sequence(dst, table)
    await dst.commit()
    return copied


async def _open_source(dsn: str) -> AsyncConnection:
    """Open the source so that nothing can write through it.

    Belt and braces: the startup option may be dropped by a connection pooler, so
    every transaction is also set READ ONLY, and the server is asked to confirm.
    """
    conn = await psycopg.AsyncConnection.connect(
        dsn, options="-c default_transaction_read_only=on"
    )
    try:
        # One consistent view of the source across all tables.
        await conn.set_isolation_level(psycopg.IsolationLevel.REPEATABLE_READ)
        await conn.set_read_only(True)
        cur = await conn.execute("SHOW transaction_read_only")
        row = await cur.fetchone()
        if row is None or row[0] != "on":
            raise RuntimeError("snapshot source connection is not read-only; refusing to copy")
    except BaseException:
        await conn.close()
        raise
    return conn


async def copy_window(
    source_dsn: str, target_dsn: str, *, days: int, batch: int = 500
) -> dict[str, int]:
    """Upsert the last ``days`` days of ``source_dsn`` into the local ``target_dsn``.

    Returns the rows copied per table. The source connection is read-only and
    never written to; the target must already have the schema applied.
    """
    require_local_test_db(target_dsn)  # no AIDIGEST_ALLOW_REMOTE_DB override for a write target
    if same_database(source_dsn, target_dsn):
        raise RemoteDatabaseRefused("snapshot source and target are the same database")
    from pgvector.psycopg import register_vector_async

    digest_ids: set[str] = set()
    counts: dict[str, int] = {}
    async with (
        await _open_source(source_dsn) as src,
        await psycopg.AsyncConnection.connect(target_dsn) as dst,
    ):
        await register_vector_async(src)
        await register_vector_async(dst)
        for table in _TABLES:
            keep: Callable[[Row], bool] | None = None
            collect: Callable[[Row], None] | None = None
            if table.name == "digests":
                collect = lambda r: digest_ids.add(r[0])  # noqa: E731
            elif table.name == "eval_runs":
                # Only runs whose digest was copied (or that have none): the FK needs it.
                keep = lambda r: r[1] is None or r[1] in digest_ids  # noqa: E731
            counts[table.name] = await _copy_table(
                src, dst, table, days=days, batch=batch, keep=keep, collect=collect
            )
        await src.rollback()
    return counts

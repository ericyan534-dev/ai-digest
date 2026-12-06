"""Persistence for item facts, events, their members and keys, and decisions.

Every function takes the ``Repo`` first. Functions that change an event and its
members run in a single transaction (one ``repo.connection()`` block), so a
failure part-way leaves nothing behind.
"""

from __future__ import annotations

from collections import Counter
from datetime import datetime
from typing import TYPE_CHECKING, Any

from aidigest.db import _rows
from aidigest.db.repo import Repo
from aidigest.events import tuning
from aidigest.events.models import Decision, Event, ItemFacts, Role
from aidigest.models import Item

if TYPE_CHECKING:  # pragma: no cover - typing only
    from psycopg import AsyncConnection

_LINK_PREFIX = "link:"


# ------------------------------------------------------------------ facts
async def save_facts(repo: Repo, facts: list[ItemFacts]) -> None:
    """Insert or replace the facts for each item."""
    if not facts:
        return
    sql = """
        INSERT INTO item_facts (item_id, relevant, kind, event_type, what, entities,
                                event_date, topic, embedding, method, extracted_at)
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, now())
        ON CONFLICT (item_id) DO UPDATE SET
            relevant=EXCLUDED.relevant, kind=EXCLUDED.kind, event_type=EXCLUDED.event_type,
            what=EXCLUDED.what, entities=EXCLUDED.entities, event_date=EXCLUDED.event_date,
            topic=EXCLUDED.topic, embedding=EXCLUDED.embedding, method=EXCLUDED.method,
            extracted_at=EXCLUDED.extracted_at
    """
    async with repo.connection() as conn:
        async with conn.cursor() as cur:
            for f in facts:
                await cur.execute(
                    sql,
                    (
                        f.item_id,
                        f.relevant,
                        f.kind,
                        f.event_type,
                        f.what,
                        f.entities,
                        f.event_date,
                        f.topic,
                        _vec(f.embedding),
                        f.method,
                    ),
                )


async def get_facts(repo: Repo, item_ids: list[str]) -> dict[str, ItemFacts]:
    """Stored facts by item id; items without facts are absent."""
    if not item_ids:
        return {}
    rows = await _fetch(repo, "SELECT * FROM item_facts WHERE item_id = ANY(%s)", [item_ids])
    return {r["item_id"]: _row_to_facts(r) for r in rows}


async def items_without_facts(repo: Repo, *, since: datetime, limit: int) -> list[Item]:
    """The newest ``limit`` items published since ``since`` that have no facts yet.

    Returned oldest first among those, so reading them keeps the order things happened in; when
    there are more than ``limit``, it is the oldest that wait for the next run.
    """
    rows = await _fetch(
        repo,
        "SELECT * FROM (SELECT i.* FROM items i LEFT JOIN item_facts f ON f.item_id = i.id "
        "WHERE f.item_id IS NULL AND i.published_at >= %s "
        "ORDER BY i.published_at DESC, i.id DESC LIMIT %s) newest ORDER BY published_at, id",
        [since, limit],
    )
    return [_rows.row_to_item(r) for r in rows]


async def facts_without_embedding(
    repo: Repo, *, since: datetime, limit: int
) -> list[tuple[Item, ItemFacts]]:
    """Relevant facts with no embedding, for items published since ``since``, oldest first."""
    return await _items_with_facts(
        repo,
        "WHERE f.relevant AND f.embedding IS NULL AND i.published_at >= %s",
        [since, limit],
    )


async def failed_attempts(repo: Repo, item_ids: list[str]) -> dict[str, int]:
    """How many failed fact extractions are recorded for each item (absent: none)."""
    return await decision_counts(repo, item_ids, stage="facts", verdict="failed")


async def decision_counts(
    repo: Repo,
    subjects: list[str],
    *,
    stage: str,
    verdict: str,
    except_reason: str | None = None,
) -> dict[str, int]:
    """How many decisions with ``stage`` and ``verdict`` each subject has (absent:
    none), leaving out those whose detail ``reason`` is ``except_reason``."""
    if not subjects:
        return {}
    rows = await _fetch(
        repo,
        "SELECT subject, count(*) AS n FROM decisions "
        "WHERE stage = %s AND verdict = %s AND subject = ANY(%s) "
        "AND COALESCE(detail->>'reason', '') IS DISTINCT FROM %s GROUP BY subject",
        [stage, verdict, subjects, except_reason],
    )
    return {r["subject"]: int(r["n"]) for r in rows}


async def latest_decision(repo: Repo, subject: str, *, stage: str) -> Decision | None:
    """The most recent decision about ``subject`` at ``stage``."""
    rows = await _fetch(
        repo,
        "SELECT run_id, stage, subject, verdict, detail FROM decisions "
        "WHERE stage = %s AND subject = %s ORDER BY id DESC LIMIT 1",
        [stage, subject],
    )
    return Decision.model_validate(rows[0]) if rows else None


async def facts_without_event(
    repo: Repo, *, since: datetime, limit: int
) -> list[tuple[Item, ItemFacts]]:
    """The newest ``limit`` relevant items since ``since`` that belong to no event.

    Returned oldest first among those: event grouping depends on seeing things in the order
    they happened, and when there are more than ``limit`` it is the oldest that wait.
    """
    return await _items_with_facts(
        repo,
        "WHERE f.relevant AND i.published_at >= %s "
        "AND NOT EXISTS (SELECT 1 FROM event_items ei WHERE ei.item_id = i.id)",
        [since, limit],
        newest=True,
    )


async def _items_with_facts(
    repo: Repo, where: str, params: list[Any], *, newest: bool = False
) -> list[tuple[Item, ItemFacts]]:
    """Items joined to their facts, filtered by ``where``, oldest first, then ``LIMIT``.

    With ``newest`` the ``LIMIT`` keeps the newest rows, still returned oldest first.
    """
    inner = (
        "SELECT i.*, f.relevant AS f_relevant, f.kind AS f_kind, "
        "f.event_type AS f_event_type, f.what AS f_what, f.entities AS f_entities, "
        "f.event_date AS f_event_date, f.topic AS f_topic, f.embedding AS f_embedding, "
        "f.method AS f_method "
        "FROM items i JOIN item_facts f ON f.item_id = i.id "
    )
    sql = (
        f"SELECT * FROM ({inner}{where} ORDER BY i.published_at DESC, i.id DESC LIMIT %s) "
        "newest ORDER BY published_at, id"
        if newest
        else f"{inner}{where} ORDER BY i.published_at, i.id LIMIT %s"
    )
    rows = await _fetch(repo, sql, params)
    out: list[tuple[Item, ItemFacts]] = []
    for row in rows:
        fact_row = {k.removeprefix("f_"): row.pop(k) for k in list(row) if k.startswith("f_")}
        fact_row["item_id"] = row["id"]
        out.append((_rows.row_to_item(row), _row_to_facts(fact_row)))
    return out


async def fact_embeddings_since(repo: Repo, *, since: datetime) -> list[list[float]]:
    """Embeddings of the facts of items published since ``since``."""
    rows = await _fetch(
        repo,
        "SELECT f.embedding FROM item_facts f JOIN items i ON i.id = f.item_id "
        "WHERE f.embedding IS NOT NULL AND i.published_at >= %s",
        [since],
    )
    return [_floats(r["embedding"]) or [] for r in rows]


# ----------------------------------------------------------------- events
async def create_event(
    repo: Repo, event: Event, *, item_id: str, role: Role, keys: list[str]
) -> Event:
    """Store a new event with its first member and that member's own keys."""
    async with repo.connection() as conn:
        await conn.execute(
            """
            INSERT INTO events (id, title, event_type, topic, entities, event_date,
                                first_seen_at, last_update_at, primary_item_id,
                                parent_event_id, embedding, n_items, n_sources, status,
                                merged_into)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            """,
            (
                event.id,
                event.title,
                event.event_type,
                event.topic,
                event.entities,
                event.event_date,
                event.first_seen_at,
                event.last_update_at,
                event.primary_item_id,
                event.parent_event_id,
                _vec(event.embedding),
                event.n_items,
                event.n_sources,
                event.status,
                event.merged_into,
            ),
        )
        await conn.execute(
            "INSERT INTO event_items (event_id, item_id, role) VALUES (%s, %s, %s)",
            (event.id, item_id, role),
        )
        await _insert_keys(conn, event.id, keys)
        return await _refresh(conn, event.id)


async def attach_item(
    repo: Repo,
    event_id: str,
    item_id: str,
    role: Role,
    *,
    keys: list[str],
    added_at: datetime | None = None,
) -> bool:
    """Add an item to an event; False when it was already a member.

    ``added_at`` (default now) is the time the membership counts from; the event's
    ``last_update_at`` is the latest of these.
    """
    async with repo.connection() as conn:
        cur = await conn.execute(
            "INSERT INTO event_items (event_id, item_id, role, added_at) "
            "VALUES (%s, %s, %s, COALESCE(%s, now())) "
            "ON CONFLICT (event_id, item_id) DO NOTHING",
            (event_id, item_id, role, added_at),
        )
        if cur.rowcount == 0:
            return False
        await _insert_keys(conn, event_id, keys)
        await _refresh(conn, event_id)
    return True


async def refresh_event(repo: Repo, event_id: str) -> Event:
    """Recompute an event's aggregates from its members and return it."""
    async with repo.connection() as conn:
        return await _refresh(conn, event_id)


async def get_event(repo: Repo, event_id: str) -> Event | None:
    rows = await _fetch(repo, "SELECT * FROM events WHERE id = %s", [event_id])
    return _row_to_event(rows[0]) if rows else None


async def get_events(repo: Repo, event_ids: list[str]) -> list[Event]:
    """The events with these ids that exist, ordered by id."""
    if not event_ids:
        return []
    rows = await _fetch(repo, "SELECT * FROM events WHERE id = ANY(%s) ORDER BY id", [event_ids])
    return [_row_to_event(r) for r in rows]


async def resolve_open_event(repo: Repo, event_id: str) -> Event:
    """The open event ``event_id`` now lives in, following ``merged_into``.

    Raises LookupError when the chain ends anywhere but at an open event.
    """
    event = await get_event(repo, event_id)
    for _ in range(tuning.MAX_MERGE_HOPS):
        if event is None or event.status == "open" or event.merged_into is None:
            break
        event = await get_event(repo, event.merged_into)
    if event is None or event.status != "open":
        raise LookupError(f"event {event_id} does not resolve to an open event")
    return event


async def resolve_open_events(repo: Repo, event_ids: list[str]) -> dict[str, Event]:
    """``resolve_open_event`` for many ids, one query per step along merge chains.

    Raises LookupError when any id does not resolve to an open event.
    """
    wanted = list(dict.fromkeys(event_ids))
    current = {i: i for i in wanted}  # requested id -> id reached so far
    out: dict[str, Event] = {}
    for _ in range(tuning.MAX_MERGE_HOPS + 1):
        pending = sorted({current[i] for i in wanted if i not in out})
        if not pending:
            return out
        rows = await _fetch(repo, "SELECT * FROM events WHERE id = ANY(%s)", [pending])
        found = {r["id"]: _row_to_event(r) for r in rows}
        for i in wanted:
            if i in out:
                continue
            event = found.get(current[i])
            if event is None:
                raise LookupError(f"event {i} does not resolve to an open event")
            if event.status == "open":
                out[i] = event
            elif event.merged_into is None:
                raise LookupError(f"event {i} does not resolve to an open event")
            else:
                current[i] = event.merged_into
    raise LookupError("merge chain too long")


async def active_events(repo: Repo, *, since: datetime) -> list[Event]:
    """Open events updated since ``since``, most recently updated first."""
    rows = await _fetch(
        repo,
        "SELECT * FROM events WHERE status = 'open' AND last_update_at >= %s "
        "ORDER BY last_update_at DESC, id",
        [since],
    )
    return [_row_to_event(r) for r in rows]


async def event_for_keys(repo: Repo, keys: list[str]) -> str | None:
    """The event holding the first of ``keys`` that any event holds.

    A ``link:`` key matches the event key with the same suffix.
    """
    matches = await event_key_matches(repo, keys)
    return matches[0][1] if matches else None


async def event_key_matches(repo: Repo, keys: list[str]) -> list[tuple[str, str]]:
    """(key as given, event id) for each of ``keys`` that an event holds, in the
    order given. A ``link:`` key matches the event key with the same suffix."""
    lookup = {k: k.removeprefix(_LINK_PREFIX) for k in dict.fromkeys(keys)}
    if not lookup:
        return []
    rows = await _fetch(
        repo,
        "SELECT key, event_id FROM event_keys WHERE key = ANY(%s)",
        [sorted(set(lookup.values()))],
    )
    found = {r["key"]: str(r["event_id"]) for r in rows}
    return [(k, found[bare]) for k, bare in lookup.items() if bare in found]


async def events_for_item(repo: Repo, item_id: str) -> list[str]:
    rows = await _fetch(
        repo,
        "SELECT event_id FROM event_items WHERE item_id = %s ORDER BY added_at, event_id",
        [item_id],
    )
    return [r["event_id"] for r in rows]


async def item_events(repo: Repo, item_id: str) -> list[tuple[str, Role]]:
    """The events an item belongs to, with its role in each, earliest first."""
    rows = await _fetch(
        repo,
        "SELECT event_id, role FROM event_items WHERE item_id = %s ORDER BY added_at, event_id",
        [item_id],
    )
    return [(r["event_id"], r["role"]) for r in rows]


async def primary_whats(repo: Repo, event_ids: list[str]) -> dict[str, str]:
    """Each event's primary item's fact sentence, for events that have one."""
    if not event_ids:
        return {}
    rows = await _fetch(
        repo,
        "SELECT e.id, f.what FROM events e JOIN item_facts f ON f.item_id = e.primary_item_id "
        "WHERE e.id = ANY(%s)",
        [event_ids],
    )
    return {r["id"]: r["what"] for r in rows}


async def event_items(repo: Repo, event_id: str) -> list[tuple[str, Role]]:
    rows = await _fetch(
        repo,
        "SELECT item_id, role FROM event_items WHERE event_id = %s ORDER BY added_at, item_id",
        [event_id],
    )
    return [(r["item_id"], r["role"]) for r in rows]


async def set_parent(repo: Repo, event_id: str, parent_id: str | None) -> None:
    async with repo.connection() as conn:
        await conn.execute(
            "UPDATE events SET parent_event_id = %s WHERE id = %s", (parent_id, event_id)
        )


async def merge_events(repo: Repo, keep_id: str, drop_id: str) -> Event:
    """Fold ``drop_id`` into ``keep_id``: members, keys and child events move over."""
    if keep_id == drop_id:
        raise ValueError(f"cannot merge event {keep_id} into itself")
    async with repo.connection() as conn:
        await conn.execute(
            "INSERT INTO event_items (event_id, item_id, role, added_at) "
            "SELECT %s, item_id, role, added_at FROM event_items WHERE event_id = %s "
            "ON CONFLICT (event_id, item_id) DO NOTHING",
            (keep_id, drop_id),
        )
        await conn.execute("DELETE FROM event_items WHERE event_id = %s", (drop_id,))
        await conn.execute(
            "UPDATE event_keys SET event_id = %s WHERE event_id = %s", (keep_id, drop_id)
        )
        # The kept event cannot become its own child.
        await conn.execute(
            "UPDATE events SET parent_event_id = "
            "CASE WHEN id = %s THEN NULL ELSE %s END WHERE parent_event_id = %s",
            (keep_id, keep_id, drop_id),
        )
        await conn.execute(
            "UPDATE events SET status = 'merged', merged_into = %s, n_items = 0, "
            "n_sources = 0 WHERE id = %s",
            (keep_id, drop_id),
        )
        # One primary per event: keep the earliest-published primary member and
        # demote the others (typically the dropped event's primary) to reports.
        await conn.execute(
            """
            UPDATE event_items SET role = 'report'
            WHERE event_id = %(keep)s AND role = 'primary' AND item_id <> (
                SELECT ei.item_id FROM event_items ei JOIN items i ON i.id = ei.item_id
                WHERE ei.event_id = %(keep)s AND ei.role = 'primary'
                ORDER BY i.published_at, ei.added_at, ei.item_id LIMIT 1
            )
            """,
            {"keep": keep_id},
        )
        return await _refresh(conn, keep_id)


# -------------------------------------------------------------- decisions
async def decisions_for_stage(repo: Repo, *, stage: str) -> list[Decision]:
    """Every decision at ``stage``, oldest first."""
    rows = await _fetch(
        repo,
        "SELECT run_id, stage, subject, verdict, detail FROM decisions "
        "WHERE stage = %s ORDER BY id",
        [stage],
    )
    return [Decision.model_validate(r) for r in rows]


async def event_sources(repo: Repo, event_ids: list[str]) -> dict[str, set[str]]:
    """The sources of each event's non-recap members (events without any are absent)."""
    if not event_ids:
        return {}
    rows = await _fetch(
        repo,
        "SELECT DISTINCT ei.event_id, i.source FROM event_items ei "
        "JOIN items i ON i.id = ei.item_id "
        "WHERE ei.event_id = ANY(%s) AND ei.role <> 'recap'",
        [event_ids],
    )
    out: dict[str, set[str]] = {}
    for r in rows:
        out.setdefault(r["event_id"], set()).add(r["source"])
    return out


async def core_member_counts(repo: Repo, event_ids: list[str]) -> dict[str, int]:
    """Each event's number of members that are not recaps (absent: none)."""
    if not event_ids:
        return {}
    rows = await _fetch(
        repo,
        "SELECT event_id, count(*) AS n FROM event_items "
        "WHERE event_id = ANY(%s) AND role <> 'recap' GROUP BY event_id",
        [event_ids],
    )
    return {r["event_id"]: int(r["n"]) for r in rows}


async def log_decision(repo: Repo, decision: Decision) -> None:
    from psycopg.types.json import Jsonb

    async with repo.connection() as conn:
        await conn.execute(
            "INSERT INTO decisions (run_id, stage, subject, verdict, detail) "
            "VALUES (%s, %s, %s, %s, %s)",
            (
                decision.run_id,
                decision.stage,
                decision.subject,
                decision.verdict,
                Jsonb(decision.detail),
            ),
        )


async def recent_decisions(repo: Repo, *, stage: str | None, limit: int) -> list[Decision]:
    """The latest decisions, newest first, optionally for one stage."""
    sql = "SELECT run_id, stage, subject, verdict, detail FROM decisions"
    params: list[Any] = []
    if stage is not None:
        sql += " WHERE stage = %s"
        params.append(stage)
    sql += " ORDER BY id DESC LIMIT %s"
    params.append(limit)
    return [Decision.model_validate(r) for r in await _fetch(repo, sql, params)]


# ---------------------------------------------------------------- helpers
async def _insert_keys(conn: AsyncConnection, event_id: str, keys: list[str]) -> None:
    """Store the item's own keys for the event; ``link:`` keys name other things."""
    own = [k for k in dict.fromkeys(keys) if not k.startswith(_LINK_PREFIX)]
    if not own:
        return
    async with conn.cursor() as cur:
        await cur.executemany(
            "INSERT INTO event_keys (key, event_id) VALUES (%s, %s) "
            "ON CONFLICT (key) DO NOTHING",
            [(k, event_id) for k in own],
        )


async def _refresh(conn: AsyncConnection, event_id: str) -> Event:
    from psycopg.rows import dict_row

    async with conn.cursor(row_factory=dict_row) as cur:
        await cur.execute(
            """
            SELECT ei.item_id, ei.role, ei.added_at, i.source, i.published_at,
                   f.entities, f.embedding
            FROM event_items ei
            JOIN items i ON i.id = ei.item_id
            LEFT JOIN item_facts f ON f.item_id = ei.item_id
            WHERE ei.event_id = %s
            ORDER BY ei.added_at, ei.item_id
            """,
            (event_id,),
        )
        members = await cur.fetchall()
        # A recap's facts describe its newsletter's lead story, not this event, and
        # linking one is not news about the event: recaps count towards n_items
        # only, never the event's sources, entities, embedding, recency or primary.
        core = [m for m in members if m["role"] != "recap"]
        await cur.execute(
            "UPDATE events SET n_items = %s, n_sources = %s WHERE id = %s",
            (len(members), len({m["source"] for m in core}), event_id),
        )
        if core:
            await cur.execute(
                """
                UPDATE events SET entities = %s, last_update_at = %s, embedding = %s,
                    primary_item_id = %s
                WHERE id = %s
                """,
                (
                    _top_entities(core),
                    max(m["added_at"] for m in core),
                    _vec(_mean_embedding(core)),
                    _primary(core),
                    event_id,
                ),
            )
        await cur.execute("SELECT * FROM events WHERE id = %s", (event_id,))
        row = await cur.fetchone()
    if row is None:
        raise LookupError(f"event {event_id} does not exist")
    return _row_to_event(row)


def _top_entities(members: list[dict[str, Any]]) -> list[str]:
    """Entities across members, most frequent first, ties in order of first mention."""
    counts: Counter[str] = Counter()
    for m in members:
        counts.update(dict.fromkeys(m["entities"] or [], 1))
    return [name for name, _ in counts.most_common(tuning.EVENT_MAX_ENTITIES)]


def _mean_embedding(members: list[dict[str, Any]]) -> list[float] | None:
    import numpy as np

    vectors = [
        np.asarray(m["embedding"], dtype=float) for m in members if m["embedding"] is not None
    ]
    if not vectors:
        return None
    mean = np.mean(vectors, axis=0)
    norm = float(np.linalg.norm(mean))
    if norm == 0.0:
        return None
    return [float(x) for x in mean / norm]


def _primary(members: list[dict[str, Any]]) -> str:
    """The earliest-published primary member, else the earliest-published member."""
    primaries = [m for m in members if m["role"] == "primary"]
    pool = primaries or members
    return str(min(pool, key=lambda m: (m["published_at"], m["added_at"]))["item_id"])


def _vec(embedding: list[float] | None) -> Any:
    if embedding is None:
        return None
    from pgvector import Vector

    return Vector(embedding)


def _floats(value: Any) -> list[float] | None:
    return [float(x) for x in value] if value is not None else None


def _row_to_facts(row: dict[str, Any]) -> ItemFacts:
    return ItemFacts(
        item_id=row["item_id"],
        relevant=row["relevant"],
        kind=row["kind"],
        event_type=row["event_type"],
        what=row["what"],
        entities=list(row["entities"] or []),
        event_date=row["event_date"],
        topic=row["topic"],
        embedding=_floats(row["embedding"]),
        method=row["method"],
    )


def _row_to_event(row: dict[str, Any]) -> Event:
    return Event.model_validate(
        {
            **row,
            "entities": list(row["entities"] or []),
            "embedding": _floats(row["embedding"]),
        }
    )


async def _fetch(repo: Repo, sql: str, params: list[Any]) -> list[dict[str, Any]]:
    from psycopg.rows import dict_row

    async with repo.connection() as conn:
        async with conn.cursor(row_factory=dict_row) as cur:
            await cur.execute(sql, params)  # type: ignore[arg-type]
            return list(await cur.fetchall())

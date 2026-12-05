"""Persistence of item facts, events, their members and keys, and decisions."""

from __future__ import annotations

import math
from datetime import UTC, date, datetime, timedelta

import pytest

from aidigest.db.repo import Repo
from aidigest.events import store
from aidigest.events.models import Decision, Event, ItemFacts, new_event_id
from aidigest.models import Family, Item

NOW = datetime(2026, 12, 1, 9, 0, tzinfo=UTC)
DIM = 1536


def _unit(i: int) -> list[float]:
    vec = [0.0] * DIM
    vec[i] = 1.0
    return vec


def _item(item_id: str, *, source: str = "blog:acme", hours: int = 0) -> Item:
    return Item(
        id=item_id,
        source=source,
        family=Family.INDUSTRY,
        url=f"https://example.com/{item_id}",
        title=f"Title {item_id}",
        published_at=NOW + timedelta(hours=hours),
    )


def _event(title: str = "Acme ships Widget 2") -> Event:
    return Event(
        id=new_event_id(),
        title=title,
        event_type="product",
        topic="agents_tools",
        entities=[],
        event_date=date(2026, 12, 1),
        first_seen_at=NOW,
        last_update_at=NOW,
        primary_item_id=None,
    )


def _facts(item_id: str, *, entities: list[str], embedding: list[float] | None) -> ItemFacts:
    return ItemFacts(
        item_id=item_id,
        relevant=True,
        kind="announcement",
        event_type="product",
        what=f"Acme did {item_id}",
        entities=entities,
        topic="agents_tools",
        embedding=embedding,
    )


def test_new_event_id_shape() -> None:
    ids = {new_event_id() for _ in range(50)}
    assert len(ids) == 50
    for eid in ids:
        assert eid.startswith("ev_")
        suffix = eid.removeprefix("ev_")
        assert len(suffix) == 12
        assert all(c in "0123456789abcdef" for c in suffix)


@pytest.mark.db
async def test_facts_round_trip_with_vector(repo: Repo) -> None:
    await repo.upsert_items([_item("a"), _item("b")])
    vec = [0.5] * 4 + [0.0] * (DIM - 4)
    a = ItemFacts(
        item_id="a",
        relevant=True,
        kind="paper",
        event_type="paper",
        what="Lab X proposes Y",
        entities=["Lab X", "Y"],
        event_date=date(2026, 11, 30),
        topic="research",
        embedding=vec,
        method="rule",
    )
    b = ItemFacts(item_id="b", relevant=False, kind="other")
    await store.save_facts(repo, [a, b])

    got = await store.get_facts(repo, ["a", "b", "missing"])
    assert set(got) == {"a", "b"}
    assert got["a"].model_dump(exclude={"embedding"}) == a.model_dump(exclude={"embedding"})
    assert got["a"].embedding == pytest.approx(vec)
    assert got["b"] == b

    # Saving again replaces the stored facts.
    await store.save_facts(repo, [a.model_copy(update={"what": "Lab X proposes Z"})])
    assert (await store.get_facts(repo, ["a"]))["a"].what == "Lab X proposes Z"


@pytest.mark.db
async def test_items_without_facts(repo: Repo) -> None:
    await repo.upsert_items([_item("old", hours=-48), _item("x", hours=1), _item("y", hours=2)])
    await store.save_facts(repo, [ItemFacts(item_id="x", relevant=False, kind="other")])
    pending = await store.items_without_facts(repo, since=NOW - timedelta(hours=1), limit=10)
    assert [i.id for i in pending] == ["y"]
    assert await store.items_without_facts(repo, since=NOW - timedelta(days=3), limit=1) != []


@pytest.mark.db
async def test_create_then_attach_is_idempotent(repo: Repo) -> None:
    await repo.upsert_items([_item("a"), _item("b", source="hn")])
    ev = await store.create_event(
        repo, _event(), item_id="a", role="primary", keys=["url:https://acme.ai/w2"]
    )
    assert ev.n_items == 1
    assert ev.primary_item_id == "a"

    assert await store.attach_item(repo, ev.id, "b", "discussion", keys=[]) is True
    assert await store.attach_item(repo, ev.id, "b", "discussion", keys=[]) is False
    assert await store.event_items(repo, ev.id) == [("a", "primary"), ("b", "discussion")]
    assert await store.events_for_item(repo, "b") == [ev.id]
    refreshed = await store.get_event(repo, ev.id)
    assert refreshed is not None
    assert refreshed.n_items == 2
    assert refreshed.n_sources == 2


@pytest.mark.db
async def test_refresh_event_aggregates_members(repo: Repo) -> None:
    await repo.upsert_items(
        [
            _item("r", source="newsletter", hours=-5),
            _item("p", source="blog:acme", hours=-1),
            _item("d1", source="hn", hours=1),
            _item("d2", source="hn", hours=2),
        ]
    )
    await store.save_facts(
        repo,
        [
            _facts("r", entities=["Acme", "Other"], embedding=_unit(0)),
            _facts("p", entities=["Acme", "Widget 2"], embedding=_unit(1)),
            _facts("d1", entities=["Widget 2", "Acme"], embedding=_unit(2)),
            _facts("d2", entities=[f"E{i}" for i in range(15)], embedding=None),
        ],
    )
    ev = await store.create_event(repo, _event(), item_id="r", role="recap", keys=[])
    await store.attach_item(repo, ev.id, "p", "primary", keys=[])
    await store.attach_item(repo, ev.id, "d1", "discussion", keys=[])
    await store.attach_item(repo, ev.id, "d2", "reaction", keys=[])
    latest = datetime.now(UTC) + timedelta(days=1)
    async with repo.connection() as conn:
        await conn.execute(
            "UPDATE event_items SET added_at = %s WHERE event_id = %s AND item_id = 'd2'",
            (latest, ev.id),
        )
        # A recap linked later still does not make the event recent.
        await conn.execute(
            "UPDATE event_items SET added_at = %s WHERE event_id = %s AND item_id = 'r'",
            (latest + timedelta(days=1), ev.id),
        )

    out = await store.refresh_event(repo, ev.id)
    assert out.n_items == 4
    # The recap counts as an item only: not its source, entities, embedding or time.
    assert out.n_sources == 2
    assert out.entities[:2] == ["Acme", "Widget 2"]
    assert len(out.entities) == 12 and "Other" not in out.entities
    assert out.primary_item_id == "p"
    assert out.last_update_at == latest
    assert out.embedding is not None
    half = 1 / math.sqrt(2)
    assert out.embedding[0] == 0.0
    assert out.embedding[1] == pytest.approx(half, abs=1e-6)
    assert out.embedding[2] == pytest.approx(half, abs=1e-6)
    assert sum(x * x for x in out.embedding) == pytest.approx(1.0, abs=1e-5)
    assert await store.get_event(repo, ev.id) == out


@pytest.mark.db
async def test_primary_falls_back_to_earliest_member(repo: Repo) -> None:
    await repo.upsert_items([_item("late", hours=3), _item("early", hours=-3)])
    ev = await store.create_event(repo, _event(), item_id="late", role="report", keys=[])
    assert await store.attach_item(repo, ev.id, "early", "report", keys=[])
    got = await store.get_event(repo, ev.id)
    assert got is not None and got.primary_item_id == "early"


@pytest.mark.db
async def test_event_for_keys_matches_own_and_link_forms(repo: Repo) -> None:
    await repo.upsert_items([_item("a")])
    ev = await store.create_event(
        repo,
        _event(),
        item_id="a",
        role="primary",
        keys=["url:https://acme.ai/w2", "link:gh:acme/widget"],
    )
    assert await store.event_for_keys(repo, ["url:https://acme.ai/w2"]) == ev.id
    assert await store.event_for_keys(repo, ["link:url:https://acme.ai/w2"]) == ev.id
    # A link key of the creating item is not stored as one of the event's keys.
    assert await store.event_for_keys(repo, ["gh:acme/widget"]) is None
    assert await store.event_for_keys(repo, ["link:gh:acme/widget"]) is None
    assert await store.event_for_keys(repo, []) is None


@pytest.mark.db
async def test_active_events_and_parent(repo: Repo) -> None:
    await repo.upsert_items([_item("a"), _item("b")])
    parent = await store.create_event(repo, _event("Parent"), item_id="a", role="primary", keys=[])
    child = await store.create_event(repo, _event("Child"), item_id="b", role="primary", keys=[])
    await store.set_parent(repo, child.id, parent.id)
    got = await store.get_event(repo, child.id)
    assert got is not None and got.parent_event_id == parent.id

    async with repo.connection() as conn:
        await conn.execute(
            "UPDATE events SET last_update_at = %s WHERE id = %s",
            (NOW - timedelta(days=30), parent.id),
        )
    active = await store.active_events(repo, since=datetime.now(UTC) - timedelta(days=1))
    assert [e.id for e in active] == [child.id]
    assert await store.get_event(repo, "ev_000000000000") is None


@pytest.mark.db
async def test_merge_events_moves_members_keys_and_children(repo: Repo) -> None:
    await repo.upsert_items([_item("a"), _item("b", source="hn"), _item("c"), _item("shared")])
    keep = await store.create_event(repo, _event("Keep"), item_id="a", role="primary", keys=["k:1"])
    drop = await store.create_event(repo, _event("Drop"), item_id="b", role="report", keys=["k:2"])
    await store.attach_item(repo, keep.id, "shared", "discussion", keys=[])
    await store.attach_item(repo, drop.id, "shared", "discussion", keys=[])
    child = await store.create_event(repo, _event("Child"), item_id="c", role="primary", keys=[])
    await store.set_parent(repo, child.id, drop.id)

    await store.merge_events(repo, keep.id, drop.id)

    assert sorted(await store.event_items(repo, keep.id)) == [
        ("a", "primary"),
        ("b", "report"),
        ("shared", "discussion"),
    ]
    assert await store.event_items(repo, drop.id) == []
    assert await store.event_for_keys(repo, ["k:2"]) == keep.id
    kept = await store.get_event(repo, keep.id)
    assert kept is not None and kept.n_items == 3 and kept.n_sources == 2
    dropped = await store.get_event(repo, drop.id)
    assert dropped is not None
    assert dropped.status == "merged" and dropped.merged_into == keep.id
    moved_child = await store.get_event(repo, child.id)
    assert moved_child is not None and moved_child.parent_event_id == keep.id
    assert await store.events_for_item(repo, "shared") == [keep.id]

    with pytest.raises(ValueError):
        await store.merge_events(repo, keep.id, keep.id)


@pytest.mark.db
async def test_failed_create_leaves_no_event(repo: Repo) -> None:
    ev = _event()
    with pytest.raises(Exception):  # noqa: B017 - the FK violation's class is a driver detail
        await store.create_event(repo, ev, item_id="no-such-item", role="primary", keys=["k:x"])
    assert await store.get_event(repo, ev.id) is None
    assert await store.event_for_keys(repo, ["k:x"]) is None


@pytest.mark.db
async def test_decisions_log(repo: Repo) -> None:
    await store.log_decision(repo, Decision(stage="facts", subject="i1", verdict="failed"))
    await store.log_decision(
        repo,
        Decision(stage="attach", subject="i2", verdict="new", detail={"score": 0.4}, run_id="r1"),
    )
    latest = await store.recent_decisions(repo, stage=None, limit=10)
    assert [d.subject for d in latest] == ["i2", "i1"]
    assert latest[0].detail == {"score": 0.4} and latest[0].run_id == "r1"
    only = await store.recent_decisions(repo, stage="facts", limit=10)
    assert only == [Decision(stage="facts", subject="i1", verdict="failed")]


@pytest.mark.db
async def test_recap_is_never_primary(repo: Repo) -> None:
    await repo.upsert_items([_item("rec", source="newsletter", hours=-9), _item("rep", hours=0)])
    ev = await store.create_event(repo, _event(), item_id="rep", role="report", keys=[])
    before = await store.get_event(repo, ev.id)
    assert await store.attach_item(repo, ev.id, "rec", "recap", keys=[])
    after = await store.get_event(repo, ev.id)
    assert before is not None and after is not None
    assert after.primary_item_id == "rep"
    assert after.last_update_at == before.last_update_at
    assert after.n_items == 2 and after.n_sources == 1


@pytest.mark.db
async def test_resolve_open_event_follows_merges_and_rejects_broken_chains(repo: Repo) -> None:
    await repo.upsert_items([_item("a"), _item("b")])
    keep = await store.create_event(repo, _event(), item_id="a", role="primary", keys=[])
    drop = await store.create_event(repo, _event(), item_id="b", role="primary", keys=[])
    await store.merge_events(repo, keep.id, drop.id)
    assert (await store.resolve_open_event(repo, drop.id)).id == keep.id
    async with repo.connection() as conn:
        await conn.execute(
            "UPDATE events SET merged_into = 'ev_missing00000' WHERE id = %s", (drop.id,)
        )
    with pytest.raises(LookupError):
        await store.resolve_open_event(repo, drop.id)
    with pytest.raises(LookupError):
        await store.resolve_open_event(repo, "ev_nonexistent0")


@pytest.mark.db
async def test_resolve_open_events_in_bulk(repo: Repo) -> None:
    await repo.upsert_items([_item("a"), _item("b"), _item("c")])
    a = await store.create_event(repo, _event(), item_id="a", role="primary", keys=[])
    b = await store.create_event(repo, _event(), item_id="b", role="primary", keys=[])
    c = await store.create_event(repo, _event(), item_id="c", role="primary", keys=[])
    await store.merge_events(repo, b.id, c.id)
    await store.merge_events(repo, a.id, b.id)
    got = await store.resolve_open_events(repo, [c.id, a.id, b.id, c.id])
    assert {k: v.id for k, v in got.items()} == {c.id: a.id, a.id: a.id, b.id: a.id}
    assert await store.resolve_open_events(repo, []) == {}
    with pytest.raises(LookupError):
        await store.resolve_open_events(repo, [a.id, "ev_nonexistent0"])

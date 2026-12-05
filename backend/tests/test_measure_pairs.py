"""Grouping quality from sampled item pairs, and the events pipeline as the harness sees it."""

from __future__ import annotations

import math
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest

from aidigest.db.repo import Repo
from aidigest.events import store
from aidigest.events.models import Event, ItemFacts, Role
from aidigest.measure import pairs
from aidigest.measure.pairs import LabelledPair, Pair
from aidigest.measure.views import EventsView
from aidigest.models import Family, Item
from tests.events_fakes import FakeLLM

NOW = datetime.now(UTC).replace(microsecond=0)
DIM = 1536


def _vec(*weights: tuple[int, float]) -> list[float]:
    vec = [0.0] * DIM
    for i, w in weights:
        vec[i] = w
    norm = math.sqrt(sum(x * x for x in vec))
    return [x / norm for x in vec]


async def _add(
    repo: Repo,
    item_id: str,
    *,
    embedding: list[float] | None = None,
    relevant: bool = True,
    facts: bool = True,
    published: datetime = NOW,
    fetched: datetime | None = None,
) -> None:
    item = Item(
        id=item_id,
        source="rss:news",
        family=Family.INDUSTRY,
        title=f"Title {item_id}",
        published_at=published,
        fetched_at=fetched or published,
        raw_text=f"Body {item_id}",
    )
    await repo.upsert_items([item])
    if facts:
        await store.save_facts(
            repo,
            [
                ItemFacts(
                    item_id=item_id,
                    relevant=relevant,
                    kind="report",
                    what=f"Fact {item_id}.",
                    entities=[f"Ent {item_id}"],
                    event_date=published.date(),
                    embedding=embedding,
                )
            ],
        )


async def _event(
    repo: Repo, name: str, members: list[tuple[str, Role]], *, seen: datetime = NOW
) -> str:
    first, role = members[0]
    ev = await store.create_event(
        repo,
        Event(
            id=f"ev_{name:0>12}",
            title=f"Event {name}",
            event_type="product",
            topic="models",
            entities=[],
            event_date=seen.date(),
            first_seen_at=seen,
            last_update_at=seen,
            primary_item_id=None,
        ),
        item_id=first,
        role=role,
        keys=[],
    )
    for item_id, r in members[1:]:
        await store.attach_item(repo, ev.id, item_id, r, keys=[])
    return ev.id


@pytest.fixture
async def grouped(repo: Repo) -> Repo:
    """Event x holds x1..x3 and a recap; event y holds y1, y2."""
    await _add(repo, "x1", embedding=_vec((0, 1.0)))
    await _add(repo, "x2", embedding=_vec((0, 1.0), (1, 0.2)))  # close to x1
    await _add(repo, "x3", embedding=_vec((0, 0.3), (2, 1.0)))  # far from both
    await _add(repo, "xr", embedding=_vec((7, 1.0)))
    await _add(repo, "y1", embedding=_vec((0, 1.0), (3, 0.1)))  # very close to x1
    await _add(repo, "y2", embedding=_vec((5, 1.0)))  # unlike y1: the weakest pair
    await _event(repo, "x", [("x1", "primary"), ("x2", "report"), ("x3", "report"),
                             ("xr", "recap")])  # fmt: skip
    await _event(repo, "y", [("y1", "primary"), ("y2", "report")])
    return repo


# ------------------------------------------------------------------ sampling
@pytest.mark.db
async def test_sampling_prefers_boundary_pairs(grouped: Repo) -> None:
    since = NOW - timedelta(days=1)
    got = await pairs.sample_pairs(grouped, since=since, n_same=1, n_cross=1)
    same = [p for p in got if p.same_event]
    cross = [p for p in got if not p.same_event]
    # The least similar pair inside one event, the most similar across events.
    assert [(p.item_a, p.item_b) for p in same] == [("y1", "y2")]
    assert [(p.item_a, p.item_b) for p in cross] == [("x1", "y1")]
    assert cross[0].cosine is not None and cross[0].cosine > 0.99

    every = await pairs.sample_pairs(grouped, since=since, n_same=100, n_cross=100)
    assert all("xr" not in (p.item_a, p.item_b) for p in every)
    assert sum(p.same_event for p in every) == 4  # three pairs in x, one in y
    assert sum(not p.same_event for p in every) == 6


@pytest.mark.db
async def test_sampling_is_deterministic_for_a_seed(grouped: Repo) -> None:
    since = NOW - timedelta(days=1)
    first = await pairs.sample_pairs(grouped, since=since, n_same=2, n_cross=3, seed=11)
    again = await pairs.sample_pairs(grouped, since=since, n_same=2, n_cross=3, seed=11)
    assert first == again
    assert len(first) == 5


# ------------------------------------------------------------------ labelling
@pytest.mark.db
async def test_label_pairs(grouped: Repo) -> None:
    def reply(prompt: str) -> Any:
        if "Fact x3." in prompt:
            return "not json"
        return {"same": "Fact y1." not in prompt}

    llm = FakeLLM({"event_assign_retry": reply})
    sampled = [
        Pair(item_a="x1", item_b="x2", same_event=True, cosine=0.9),
        Pair(item_a="x2", item_b="x3", same_event=True, cosine=0.2),
        Pair(item_a="x1", item_b="y1", same_event=False, cosine=0.99),
    ]
    labelled = await pairs.label_pairs(grouped, sampled, llm=llm)
    assert [p.label for p in labelled] == [True, None, False]
    assert [(p.item_a, p.item_b) for p in labelled] == [("x1", "x2"), ("x2", "x3"), ("x1", "y1")]
    assert llm.calls == {"event_assign_retry": 3}
    prompt = next(p for p in llm.prompts["event_assign_retry"] if "Fact y1." in p)
    assert "Fact x1." in prompt and "Ent y1" in prompt and NOW.date().isoformat() in prompt


# ------------------------------------------------------------------ rates
def _lp(same_event: bool, label: bool | None) -> LabelledPair:
    return LabelledPair(item_a="a", item_b="b", same_event=same_event, cosine=None, label=label)


def test_quality_rates() -> None:
    labelled = [
        _lp(True, True), _lp(True, False), _lp(True, True), _lp(True, None),
        _lp(False, False), _lp(False, True), _lp(False, None),
    ]  # fmt: skip
    q = pairs.quality(labelled)
    assert q.false_merge_rate == pytest.approx(1 / 3)
    assert q.split_rate == pytest.approx(1 / 2)
    assert (q.n_same, q.n_cross) == (3, 2)


def test_quality_with_nothing_labelled() -> None:
    q = pairs.quality([_lp(True, None), _lp(False, None)])
    assert (q.false_merge_rate, q.split_rate, q.n_same, q.n_cross) == (None, None, 0, 0)
    assert pairs.quality([]).false_merge_rate is None


# ------------------------------------------------------------------ the view
@pytest.mark.db
async def test_events_view_stages(repo: Repo) -> None:
    start, end = NOW - timedelta(days=2), NOW
    old = NOW - timedelta(days=5)
    # Published inside the window but fetched (backfilled) after it.
    await _add(repo, "in_ev", embedding=_vec((0, 1.0)), published=NOW - timedelta(days=1),
               fetched=NOW + timedelta(hours=3))  # fmt: skip
    await _add(repo, "loose", published=NOW - timedelta(hours=5))
    await _add(repo, "junk", relevant=False, published=NOW - timedelta(hours=4))
    await _add(repo, "bare", facts=False, published=NOW - timedelta(hours=3))
    await _add(repo, "ancient", published=old)
    await _add(repo, "gone", embedding=_vec((1, 1.0)), published=NOW - timedelta(hours=2))
    await _add(repo, "kept", embedding=_vec((1, 1.0)), published=NOW - timedelta(hours=2))

    ev = await _event(repo, "e", [("in_ev", "primary")], seen=NOW - timedelta(days=1))
    await _event(repo, "old", [("ancient", "primary")], seen=old)
    keep = await _event(repo, "k", [("kept", "report")], seen=NOW - timedelta(hours=2))
    drop = await _event(repo, "d", [("gone", "report")], seen=NOW - timedelta(hours=2))
    await store.merge_events(repo, keep, drop)

    view = EventsView(repo)
    assert view.name == "events"
    pool = await view.pool(start=start, end=end)
    assert [c.key for c in pool] == ["in_ev", "loose", "junk", "bare", "gone", "kept"]
    assert pool[0].at == NOW - timedelta(days=1)

    stages = await view.stages(start=start, end=end)
    assert set(stages) == {"relevant", "in_event", "event"}
    assert [c.key for c in stages["relevant"]] == ["in_ev", "loose", "gone", "kept"]
    assert [c.key for c in stages["in_event"]] == ["in_ev", "gone", "kept"]
    assert stages["in_event"][0].at == NOW - timedelta(days=1)
    events = {c.key: c for c in stages["event"]}
    assert set(events) == {ev, keep}
    assert events[ev].title == "Event e"
    assert events[ev].text == "Fact in_ev."
    assert events[ev].at == NOW - timedelta(days=1)
    assert events[ev].embedding is not None and events[ev].embedding[0] == pytest.approx(1.0)
    assert await view.issues(start=start, end=end) == []

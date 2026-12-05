"""Finding and merging events that turned out to be the same occurrence."""

from __future__ import annotations

import math
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest

from aidigest.db.repo import Repo
from aidigest.events import consolidate, store
from aidigest.events.models import Event, ItemFacts
from aidigest.llm.ledger import run_scope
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


async def _event(
    repo: Repo, name: str, *, days_ago: float, embedding: list[float], entities: list[str]
) -> str:
    """An open event with one member whose facts carry ``embedding`` and ``entities``."""
    seen = NOW - timedelta(days=days_ago)
    item = Item(
        id=f"item-{name}",
        source="rss:news",
        family=Family.INDUSTRY,
        title=f"Title {name}",
        published_at=seen,
    )
    await repo.upsert_items([item])
    await store.save_facts(
        repo,
        [
            ItemFacts(
                item_id=item.id,
                relevant=True,
                kind="announcement",
                what=f"Fact sentence {name}.",
                entities=entities,
                embedding=embedding,
            )
        ],
    )
    event = Event(
        id=f"ev_{name.lower():0>12}",
        title=f"Title {name}",
        event_type="product",
        topic="agents_tools",
        entities=entities,
        event_date=seen.date(),
        first_seen_at=seen,
        last_update_at=seen,
        primary_item_id=None,
    )
    created = await store.create_event(repo, event, item_id=item.id, role="primary", keys=[])
    return created.id


@pytest.mark.db
async def test_merge_pairs_need_cosine_entity_and_date(repo: Repo) -> None:
    a = await _event(repo, "a", days_ago=2, embedding=_vec((0, 1.0)), entities=["Acme", "Widget"])
    b = await _event(repo, "b", days_ago=1, embedding=_vec((0, 1.0), (1, 0.3)), entities=["ACME Inc."])
    # Similar but no shared entity.
    await _event(repo, "c", days_ago=0, embedding=_vec((0, 1.0)), entities=["Other"])
    # Shared entity but dissimilar.
    await _event(repo, "d", days_ago=0, embedding=_vec((5, 1.0)), entities=["Acme"])
    # Similar and shared, but first seen more than seven days from the others.
    await _event(repo, "e", days_ago=10, embedding=_vec((0, 1.0)), entities=["Acme"])

    pairs = await consolidate.find_merge_pairs(repo, since=NOW - timedelta(days=30), mean=None)
    assert pairs == [(a, b)]

    # A merged event is no longer a candidate.
    await store.merge_events(repo, a, b)
    assert await consolidate.find_merge_pairs(repo, since=NOW - timedelta(days=30), mean=None) == []


@pytest.mark.db
async def test_merge_pairs_use_the_centred_cosine(repo: Repo) -> None:
    # Raw cosine 0.98, but both lean the same way as the corpus mean.
    await _event(repo, "a", days_ago=1, embedding=_vec((0, 1.0), (1, 0.2)), entities=["Acme"])
    await _event(repo, "b", days_ago=0, embedding=_vec((0, 1.0), (2, 0.2)), entities=["Acme"])
    since = NOW - timedelta(days=30)
    assert len(await consolidate.find_merge_pairs(repo, since=since, mean=None)) == 1
    assert await consolidate.find_merge_pairs(repo, since=since, mean=_vec((0, 1.0))) == []


def _verdicts(by_title: dict[str, Any]) -> Any:
    def reply(prompt: str) -> Any:
        for title, answer in by_title.items():
            if title in prompt:
                return answer
        return {"same": True}

    return reply


@pytest.mark.db
async def test_consolidate_merges_confirmed_pairs_only(repo: Repo) -> None:
    acme = ["Acme"]
    a = await _event(repo, "a", days_ago=2, embedding=_vec((0, 1.0)), entities=acme)
    b = await _event(repo, "b", days_ago=1, embedding=_vec((0, 1.0)), entities=acme)
    g = await _event(repo, "g", days_ago=2, embedding=_vec((3, 1.0)), entities=["Gee"])
    h = await _event(repo, "h", days_ago=1, embedding=_vec((3, 1.0)), entities=["Gee"])
    i = await _event(repo, "i", days_ago=2, embedding=_vec((4, 1.0)), entities=["Eye"])
    j = await _event(repo, "j", days_ago=1, embedding=_vec((4, 1.0)), entities=["Eye"])

    llm = FakeLLM({"consolidate": _verdicts({"Title g": {"same": False}, "Title i": "garbage"})})
    with run_scope("cons-1"):
        counts = await consolidate.consolidate(repo, llm=llm, since=NOW - timedelta(days=30))

    assert counts == {"checked": 3, "merged": 1}
    assert llm.calls == {"consolidate": 3}
    dropped = await store.get_event(repo, b)
    assert dropped is not None and (dropped.status, dropped.merged_into) == ("merged", a)
    assert await store.event_items(repo, a) == [("item-a", "primary"), ("item-b", "primary")]
    for kept in (g, h, i, j):
        ev = await store.get_event(repo, kept)
        assert ev is not None and ev.status == "open"

    decisions = await store.recent_decisions(repo, stage="consolidate", limit=10)
    by_subject = {d.subject: d for d in decisions}
    assert by_subject[b].verdict == "merged" and by_subject[b].detail["keep"] == a
    assert by_subject[h].verdict == "kept_apart"
    assert by_subject[j].verdict == "unusable"
    assert {d.run_id for d in decisions} == {"cons-1"}

    prompt = next(p for p in llm.prompts["consolidate"] if "Title a" in p)
    assert "Fact sentence a." in prompt and "Fact sentence b." in prompt


@pytest.mark.db
async def test_consolidate_follows_earlier_merges(repo: Repo) -> None:
    k = await _event(repo, "k", days_ago=3, embedding=_vec((0, 1.0)), entities=["Acme"])
    await _event(repo, "l", days_ago=2, embedding=_vec((0, 1.0)), entities=["Acme"])
    await _event(repo, "m", days_ago=1, embedding=_vec((0, 1.0)), entities=["Acme"])
    # Something else in the corpus, so the centred vectors of k, l and m are not zero.
    z = await _event(repo, "z", days_ago=1, embedding=_vec((9, 1.0)), entities=["Zed"])
    llm = FakeLLM({"consolidate": {"same": True}})
    counts = await consolidate.consolidate(repo, llm=llm, since=NOW - timedelta(days=30))
    # k-l and k-m merge; l-m then resolves to k-k and is not asked.
    assert counts == {"checked": 2, "merged": 2}
    assert len(await store.event_items(repo, k)) == 3
    open_ids = {e.id for e in await store.active_events(repo, since=NOW - timedelta(days=30))}
    assert open_ids == {k, z}

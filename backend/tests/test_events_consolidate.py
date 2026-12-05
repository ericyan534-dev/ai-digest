"""Finding and merging events that turned out to be the same occurrence."""

from __future__ import annotations

import math
from datetime import UTC, datetime, timedelta
from typing import Any

import httpx
import pytest

from aidigest.db.repo import Repo
from aidigest.events import consolidate, store
from aidigest.events.models import Event, ItemFacts
from aidigest.llm.ledger import run_scope
from aidigest.models import Family, Item
from tests.events_fakes import FakeLLM, http_status_error

NOW = datetime.now(UTC).replace(microsecond=0)
DIM = 1536


def _vec(*weights: tuple[int, float]) -> list[float]:
    vec = [0.0] * DIM
    for i, w in weights:
        vec[i] = w
    norm = math.sqrt(sum(x * x for x in vec))
    return [x / norm for x in vec]


async def _event(
    repo: Repo,
    name: str,
    *,
    days_ago: float,
    embedding: list[float],
    entities: list[str],
    keys: list[str] | None = None,
    parent: str | None = None,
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
        parent_event_id=parent,
    )
    created = await store.create_event(
        repo, event, item_id=item.id, role="primary", keys=keys or []
    )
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
    # The merged event keeps one primary; the dropped event's primary is a report.
    assert await store.event_items(repo, a) == [("item-a", "primary"), ("item-b", "report")]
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


@pytest.mark.db
async def test_a_parent_and_its_follow_up_never_merge(repo: Repo) -> None:
    parent = await _event(repo, "p", days_ago=2, embedding=_vec((0, 1.0)), entities=["Acme"])
    await _event(repo, "f", days_ago=1, embedding=_vec((0, 1.0)), entities=["Acme"],
                 parent=parent)  # fmt: skip
    await _event(repo, "z", days_ago=1, embedding=_vec((9, 1.0)), entities=["Zed"])
    llm = FakeLLM({"consolidate": {"same": True}})
    counts = await consolidate.consolidate(repo, llm=llm, since=NOW - timedelta(days=30))
    assert counts == {"checked": 0, "merged": 0}
    assert sum(llm.calls.values()) == 0


@pytest.mark.db
async def test_a_chain_is_checked_again_after_each_merge(repo: Repo) -> None:
    # a-b and b-c are within seven days; a-c are not.
    a = await _event(repo, "a", days_ago=9, embedding=_vec((0, 1.0)), entities=["Acme"])
    b = await _event(repo, "b", days_ago=4, embedding=_vec((0, 1.0)), entities=["Acme"])
    c = await _event(repo, "c", days_ago=0, embedding=_vec((0, 1.0)), entities=["Acme"])
    await _event(repo, "z", days_ago=1, embedding=_vec((9, 1.0)), entities=["Zed"])
    since = NOW - timedelta(days=30)
    assert await consolidate.find_merge_pairs(repo, since=since, mean=None) == [(a, b), (b, c)]

    llm = FakeLLM({"consolidate": {"same": True}})
    counts = await consolidate.consolidate(repo, llm=llm, since=since)
    # After b folds into a, b-c becomes a-c, which fails the date rule.
    assert counts == {"checked": 1, "merged": 1}
    still = await store.get_event(repo, c)
    assert still is not None and still.status == "open"


@pytest.mark.db
async def test_a_kept_apart_pair_waits_for_new_members(repo: Repo) -> None:
    a = await _event(repo, "a", days_ago=2, embedding=_vec((0, 1.0)), entities=["Acme"])
    b = await _event(repo, "b", days_ago=1, embedding=_vec((0, 1.0)), entities=["Acme"])
    await _event(repo, "z", days_ago=1, embedding=_vec((9, 1.0)), entities=["Zed"])
    since = NOW - timedelta(days=30)

    no = FakeLLM({"consolidate": {"same": False}})
    assert await consolidate.consolidate(repo, llm=no, since=since) == {"checked": 1, "merged": 0}
    again = FakeLLM({"consolidate": {"same": True}})
    assert await consolidate.consolidate(repo, llm=again, since=since) == {"checked": 0, "merged": 0}
    assert await consolidate.plan_merges(repo, since=since) == []

    # A new member on one side makes the pair worth asking about again.
    extra = Item(id="item-extra", source="hn", family=Family.COMMUNITY, title="Extra",
                 published_at=NOW)  # fmt: skip
    await repo.upsert_items([extra])
    await store.attach_item(repo, b, "item-extra", "discussion", keys=[])
    planned = await consolidate.plan_merges(repo, since=since)
    assert [(p.keep.id, p.drop.id) for p in planned] == [(a, b)]
    assert await consolidate.consolidate(repo, llm=again, since=since) == {"checked": 1, "merged": 1}
    assert again.calls == {"consolidate": 1}

    decisions = await store.recent_decisions(repo, stage="consolidate", limit=10)
    merged = next(d for d in decisions if d.verdict == "merged")
    assert merged.detail["shared_entities"] == ["acme"]
    assert merged.detail["titles"] == {a: "Title a", b: "Title b"}
    assert merged.run_id.startswith("consolidate-")


@pytest.mark.db
async def test_entity_names_match_across_spacing_and_hyphens(repo: Repo) -> None:
    a = await _event(repo, "a", days_ago=1, embedding=_vec((0, 1.0)), entities=["OpenAI"])
    b = await _event(repo, "b", days_ago=0, embedding=_vec((0, 1.0)), entities=["Open AI"])
    c = await _event(repo, "c", days_ago=0, embedding=_vec((4, 1.0)), entities=["Deep-Mind"])
    d = await _event(repo, "d", days_ago=1, embedding=_vec((4, 1.0)), entities=["DeepMind"])
    pairs = await consolidate.find_merge_pairs(repo, since=NOW - timedelta(days=30), mean=None)
    assert sorted(pairs) == sorted([(a, b), (d, c)])


@pytest.mark.db
async def test_a_recap_link_does_not_reopen_a_kept_apart_pair(repo: Repo) -> None:
    await _event(repo, "a", days_ago=2, embedding=_vec((0, 1.0)), entities=["Acme"])
    b = await _event(repo, "b", days_ago=1, embedding=_vec((0, 1.0)), entities=["Acme"])
    await _event(repo, "z", days_ago=1, embedding=_vec((9, 1.0)), entities=["Zed"])
    since = NOW - timedelta(days=30)
    no = FakeLLM({"consolidate": {"same": False}})
    assert await consolidate.consolidate(repo, llm=no, since=since) == {"checked": 1, "merged": 0}

    recap = Item(id="item-recap", source="smol.ai", family=Family.META, title="Weekly roundup",
                 published_at=NOW)  # fmt: skip
    await repo.upsert_items([recap])
    await store.attach_item(repo, b, "item-recap", "recap", keys=[])
    assert await consolidate.plan_merges(repo, since=since) == []


@pytest.mark.db
async def test_a_forbidden_model_call_stops_consolidation(repo: Repo) -> None:
    await _event(repo, "a", days_ago=2, embedding=_vec((0, 1.0)), entities=["Acme"])
    await _event(repo, "b", days_ago=1, embedding=_vec((0, 1.0)), entities=["Acme"])
    await _event(repo, "z", days_ago=1, embedding=_vec((9, 1.0)), entities=["Zed"])
    llm = FakeLLM({"consolidate": http_status_error(403)})
    with pytest.raises(httpx.HTTPStatusError):
        await consolidate.consolidate(repo, llm=llm, since=NOW - timedelta(days=30))


@pytest.mark.db
async def test_a_busy_model_skips_the_pair_until_the_next_run(repo: Repo) -> None:
    a = await _event(repo, "a", days_ago=2, embedding=_vec((0, 1.0)), entities=["Acme"])
    b = await _event(repo, "b", days_ago=1, embedding=_vec((0, 1.0)), entities=["Acme"])
    await _event(repo, "z", days_ago=1, embedding=_vec((9, 1.0)), entities=["Zed"])
    since = NOW - timedelta(days=30)
    busy = FakeLLM({"consolidate": http_status_error(503)})
    assert await consolidate.consolidate(repo, llm=busy, since=since) == {"checked": 0, "merged": 0}
    (failed,) = await store.recent_decisions(repo, stage="consolidate", limit=5)
    assert (failed.subject, failed.verdict) == (b, "failed")
    assert [(p.keep.id, p.drop.id) for p in await consolidate.plan_merges(repo, since=since)] == [
        (a, b)
    ]

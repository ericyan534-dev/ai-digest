"""Grouping quality from sampled item pairs, and the events pipeline as the harness sees it."""

from __future__ import annotations

import json
import math
from collections import Counter
from datetime import UTC, datetime, timedelta
from typing import Any

import httpx
import pytest

from aidigest.db.repo import Repo
from aidigest.events import store, tuning
from aidigest.events.candidates import centred_cosine, corpus_mean
from aidigest.events.models import Event, ItemFacts, Role
from aidigest.llm.ledger import BudgetExceeded
from aidigest.measure import pairs
from aidigest.measure.pairs import LabelledPair, Pair
from aidigest.measure.views import EventsView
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
    """Event x holds x1..x4 (x4 without an embedding) and a recap; event y holds y1,
    y2; event big holds eight items."""
    await _add(repo, "x1", embedding=_vec((0, 1.0)))
    await _add(repo, "x2", embedding=_vec((0, 1.0), (1, 0.2)))
    await _add(repo, "x3", embedding=_vec((0, 0.3), (2, 1.0)))
    await _add(repo, "x4")
    await _add(repo, "xr", embedding=_vec((7, 1.0)))
    await _add(repo, "y1", embedding=_vec((0, 1.0), (3, 0.1)))
    await _add(repo, "y2", embedding=_vec((5, 1.0)))
    for k in range(8):
        await _add(repo, f"b{k}", embedding=_vec((10 + k, 1.0), (30, 0.5 + k / 10)))
    await _event(repo, "x", [("x1", "primary"), ("x2", "report"), ("x3", "report"),
                             ("x4", "report"), ("xr", "recap")])  # fmt: skip
    await _event(repo, "y", [("y1", "primary"), ("y2", "report")])
    await _event(repo, "big", [("b0", "primary")] + [(f"b{k}", "report") for k in range(1, 8)])
    return repo


EVENT_OF = {**{f"x{k}": "x" for k in range(1, 5)}, "y1": "y", "y2": "y",
            **{f"b{k}": "big" for k in range(8)}}  # fmt: skip


async def _centred(repo: Repo) -> Any:
    mean = corpus_mean(
        await store.fact_embeddings_since(repo, since=datetime.now(UTC) - timedelta(days=30))
    )
    facts = await store.get_facts(repo, list(EVENT_OF))

    def cos(a: str, b: str) -> float | None:
        return centred_cosine(facts[a].embedding, facts[b].embedding, mean)

    return cos


def _pairs_touching(sample: list[Pair], event: str) -> int:
    return sum(1 for p in sample if event in (EVENT_OF[p.item_a], EVENT_OF[p.item_b]))


# ------------------------------------------------------------------ sampling
@pytest.mark.db
async def test_sampling_strata_and_boundary_order(grouped: Repo) -> None:
    since = NOW - timedelta(days=1)
    got = await pairs.sample_pairs(grouped, since=since, n_same=4, n_cross=4)
    strata = Counter((p.same_event, p.stratum) for p in got)
    assert strata == {(True, "boundary"): 2, (True, "uniform"): 2,
                      (False, "boundary"): 2, (False, "uniform"): 2}  # fmt: skip
    assert all("xr" not in (p.item_a, p.item_b) for p in got)

    cos = await _centred(grouped)
    same_boundary = [p for p in got if p.same_event and p.stratum == "boundary"]
    # Pairs without a cosine (x4 has no embedding) are the most doubtful.
    assert same_boundary[0].cosine is None and "x4" in (same_boundary[0].item_a,
                                                          same_boundary[0].item_b)
    cross_boundary = [p for p in got if not p.same_event and p.stratum == "boundary"]
    every_cross = [
        cos(a, b) for a in EVENT_OF for b in EVENT_OF
        if a < b and EVENT_OF[a] != EVENT_OF[b] and cos(a, b) is not None
    ]  # fmt: skip
    assert cross_boundary[0].cosine == pytest.approx(max(every_cross))
    for p in got:
        expected = cos(p.item_a, p.item_b)
        assert (p.cosine is None) == (expected is None)
        if expected is not None:
            assert p.cosine == pytest.approx(expected)


@pytest.mark.db
async def test_only_the_boundary_stratum_is_capped(grouped: Repo) -> None:
    got = await pairs.sample_pairs(grouped, since=NOW - timedelta(days=1), n_same=100, n_cross=100)
    for same_event in (True, False):
        part = [p for p in got if p.same_event == same_event and p.stratum == "boundary"]
        for event in ("x", "y", "big"):
            assert _pairs_touching(part, event) <= tuning.PAIR_EVENT_CAP
    # The uniform stratum is a plain random sample: with a large quota it takes every
    # same-event pair, all 28 of the big event's included.
    uniform_same = [p for p in got if p.same_event and p.stratum == "uniform"]
    assert len(uniform_same) == 35
    assert _pairs_touching(uniform_same, "big") == 28


@pytest.mark.db
async def test_sampling_is_deterministic_and_the_seed_matters(grouped: Repo) -> None:
    since = NOW - timedelta(days=1)
    first = await pairs.sample_pairs(grouped, since=since, n_same=4, n_cross=4, seed=11)
    again = await pairs.sample_pairs(grouped, since=since, n_same=4, n_cross=4, seed=11)
    assert first == again
    uniform = set()
    for seed in range(12):
        sample = await pairs.sample_pairs(grouped, since=since, n_same=4, n_cross=4, seed=seed)
        uniform.add(tuple((p.item_a, p.item_b) for p in sample if p.stratum == "uniform"))
    assert len(uniform) > 1


@pytest.mark.db
async def test_population(grouped: Repo) -> None:
    pop = await pairs.pair_population(grouped, since=NOW - timedelta(days=1))
    same = 6 + 1 + 28  # x has four non-recap members, y two, big eight
    assert pop == pairs.Population(same_pairs=same, cross_pairs=14 * 13 // 2 - same)


# ------------------------------------------------------------------ labelling
@pytest.mark.db
async def test_label_pairs(grouped: Repo) -> None:
    long_text = "Opening line. " + "z" * 2000
    await grouped.upsert_items(
        [Item(id="x1", source="rss:news", family=Family.INDUSTRY, title="Title x1",
              published_at=NOW, raw_text="snippet", full_text=long_text)]
    )  # fmt: skip

    def reply(prompt: str) -> Any:
        if "Fact x3." in prompt:
            return "not json"
        if "Fact y2." in prompt:
            return httpx.ConnectError("connection reset")
        return {"same": "Fact y1." not in prompt}

    llm = FakeLLM({"event_assign_retry": reply})
    sampled = [
        Pair(item_a="x1", item_b="x2", same_event=True, cosine=0.9),
        Pair(item_a="x2", item_b="x3", same_event=True, cosine=0.2),
        Pair(item_a="x1", item_b="y1", same_event=False, cosine=0.99, stratum="uniform"),
        Pair(item_a="x1", item_b="y2", same_event=False, cosine=0.1),
    ]
    labelled = await pairs.label_pairs(grouped, sampled, llm=llm)
    assert [p.label for p in labelled] == [True, None, False, None]
    assert [p.stratum for p in labelled] == ["boundary", "boundary", "uniform", "boundary"]
    assert llm.calls == {"event_assign_retry": 4}
    prompt = next(p for p in llm.prompts["event_assign_retry"] if "Fact y1." in p)
    assert "title: Title x1" in prompt and "source: rss:news" in prompt
    assert "Opening line. " + "z" * (tuning.PAIR_TEXT_CHARS - 14) in prompt
    assert "z" * (tuning.PAIR_TEXT_CHARS - 13) not in prompt
    assert "snippet" not in prompt
    assert "summary: Fact x1." in prompt and "text: Body y1" in prompt
    assert f"published: {NOW.date().isoformat()}" in prompt


@pytest.mark.db
@pytest.mark.parametrize(
    "failure",
    [KeyError("unknown LLM stage 'event_assign_retry'"), RuntimeError("GEMINI_API_KEY is empty")],
)
async def test_label_pairs_raises_configuration_errors(grouped: Repo, failure: Exception) -> None:
    llm = FakeLLM({"event_assign_retry": failure})
    with pytest.raises(type(failure)):
        await pairs.label_pairs(
            grouped, [Pair(item_a="x1", item_b="x2", same_event=True, cosine=None)], llm=llm
        )


@pytest.mark.db
async def test_label_pairs_tolerates_a_body_that_is_not_json(grouped: Repo) -> None:
    llm = FakeLLM({"event_assign_retry": json.JSONDecodeError("Expecting value", "<html>", 0)})
    labelled = await pairs.label_pairs(
        grouped, [Pair(item_a="x1", item_b="x2", same_event=True, cosine=None)], llm=llm
    )
    assert [p.label for p in labelled] == [None]


@pytest.mark.db
async def test_label_pairs_stops_when_the_budget_is_spent(grouped: Repo) -> None:
    llm = FakeLLM({"event_assign_retry": BudgetExceeded("daily budget used up")})
    with pytest.raises(BudgetExceeded):
        await pairs.label_pairs(
            grouped, [Pair(item_a="x1", item_b="x2", same_event=True, cosine=None)], llm=llm
        )


# ------------------------------------------------------------------ rates
def _lp(same_event: bool, label: bool | None, stratum: str = "boundary") -> LabelledPair:
    return LabelledPair(item_a="a", item_b="b", same_event=same_event, cosine=None,
                        label=label, stratum=stratum)  # type: ignore[arg-type]


def test_wilson_interval() -> None:
    assert pairs.wilson(0, 0) is None
    low, high = pairs.wilson(0, 75) or (None, None)
    assert low == 0.0 and high == pytest.approx(0.0487, abs=1e-4)
    low, high = pairs.wilson(5, 10) or (None, None)
    assert (low, high) == (pytest.approx(0.2366, abs=1e-4), pytest.approx(0.7634, abs=1e-4))


def test_headline_comes_from_the_uniform_stratum_only() -> None:
    labelled = [
        _lp(True, True), _lp(True, False), _lp(True, False), _lp(True, None),
        _lp(False, True), _lp(False, True), _lp(False, None),
        _lp(True, True, "uniform"), _lp(True, True, "uniform"),
        _lp(False, False, "uniform"), _lp(False, False, "uniform"), _lp(False, True, "uniform"),
        _lp(False, False, "uniform"),
    ]  # fmt: skip
    population = pairs.Population(same_pairs=100, cross_pairs=1000)
    q = pairs.quality(labelled, population)
    uniform, boundary = q.by_stratum["uniform"], q.by_stratum["boundary"]
    # The headline equals the uniform row; the boundary row is not pooled in.
    assert q.model_dump(exclude={"by_stratum"}) == uniform.model_dump()
    assert (q.precision, q.split_rate, q.n_same, q.n_cross) == (1.0, 0.25, 2, 4)
    assert (q.n_false_merges, q.n_splits) == (0, 1)
    assert q.precision_ci == pytest.approx((1 - pairs.wilson(0, 2)[1], 1.0))  # type: ignore[index]
    assert q.split_ci == pytest.approx(pairs.wilson(1, 4))
    # 100 same pairs all right, 1000 x 0.25 truly-same pairs split apart.
    assert q.recall == pytest.approx(100 / (100 + 250))
    assert q.recall_ci is not None and q.recall_ci[0] < q.recall < q.recall_ci[1]
    assert boundary.precision == pytest.approx(1 / 3) and boundary.split_rate == 1.0
    assert boundary.recall is None and boundary.recall_ci is None
    assert pairs.quality(labelled).recall is None


def test_no_split_seen_still_bounds_recall() -> None:
    labelled = [_lp(True, True, "uniform")] * 10 + [_lp(False, False, "uniform")] * 75
    q = pairs.quality(labelled, pairs.Population(same_pairs=500, cross_pairs=100_000))
    assert q.split_rate == 0.0 and q.n_splits == 0
    assert q.split_ci is not None and q.split_ci[1] == pytest.approx(0.0487, abs=1e-4)
    # A point estimate of 100% recall; the interval shows how little that says.
    assert q.recall == 1.0
    assert q.recall_ci is not None and q.recall_ci[0] < 0.1


def test_quality_with_one_side_or_nothing_labelled() -> None:
    only_same = pairs.quality([_lp(True, True, "uniform"), _lp(False, None, "uniform")],
                              pairs.Population(same_pairs=5, cross_pairs=5))  # fmt: skip
    assert (only_same.precision, only_same.split_rate, only_same.recall) == (1.0, None, None)
    assert (only_same.n_same, only_same.n_cross) == (1, 0)
    q = pairs.quality([_lp(True, None), _lp(False, None)])
    assert (q.false_merge_rate, q.split_rate, q.n_same, q.n_cross) == (None, None, 0, 0)
    assert pairs.quality([]).by_stratum["uniform"].precision is None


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
    await _add(repo, "rec", published=NOW - timedelta(hours=1))

    ev = await _event(repo, "e", [("in_ev", "primary"), ("rec", "recap")],
                      seen=NOW - timedelta(days=1))  # fmt: skip
    await _event(repo, "old", [("ancient", "primary")], seen=old)
    keep = await _event(repo, "k", [("kept", "report")], seen=NOW - timedelta(hours=2))
    drop = await _event(repo, "d", [("gone", "report")], seen=NOW - timedelta(hours=2))
    await store.merge_events(repo, keep, drop)

    view = EventsView(repo)
    assert view.name == "events"
    pool = await view.pool(start=start, end=end)
    assert [c.key for c in pool] == ["in_ev", "loose", "junk", "bare", "gone", "kept", "rec"]
    assert pool[0].at == NOW - timedelta(days=1)

    stages = await view.stages(start=start, end=end)
    assert set(stages) == {"relevant", "in_event", "event"}
    assert [c.key for c in stages["relevant"]] == ["in_ev", "loose", "gone", "kept", "rec"]
    # A recap linked to an event counts as placed.
    assert [c.key for c in stages["in_event"]] == ["in_ev", "gone", "kept", "rec"]
    assert stages["in_event"][0].at == NOW - timedelta(days=1)
    events = {c.key: c for c in stages["event"]}
    assert set(events) == {ev, keep}
    assert events[ev].title == "Event e"
    assert events[ev].text == "Fact in_ev."
    assert events[ev].at == NOW - timedelta(days=1)
    assert events[ev].embedding is not None and events[ev].embedding[0] == pytest.approx(1.0)
    assert await view.issues(start=start, end=end) == []


@pytest.mark.db
async def test_label_pairs_raises_on_a_forbidden_call(grouped: Repo) -> None:
    llm = FakeLLM({"event_assign_retry": http_status_error(403)})
    with pytest.raises(httpx.HTTPStatusError):
        await pairs.label_pairs(
            grouped, [Pair(item_a="x1", item_b="x2", same_event=True, cosine=None)], llm=llm
        )

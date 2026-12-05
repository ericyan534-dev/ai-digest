"""Rank fusion of the six signals."""

from __future__ import annotations

import random
from datetime import UTC, date, datetime, timedelta

import pytest

from aidigest.events.models import Event
from aidigest.ranking import tuning
from aidigest.ranking.fusion import fuse, strength
from aidigest.ranking.models import Signals

NOW = datetime(2026, 12, 1, 9, 0, tzinfo=UTC)


def _event(event_id: str, *, hours: int = 0, event_type: str = "product") -> Event:
    return Event(
        id=event_id,
        title=event_id,
        event_type=event_type,  # type: ignore[arg-type]
        topic="other",
        entities=[],
        event_date=date(2026, 12, 1),
        first_seen_at=NOW + timedelta(hours=hours),
        last_update_at=NOW,
        primary_item_id=None,
    )


def _sig(v: float = 0.5, **over: float) -> Signals:
    base = {k: v for k in ("breadth", "attention", "pickup", "authority", "type_prior", "novelty")}
    base.update(over)
    return Signals(**base)


def test_empty() -> None:
    assert fuse([]) == []


def test_first_on_every_signal_fuses_to_one() -> None:
    out = fuse([(_event("a"), _sig(0.9)), (_event("b"), _sig(0.1))])
    assert out[0].event.id == "a"
    assert out[0].fused == 1.0
    assert 0.0 < out[1].fused < 1.0


def test_ties_share_the_better_rank() -> None:
    out = fuse([(_event("a"), _sig(0.5)), (_event("b"), _sig(0.5))])
    assert out[0].fused == out[1].fused == 1.0


def test_ties_break_on_later_first_seen_then_id() -> None:
    events = [_event("b", hours=0), _event("a", hours=0), _event("c", hours=5)]
    out = fuse([(e, _sig(0.5)) for e in events])
    assert [s.event.id for s in out] == ["c", "a", "b"]


def test_order_and_scores_do_not_depend_on_input_order() -> None:
    rng = random.Random(7)
    items = [
        (
            _event(f"e{i}", hours=i % 3),
            _sig(
                **{
                    k: rng.choice([0.1, 0.4, 0.4, 0.8])
                    for k in (
                        "breadth",
                        "attention",
                        "pickup",
                        "authority",
                        "type_prior",
                        "novelty",
                    )
                }
            ),
        )
        for i in range(12)
    ]
    expected = fuse(items)
    for _ in range(5):
        shuffled = items[:]
        rng.shuffle(shuffled)
        got = fuse(shuffled)
        assert [s.event.id for s in got] == [s.event.id for s in expected]
        assert [s.fused for s in got] == [s.fused for s in expected]


def test_scores_are_descending_and_in_range() -> None:
    out = fuse([(_event(f"e{i}"), _sig(i / 10)) for i in range(8)])
    scores = [s.fused for s in out]
    assert scores == sorted(scores, reverse=True)
    assert all(0.0 < s <= 1.0 for s in scores)
    assert scores[0] == pytest.approx(1.0)


def test_strength_is_the_weighted_signal_mean_and_ignores_the_day_size() -> None:
    assert strength(_sig(0.5)) == pytest.approx(0.5)
    sig = _sig(0.0, breadth=1.0)
    weights = tuning.FUSION_WEIGHTS
    assert strength(sig) == pytest.approx(weights["breadth"] / sum(weights.values()))
    small = fuse([(_event("a"), _sig(0.7)), (_event("b"), _sig(0.2))])
    middle = [(_event(f"x{k}"), _sig(0.3 + k / 1000)) for k in range(50)]
    large = fuse([(_event("a"), _sig(0.7)), *middle, (_event("b"), _sig(0.2))])
    small_b = next(s for s in small if s.event.id == "b")
    large_b = next(s for s in large if s.event.id == "b")
    assert small_b.strength == large_b.strength == pytest.approx(0.2)
    assert large_b.fused < small_b.fused

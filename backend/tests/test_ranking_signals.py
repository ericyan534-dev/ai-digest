"""Per-event signals computed from members, normalised within each source."""

from __future__ import annotations

from datetime import UTC, date, datetime
from types import SimpleNamespace

import pytest

from aidigest.events.models import Event, EventType, Role
from aidigest.models import Family, Item
from aidigest.ranking import signals, tuning
from aidigest.ranking.fusion import fuse
from aidigest.ranking.signals import Member, compute, engagement_value, percentile

NOW = datetime(2026, 12, 1, 9, 0, tzinfo=UTC)
AUTH = {"lab": 0.9, "blog": 0.6, "news": 0.5, "digest": 0.4, "hn": 0.5, "forum": 0.5}
AGG = {"digest": True}


def _auth(source: str) -> float:
    return AUTH.get(source, 0.5)


def _agg(source: str) -> bool:
    return AGG.get(source, False)


def _item(source: str, n: int = 0, **metrics: float) -> Item:
    return Item(
        id=f"{source}{n}",
        source=source,
        family=Family.INDUSTRY,
        url=f"https://example.com/{source}{n}",
        title="t",
        published_at=NOW,
        metrics=dict(metrics),
    )


def _member(source: str, role: Role = "report", n: int = 0, **metrics: float) -> Member:
    return Member(item=_item(source, n, **metrics), facts=None, role=role)


def _event(event_type: EventType = "product") -> Event:
    return Event(
        id="ev_1",
        title="e",
        event_type=event_type,
        topic="other",
        entities=[],
        event_date=date(2026, 12, 1),
        first_seen_at=NOW,
        last_update_at=NOW,
        primary_item_id=None,
    )


def _compute(
    members: list[Member],
    *,
    reference: dict[str, list[float]] | None = None,
    event: Event | None = None,
    has_parent: bool = False,
):
    return compute(
        event or _event(),
        members,
        reference=reference or {},
        has_parent=has_parent,
        authority=_auth,
        aggregator=_agg,
    )


def test_percentile_share_at_or_below() -> None:
    ref = [1.0, 2.0, 3.0, 4.0]
    assert percentile(2.0, ref) == 0.5
    assert percentile(4.0, ref) == 1.0
    assert percentile(0.0, ref) == 0.0
    assert percentile(2.5, ref) == 0.5


def test_percentile_small_reference_is_neutral() -> None:
    assert percentile(10.0, []) == 0.5
    assert percentile(10.0, [3.0]) == 0.5


def test_engagement_value_prefers_upvotes_then_hf() -> None:
    assert engagement_value(_item("hn", upvotes=979, comments=240)) == 979
    assert engagement_value(_item("hf", hf_upvotes=45, hf_likes=9)) == 45
    assert engagement_value(_item("hf", hf_likes=120)) == 120
    assert engagement_value(_item("blog")) is None


def test_breadth_ignores_recaps_and_aggregators_and_saturates() -> None:
    base = _compute([_member("lab", "primary")])
    noisy = _compute(
        [_member("lab", "primary"), _member("news", "recap"), _member("digest", "report")]
    )
    assert noisy.breadth == base.breadth
    assert base.breadth == pytest.approx(0.9 / (0.9 + tuning.BREADTH_HALF))
    # The same source twice counts once.
    twice = _compute([_member("lab", "primary", 1), _member("lab", "report", 2)])
    assert twice.breadth == base.breadth
    many = _compute([_member(f"s{i}", "report") for i in range(200)])
    assert 0.98 < many.breadth < 1.0


def test_attention_uses_per_source_reference() -> None:
    hn_ref = [float(v) for v in range(100, 1100, 10)]  # busy source
    forum_ref = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0]
    ref = {"hn": hn_ref, "forum": forum_ref}
    mid_hn = _compute([_member("hn", upvotes=500)], reference=ref)
    top_forum = _compute([_member("forum", upvotes=10)], reference=ref)
    assert top_forum.attention == 1.0
    assert mid_hn.attention < top_forum.attention


def test_attention_takes_best_member_and_zero_without_counts() -> None:
    ref = {"hn": [1.0, 2.0, 3.0, 4.0]}
    sig = _compute([_member("hn", upvotes=2, n=1), _member("hn", upvotes=4, n=2)], reference=ref)
    assert sig.attention == 1.0
    assert _compute([_member("blog")], reference=ref).attention == 0.0


def test_pickup_counts_aggregators_and_recaps() -> None:
    assert _compute([_member("lab", "primary")]).pickup == 0.0
    assert _compute([_member("digest")]).pickup == 0.5
    sig = _compute(
        [_member("digest", n=1), _member("news", "recap", n=2), _member("lab", "primary")]
    )
    assert sig.pickup == pytest.approx(2 / 3)


def test_authority_prefers_primary_members() -> None:
    sig = _compute([_member("blog", "primary"), _member("lab", "report")])
    assert sig.authority == 0.6
    sig = _compute([_member("blog", "report"), _member("lab", "report")])
    assert sig.authority == pytest.approx(0.45)


def test_unknown_source_defaults_to_neutral_authority() -> None:
    sig = _compute([_member("unlisted", "primary")])
    assert sig.authority == 0.5


def test_type_prior_and_novelty() -> None:
    members = [_member("lab", "primary")]
    assert _compute(members, event=_event("model_release")).type_prior == 1.0
    assert _compute(members, event=_event("opinion")).type_prior == 0.3
    assert _compute(members).novelty == 1.0
    assert _compute(members, has_parent=True).novelty == tuning.FOLLOW_UP_NOVELTY


def test_configured_lookups_read_the_source_spec(monkeypatch: pytest.MonkeyPatch) -> None:
    spec = SimpleNamespace(authority=0.9, aggregator=True)
    monkeypatch.setattr(signals, "source_by_name", lambda name: spec if name == "lab" else None)
    assert signals.configured_authority("lab") == 0.9
    assert signals.configured_aggregator("lab") is True
    assert signals.configured_authority("unlisted") == tuning.DEFAULT_AUTHORITY
    assert signals.configured_aggregator("unlisted") is False


def test_compute_defaults_to_the_configured_lookups(monkeypatch: pytest.MonkeyPatch) -> None:
    specs = {"lab": SimpleNamespace(authority=0.9, aggregator=False),
             "digest": SimpleNamespace(authority=0.4, aggregator=True)}  # fmt: skip
    monkeypatch.setattr(signals, "source_by_name", specs.get)
    sig = compute(
        _event(),
        [_member("lab", "primary"), _member("digest"), _member("unlisted", "report")],
        reference={},
        has_parent=False,
    )
    assert sig.authority == 0.9
    assert sig.pickup == 0.5
    x = 0.9 + tuning.DEFAULT_AUTHORITY
    assert sig.breadth == pytest.approx(x / (x + tuning.BREADTH_HALF))


def test_multi_source_release_outranks_single_source_opinion_with_more_upvotes() -> None:
    ref = {
        "hn": [float(v) for v in range(100, 1100, 10)],
        "forum": [float(v) for v in range(1, 11)],
    }
    release = _event("model_release").model_copy(update={"id": "release"})
    opinion = _event("opinion").model_copy(update={"id": "opinion"})
    release_members = [
        _member("lab", "primary"),
        _member("news", "report"),
        _member("blog", "report"),
        _member("hn", "discussion", upvotes=300),
        _member("digest", "recap"),
    ]
    opinion_members = [_member("forum", "primary", upvotes=1000)]
    release_sig = _compute(release_members, reference=ref, event=release)
    opinion_sig = _compute(opinion_members, reference=ref, event=opinion)
    assert opinion_sig.attention > release_sig.attention
    out = fuse([(opinion, opinion_sig), (release, release_sig)])
    assert [s.event.id for s in out] == ["release", "opinion"]

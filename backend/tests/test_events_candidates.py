"""Ranking candidate events for an item by four fused signals."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from fractions import Fraction

import pytest

from aidigest.events import tuning
from aidigest.events.candidates import corpus_mean, rank_candidates
from aidigest.events.models import Event, ItemFacts
from aidigest.events.text import jaccard, norm_entity, tokens
from aidigest.models import Family, Item

DAY = date(2026, 12, 1)
NOW = datetime(2026, 12, 1, 9, 0, tzinfo=UTC)


def _item(title: str = "Acme ships Widget 2") -> Item:
    return Item(
        id="it_1",
        source="blog:acme",
        family=Family.INDUSTRY,
        title=title,
        published_at=NOW,
    )


def _facts(
    what: str = "",
    entities: list[str] | None = None,
    embedding: list[float] | None = None,
    event_date: date | None = DAY,
) -> ItemFacts:
    return ItemFacts(
        item_id="it_1",
        relevant=True,
        kind="announcement",
        what=what,
        entities=entities or [],
        embedding=embedding,
        event_date=event_date,
    )


def _event(
    event_id: str,
    title: str = "unrelated happening",
    *,
    entities: list[str] | None = None,
    embedding: list[float] | None = None,
    event_date: date | None = DAY,
) -> Event:
    return Event(
        id=event_id,
        title=title,
        event_type="product",
        topic="other",
        entities=entities or [],
        event_date=event_date,
        first_seen_at=NOW,
        last_update_at=NOW,
        primary_item_id=None,
        embedding=embedding,
    )


def test_norm_entity_cases() -> None:
    assert norm_entity("OpenAI, Inc.") == "openai"
    assert norm_entity("Google DeepMind") == "google deepmind"
    assert norm_entity("Qwen Team") == "qwen"
    assert norm_entity("AI") == "ai"


def test_tokens_drop_short_words_and_stop_words() -> None:
    assert tokens("The new GPT-5 is now live via API") == frozenset({"gpt", "live", "api"})


def test_jaccard() -> None:
    assert jaccard({"a", "b"}, {"b", "c"}) == pytest.approx(1 / 3)
    assert jaccard(set(), set()) == 0.0


def test_norm_entity_keeps_non_latin_names_distinct() -> None:
    assert norm_entity("百度") == "百度"
    assert norm_entity("字节跳动") == "字节跳动"
    assert norm_entity("Mistral Möbius") == "mistral mobius"
    assert jaccard({norm_entity("百度")}, {norm_entity("字节跳动")}) == 0.0


def test_tokens_are_unicode_aware() -> None:
    assert tokens("Café Müller 字节跳动") == frozenset({"cafe", "muller", "字节跳动"})


def test_corpus_mean() -> None:
    assert corpus_mean([]) is None
    assert corpus_mean([[1.0, 0.0], [3.0, 2.0]]) == [2.0, 1.0]


def test_mean_subtraction_separates_vectors_close_to_the_mean() -> None:
    mean = [1.0, 0.0, 0.0]
    near = _event("ev_near", embedding=[1.0, 0.1, 0.02])
    far = _event("ev_far", embedding=[1.0, -0.1, 0.0])
    facts = _facts(embedding=[1.0, 0.1, 0.0])

    raw = rank_candidates(facts, _item(), [near, far], {}, mean=None)
    assert all(c.signals.cosine is not None and c.signals.cosine > 0.98 for c in raw)

    ranked = rank_candidates(facts, _item(), [far, near], {}, mean=mean)
    assert [c.event.id for c in ranked] == ["ev_near", "ev_far"]
    assert ranked[0].signals.cosine == pytest.approx(0.98, abs=0.02)
    assert ranked[1].signals.cosine == pytest.approx(-1.0)


def test_shared_entity_and_words_outrank_embedding_alone() -> None:
    mean = [0.0, 0.0]
    embedding_only = _event("ev_emb", embedding=[1.0, 0.0])
    textual = _event(
        "ev_text",
        "Acme releases Widget 2",
        entities=["Acme, Inc."],
        embedding=[0.0, 1.0],
    )
    facts = _facts("Acme ships Widget 2", ["Acme"], embedding=[1.0, 0.0])
    ranked = rank_candidates(
        facts, _item(), [embedding_only, textual], {"ev_text": "Widget 2 launch"}, mean=mean
    )
    assert ranked[0].event.id == "ev_text"
    assert ranked[0].signals.entities == 1.0
    assert ranked[0].signals.lexical > ranked[1].signals.lexical


def test_item_without_embedding_is_ranked_by_other_signals() -> None:
    plain = _event("ev_plain", embedding=[1.0, 0.0])
    match = _event("ev_match", "Acme ships Widget 2", entities=["Acme"], embedding=[0.0, 1.0])
    ranked = rank_candidates(
        _facts("Acme ships Widget 2", ["Acme"]), _item(), [plain, match], {}, mean=[0.5, 0.5]
    )
    assert [c.event.id for c in ranked] == ["ev_match", "ev_plain"]
    assert all(c.signals.cosine is None for c in ranked)


def test_events_beyond_max_days_apart_are_excluded() -> None:
    limit = tuning.MAX_DAYS_APART
    inside = _event("ev_in", event_date=DAY - timedelta(days=limit))
    outside = _event("ev_out", event_date=DAY - timedelta(days=limit + 1))
    ranked = rank_candidates(_facts(), _item(), [inside, outside], {}, mean=None)
    assert [c.event.id for c in ranked] == ["ev_in"]
    assert ranked[0].signals.days_apart == limit


def test_dates_fall_back_to_publication_and_first_seen() -> None:
    event = _event("ev_a", event_date=None)
    ranked = rank_candidates(_facts(event_date=None), _item(), [event], {}, mean=None)
    assert ranked[0].signals.days_apart == 0.0


def test_ties_break_on_cosine_then_id_and_top_n_limits() -> None:
    events = [_event(f"ev_{c}") for c in "cab"]
    ranked = rank_candidates(_facts(), _item(), events, {}, mean=None, top_n=2)
    assert [c.event.id for c in ranked] == ["ev_a", "ev_b"]

    mean = [0.0, 0.0]
    low = _event("ev_a", embedding=[0.0, 1.0])
    high = _event("ev_z", embedding=[1.0, 0.0])
    ranked = rank_candidates(_facts(embedding=[1.0, 0.0]), _item(), [low, high], {}, mean=mean)
    assert ranked[0].event.id == "ev_z"


def test_fused_scores_use_shared_and_last_ranks() -> None:
    k = tuning.RRF_K
    facts = _facts("alpha beta gamma", ["Acme"], embedding=[1.0, 0.0])
    a = _event("ev_a", "alpha beta gamma", embedding=[1.0, 0.0])
    b = _event("ev_b", "alpha delta", entities=["Acme"], embedding=[0.0, 1.0])
    c = _event("ev_c", "alpha beta")
    ranked = rank_candidates(facts, _item("Go"), [c, b, a], {}, mean=[0.0, 0.0])

    # cosine: a 1, b 2, c none -> 3; lexical: a 1, c 2, b 3;
    # entities: b 1, a and c tied at 2; days: all tied at 1.
    expected = {
        "ev_a": Fraction(1, k + 1) * 2 + Fraction(1, k + 2) + Fraction(1, k + 1),
        "ev_b": Fraction(1, k + 2) + Fraction(1, k + 3) + Fraction(1, k + 1) * 2,
        "ev_c": Fraction(1, k + 3) + Fraction(1, k + 2) * 2 + Fraction(1, k + 1),
    }
    assert [c.event.id for c in ranked] == ["ev_a", "ev_b", "ev_c"]
    for candidate in ranked:
        assert candidate.fused == float(expected[candidate.event.id])


def test_equal_rank_sets_in_different_order_tie_exactly_and_cosine_decides() -> None:
    # Ranks (cosine, lexical, entities, days) are (2, 1, 1, 1) for "near" and
    # (1, 1, 1, 2) for "far"; summed as floats these differ in the last bit.
    near = _event("ev_near", embedding=[0.0, 1.0], event_date=DAY)
    far = _event("ev_far", embedding=[1.0, 0.0], event_date=DAY - timedelta(days=1))
    ranked = rank_candidates(
        _facts(embedding=[1.0, 0.0]), _item(), [near, far], {}, mean=[0.0, 0.0]
    )
    assert ranked[0].fused == ranked[1].fused
    assert [c.event.id for c in ranked] == ["ev_far", "ev_near"]


def test_item_embedding_is_not_used_when_facts_have_none() -> None:
    item = _item().model_copy(update={"embedding": [1.0, 0.0]})
    event = _event("ev_a", embedding=[1.0, 0.0])
    ranked = rank_candidates(_facts(), item, [event], {}, mean=None)
    assert ranked[0].signals.cosine is None


def test_unusable_vectors_give_no_cosine() -> None:
    mean = [1.0, 0.0]
    on_mean = _event("ev_mean", embedding=[1.0, 0.0])
    wrong_length = _event("ev_len", embedding=[1.0, 0.0, 0.0])
    ranked = rank_candidates(
        _facts(embedding=[1.0, 1.0]), _item(), [on_mean, wrong_length], {}, mean=mean
    )
    assert all(c.signals.cosine is None for c in ranked)


def test_entities_that_normalise_to_nothing_never_match() -> None:
    event = _event("ev_a", entities=["..."])
    ranked = rank_candidates(_facts(entities=["!!"]), _item(), [event], {}, mean=None)
    assert ranked[0].signals.entities == 0.0


def _reference(signals: list, top_n: int) -> list[tuple[str, Fraction]]:
    """Exact fusion over every event, written out plainly."""
    def ranks(values: list, descending: bool) -> list[int]:
        present = sorted({v for v in values if v is not None}, reverse=descending)
        position, rank_of = 1, {}
        for v in present:
            rank_of[v] = position
            position += sum(1 for x in values if x == v)
        return [position if v is None else rank_of[v] for v in values]

    cols = [
        ranks([s.cosine for _, s in signals], True),
        ranks([s.lexical for _, s in signals], True),
        ranks([s.entities for _, s in signals], True),
        ranks([s.days_apart for _, s in signals], False),
    ]
    fused = [sum((Fraction(1, tuning.RRF_K + c[i]) for c in cols), Fraction(0))
             for i in range(len(signals))]  # fmt: skip
    order = sorted(
        range(len(signals)),
        key=lambda i: (-fused[i],
                       -(signals[i][1].cosine if signals[i][1].cosine is not None else -1e9),
                       signals[i][0].id),
    )  # fmt: skip
    return [(signals[i][0].id, fused[i]) for i in order[:top_n]]


@pytest.mark.parametrize("seed", range(8))
def test_ranking_many_tied_events_matches_exact_fusion(seed: int) -> None:
    import random

    rng = random.Random(seed)
    words = ["widget", "gizmo", "launch", "model", "chip", "bill"]
    basis = [[1.0 if j == k else 0.0 for j in range(8)] for k in range(4)]
    events = [
        _event(
            f"ev_{n:03d}",
            title=" ".join(rng.sample(words, 2)),
            entities=rng.sample(["Acme", "Beta", "Gamma"], rng.randint(0, 2)),
            embedding=rng.choice(basis + [None]),
            event_date=DAY - timedelta(days=rng.randint(0, 3)),
        )
        for n in range(120)
    ]
    facts = _facts(what="Acme launch widget", entities=["Acme"], embedding=basis[0])
    everything = rank_candidates(facts, _item(), events, {}, mean=None, top_n=len(events))
    expected = _reference([(c.event, c.signals) for c in everything], 5)
    got = rank_candidates(facts, _item(), events, {}, mean=None, top_n=5)
    assert [(c.event.id, c.fused) for c in got] == [(i, float(f)) for i, f in expected]


def test_an_index_updated_in_place_ranks_like_a_fresh_one() -> None:
    from aidigest.events.candidates import EventIndex

    events = [_event(f"ev_{n}", embedding=[1.0, float(n), 0.0]) for n in range(5)]
    facts = _facts(what="", embedding=[1.0, 2.0, 0.0])
    index = EventIndex(events, {}, mean=[0.1, 0.1, 0.1])
    changed = events[3].model_copy(update={"embedding": [1.0, 2.0, 0.0], "title": "widget"})
    index.put(changed, "")
    fresh = rank_candidates(
        facts, _item(), events[:3] + [changed] + events[4:], {}, mean=[0.1, 0.1, 0.1]
    )
    assert index.rank(facts, _item()) == fresh
    assert fresh[0].event.id == "ev_3"


def test_entity_matching_ignores_spacing_hyphens_case_and_suffixes() -> None:
    from aidigest.events.text import entity_key_sets, entity_overlap

    def overlap(a: list[str], b: list[str]) -> float:
        return entity_overlap(entity_key_sets(a), entity_key_sets(b))

    assert overlap(["OpenAI"], ["Open AI"]) == 1.0
    assert overlap(["Deep-Mind"], ["deepmind"]) == 1.0
    assert overlap(["Acme Inc."], ["Acme"]) == 1.0
    assert overlap(["Café Labs"], ["cafe"]) == 1.0
    assert overlap(["OpenAI", "Widget"], ["Open AI"]) == 0.5
    assert overlap(["OpenAI"], ["Anthropic"]) == 0.0
    assert overlap([], []) == 0.0
    assert overlap(["!!!"], ["!!!"]) == 0.0

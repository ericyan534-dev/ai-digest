"""The day's tier, judged against the strengths of past days' leads."""

from __future__ import annotations

from aidigest.ranking import tuning
from aidigest.ranking.models import Checklist, ScoredEvent
from aidigest.ranking.tier import day_tier
from tests.ranking_fakes import scored

# One hundred evenly spaced past lead strengths: percentile(x) is the share at or below x.
HISTORY = [i / 100 for i in range(100)]
SHORT = HISTORY[: tuning.TIER_MIN_HISTORY - 1]
STRONG = Checklist(primary_source=True, new_capability_or_number=True, independent_outlets=3)


def _top(strength: float, checklist: Checklist | None = STRONG) -> ScoredEvent:
    # Fused order is irrelevant to the tier; only strength counts.
    return scored("ev_top", 0.5, strength=strength, checklist=checklist)


def test_no_top_event_is_quiet() -> None:
    assert day_tier(None, history=HISTORY, quiet_votes=0, shuffles=3) == "quiet"
    assert day_tier(None, history=SHORT, quiet_votes=0, shuffles=3) == "quiet"


def test_short_history_follows_the_quiet_vote_only() -> None:
    top = _top(0.999)
    assert day_tier(top, history=SHORT, quiet_votes=2, shuffles=3) == "quiet"
    assert day_tier(top, history=SHORT, quiet_votes=1, shuffles=3) == "notable"
    assert day_tier(top, history=SHORT, quiet_votes=0, shuffles=3) == "notable"


def test_breakthrough_at_and_above_the_percentile() -> None:
    assert day_tier(_top(0.965), history=HISTORY, quiet_votes=0, shuffles=3) == "breakthrough"
    assert day_tier(_top(0.999), history=HISTORY, quiet_votes=3, shuffles=3) == "breakthrough"
    assert day_tier(_top(0.955), history=HISTORY, quiet_votes=0, shuffles=3) == "notable"


def test_breakthrough_needs_every_checklist_fact() -> None:
    for checklist in (
        None,
        STRONG.model_copy(update={"primary_source": False}),
        STRONG.model_copy(update={"new_capability_or_number": False}),
        STRONG.model_copy(update={"independent_outlets": tuning.TIER_BREAKTHROUGH_MIN_OUTLETS - 1}),
    ):
        tier = day_tier(_top(0.999, checklist), history=HISTORY, quiet_votes=0, shuffles=3)
        assert tier == "notable"


def test_quiet_needs_a_low_percentile_and_a_majority_vote() -> None:
    assert day_tier(_top(0.315), history=HISTORY, quiet_votes=2, shuffles=3) == "quiet"
    assert day_tier(_top(0.315), history=HISTORY, quiet_votes=1, shuffles=3) == "notable"
    assert day_tier(_top(0.325), history=HISTORY, quiet_votes=3, shuffles=3) == "notable"


def test_exactly_enough_history_uses_percentiles() -> None:
    history = [0.1] * tuning.TIER_MIN_HISTORY
    assert day_tier(_top(0.05), history=history, quiet_votes=2, shuffles=3) == "quiet"
    assert day_tier(_top(0.5), history=history, quiet_votes=0, shuffles=3) == "breakthrough"

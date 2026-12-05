"""The day's tier, judged against the strengths of past days' leads."""

from __future__ import annotations

from typing import Literal

from aidigest.ranking import tuning
from aidigest.ranking.models import ScoredEvent
from aidigest.ranking.signals import percentile

Tier = Literal["breakthrough", "notable", "quiet"]


def day_tier(
    top: ScoredEvent | None, *, history: list[float], quiet_votes: int, shuffles: int
) -> Tier:
    """Rate the day by its top event's strength against past days' lead strengths.

    With too little history to trust a percentile, only the list-ranking vote
    can make a day quiet and nothing is a breakthrough. Otherwise a breakthrough
    needs the top strength near the best ever seen and a checklist showing a
    primary source, a new capability or number, and several independent
    outlets; a quiet day needs a low score and a majority quiet vote.
    """
    if top is None:
        return "quiet"
    voted_quiet = quiet_votes * 2 > shuffles
    if len(history) < tuning.TIER_MIN_HISTORY:
        return "quiet" if voted_quiet else "notable"
    p = percentile(top.strength, history)
    check = top.checklist
    if (
        p >= tuning.TIER_BREAKTHROUGH_PERCENTILE
        and check is not None
        and check.primary_source
        and check.new_capability_or_number
        and check.independent_outlets >= tuning.TIER_BREAKTHROUGH_MIN_OUTLETS
    ):
        return "breakthrough"
    if p < tuning.TIER_QUIET_PERCENTILE and voted_quiet:
        return "quiet"
    return "notable"


__all__ = ["Tier", "day_tier"]

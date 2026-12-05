"""Per-day measurement results and the rates summarised over them."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date


@dataclass
class DayResult:
    """How a pipeline did against one news date's consensus events.

    ``n_consensus`` and the hit counts cover non-pending events with two or more
    curators. The lead fields describe the day's consensus lead; they are ``None``
    when the day has no lead or the lead is pending. ``pending`` counts the day's
    scored events (multi-curator events and the lead) with no later issue yet.
    """

    news_date: date
    n_consensus: int
    pool_hits: int
    stage_hits: dict[str, int]
    issue_hits: int
    lead: str | None
    lead_in_pool: bool | None
    lead_hit: bool | None
    pending: int


@dataclass
class Summary:
    days: int
    days_with_data: int
    n_consensus: int
    pool_recall: float | None
    stage_recall: dict[str, float | None]
    coverage: float | None
    lead_days: int
    lead_in_pool_rate: float | None
    lead_hit_rate: float | None


def _rate(hits: int, total: int) -> float | None:
    return hits / total if total else None


def summarize(days: list[DayResult]) -> Summary:
    """Rates over ``days``; a rate is ``None`` when its denominator is 0."""
    with_data = [d for d in days if d.n_consensus > 0]
    total = sum(d.n_consensus for d in with_data)
    stage_names = sorted({name for d in days for name in d.stage_hits})
    lead_days = [d for d in days if d.lead_hit is not None]
    return Summary(
        days=len(days),
        days_with_data=len(with_data),
        n_consensus=total,
        pool_recall=_rate(sum(d.pool_hits for d in with_data), total),
        stage_recall={
            name: _rate(sum(d.stage_hits.get(name, 0) for d in with_data), total)
            for name in stage_names
        },
        coverage=_rate(sum(d.issue_hits for d in with_data), total),
        lead_days=len(lead_days),
        lead_in_pool_rate=_rate(sum(1 for d in lead_days if d.lead_in_pool), len(lead_days)),
        lead_hit_rate=_rate(sum(1 for d in lead_days if d.lead_hit), len(lead_days)),
    )

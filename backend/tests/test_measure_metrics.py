"""Summary rates over per-day measurement results."""

from __future__ import annotations

from datetime import date

from aidigest.measure.metrics import DayResult, summarize

D1 = date(2026, 12, 3)
D2 = date(2026, 12, 4)


def test_summary_excludes_days_without_consensus():
    days = [
        DayResult(D1, n_consensus=4, pool_hits=3, stage_hits={"in_story": 2}, issue_hits=1,
                  lead="x", lead_in_pool=True, lead_hit=False, pending=0),
        DayResult(D2, n_consensus=0, pool_hits=0, stage_hits={}, issue_hits=0,
                  lead=None, lead_in_pool=None, lead_hit=None, pending=0),
    ]
    s = summarize(days)
    assert (s.days, s.days_with_data, s.pool_recall, s.coverage, s.lead_hit_rate) == (
        2, 1, 0.75, 0.25, 0.0
    )
    assert s.stage_recall == {"in_story": 0.5}


def test_summary_of_nothing_has_none_rates():
    s = summarize([])
    assert s.pool_recall is None and s.coverage is None and s.lead_hit_rate is None
    assert s.lead_in_pool_rate is None and s.stage_recall == {}
    assert (s.days, s.days_with_data, s.n_consensus, s.lead_days) == (0, 0, 0, 0)


def test_lead_rates_count_only_days_with_a_scored_lead():
    days = [
        # a lead but no multi-curator event: counts for lead rates only
        DayResult(D1, n_consensus=0, pool_hits=0, stage_hits={}, issue_hits=0,
                  lead="a", lead_in_pool=True, lead_hit=True, pending=0),
        DayResult(D2, n_consensus=2, pool_hits=2, stage_hits={"in_story": 1}, issue_hits=2,
                  lead="b", lead_in_pool=False, lead_hit=False, pending=1),
        # a pending lead is not scored
        DayResult(date(2026, 12, 5), n_consensus=0, pool_hits=0, stage_hits={}, issue_hits=0,
                  lead="c", lead_in_pool=None, lead_hit=None, pending=1),
    ]
    s = summarize(days)
    assert (s.lead_days, s.lead_hit_rate, s.lead_in_pool_rate) == (2, 0.5, 0.5)
    assert (s.days_with_data, s.n_consensus, s.coverage, s.pool_recall) == (1, 2, 1.0, 1.0)
    assert s.stage_recall == {"in_story": 0.5}

"""Score a pipeline view against the stored consensus events, day by day.

Time rule: for consensus event E, I* is the pipeline's first issue created after
E's first reference. With no such issue E is pending and not scored. Otherwise the
eligible issues are those created from ``first_reference_at - lookback_days`` to
I* inclusive; E is covered when it matches a candidate of any eligible issue; the
lead is hit when it matches one of the first ``top_k`` candidates of any eligible
issue; E is in the pool (or a stage) when it matches a pool (or stage) candidate
whose ``at`` lies in that same interval.

Stages lie between pool and issue, so an event that matches a stage candidate
also counts as in the pool: the pool and each stage are shortlisted separately,
and a stage item can be crowded out of the larger pool's shortlist. Issue hits
are not tied to pool hits the same way, because an issue candidate (a story)
has no link to pool items in the view protocol, so a rare issue hit without a
pool hit remains possible.
"""

from __future__ import annotations

import asyncio
from collections import defaultdict
from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta

from aidigest.db.repo import Repo
from aidigest.llm.base import LLMClient
from aidigest.measure import store
from aidigest.measure.match import embed_candidates, match_events
from aidigest.measure.metrics import DayResult, Summary
from aidigest.measure.models import ConsensusEvent
from aidigest.measure.views import Candidate, IssueView, PipelineView

# How far past ``until`` to look for an event's first later issue.
ISSUE_HORIZON_DAYS = 30


@dataclass(frozen=True)
class _Window:
    start: datetime
    end: datetime  # I*.created_at
    issues: tuple[IssueView, ...]

    @property
    def key(self) -> tuple[datetime, datetime, tuple[str, ...]]:
        return (self.start, self.end, tuple(i.issue_id for i in self.issues))


def _day_start(d: date) -> datetime:
    return datetime.combine(d, time.min, tzinfo=UTC)


def _inclusive_end(end: datetime, cap: datetime | None) -> datetime:
    """``end``, or the last instant before the exclusive ``cap`` if that is earlier
    (the views filter with inclusive bounds)."""
    if cap is None:
        return end
    return min(end, cap - timedelta(microseconds=1))


def _hit(hits: dict[int, set[str]], e: ConsensusEvent) -> bool:
    return e.id is not None and bool(hits.get(e.id))


def _within(cands: list[Candidate], w: _Window) -> list[Candidate]:
    return [c for c in cands if w.start <= c.at <= w.end]


async def evaluate(
    view: PipelineView,
    repo: Repo,
    *,
    since: date,
    until: date,
    llm: LLMClient,
    lookback_days: int = 3,
    top_k: int = 3,
    errors: list[str] | None = None,
    concurrency: int = 6,
    pool_until: datetime | None = None,
) -> list[DayResult]:
    """One ``DayResult`` per news date from ``since`` to ``until``.

    Match failures are appended to ``errors`` when given, and raise otherwise
    (see ``match_events``). At most ``concurrency`` model calls are in flight at
    once. ``pool_until``, when given, is an exclusive cap on the creation time of
    issues and on the time of pool and stage items, for an "as of" run.

    Only candidates eligible for some event (by the time rule) are embedded, each
    once, before any matching starts.
    """
    lookback = timedelta(days=lookback_days)
    consensus = await store.list_consensus(repo, since=since, until=until)
    scored = [e for e in consensus if e.n_curators >= 2 or e.is_consensus_lead]
    # an event's first reference can precede its news date's midnight UTC
    earliest = min([_day_start(since), *(e.first_reference_at for e in scored)])
    issues = sorted(
        await view.issues(
            start=earliest - lookback,
            end=_inclusive_end(_day_start(until + timedelta(days=ISSUE_HORIZON_DAYS)), pool_until),
        ),
        key=lambda i: (i.created_at, i.issue_id),
    )

    windows: dict[int, _Window] = {}
    for e in scored:
        assert e.id is not None
        first_later = next((i for i in issues if i.created_at > e.first_reference_at), None)
        if first_later is None:
            continue
        start = e.first_reference_at - lookback
        end = first_later.created_at
        windows[e.id] = _Window(
            start, end, tuple(i for i in issues if start <= i.created_at <= end)
        )

    in_issue: dict[int, set[str]] = {}
    in_pool: dict[int, set[str]] = {}
    in_stage: dict[str, dict[int, set[str]]] = {}
    if windows:
        lo = min(w.start for w in windows.values())
        hi = max(w.end for w in windows.values())
        pool_hi = _inclusive_end(hi, pool_until)
        pool = await view.pool(start=lo, end=pool_hi)
        # Stage items are pool items: share the pool's embedding so it is held
        # once, but keep the stage item's own time, which a view may date
        # differently from the pool.
        pool_by_key = {c.key: c for c in pool}
        stages = {
            name: [
                pool_by_key[c.key].model_copy(update={"at": c.at})
                if c.key in pool_by_key
                else c
                for c in cands
            ]
            for name, cands in (await view.stages(start=lo, end=pool_hi)).items()
        }
        in_stage = {name: {} for name in stages}
        memo: dict[str, list[float]] = {}  # embeddings made for candidates, by key
        grouped: dict[tuple[datetime, datetime, tuple[str, ...]], list[ConsensusEvent]] = (
            defaultdict(list)
        )
        for e in scored:
            if e.id in windows:
                grouped[windows[e.id].key].append(e)
        # Every (group, funnel level) match runs concurrently under one bound on
        # model calls. Results and error messages are applied in this fixed order,
        # so they do not depend on which call finishes first.
        limit = asyncio.Semaphore(concurrency)
        Job = tuple[dict[int, set[str]], list[ConsensusEvent], list[Candidate]]

        async def run(jobs: list[Job]) -> BaseException | None:
            """Run ``jobs`` concurrently; apply results and errors in job order."""
            job_errors: list[list[str] | None] = [
                [] if errors is not None else None for _ in jobs
            ]
            outcomes = await asyncio.gather(
                *(
                    match_events(
                        group, cands, llm=llm, repo=repo, errors=job_errors[n],
                        embeddings=memo, semaphore=limit,
                    )
                    for n, (_, group, cands) in enumerate(jobs)
                ),
                return_exceptions=True,
            )
            failure: BaseException | None = None
            for (target, _, _), outcome, collected in zip(
                jobs, outcomes, job_errors, strict=True
            ):
                if errors is not None and collected:
                    errors.extend(collected)
                if isinstance(outcome, BaseException):
                    failure = failure or outcome
                else:
                    target.update(outcome)
            return failure

        # Two phases. Stage items are pool items, so a stage shortlist mostly
        # repeats pairs the pool job decides; running stages after the pool lets
        # them read those decisions from the cache instead of asking again (and
        # keeps two jobs from writing the same pairs at once).
        first: list[Job] = []
        second: list[Job] = []
        for group in grouped.values():
            assert group[0].id is not None
            w = windows[group[0].id]
            first.append((
                in_issue, group,
                [c for issue in w.issues for c in issue.ranked if c.matchable],
            ))
            first.append((in_pool, group, _within(pool, w)))
            for name, cands in stages.items():
                second.append((in_stage[name], group, _within(cands, w)))
        # Embed every candidate some event can match, once, before the jobs start:
        # concurrent jobs sharing the memo would otherwise each embed the same
        # stories. Candidates outside every window are never embedded.
        await embed_candidates(
            [c for _, _, cands in first + second for c in cands],
            llm=llm, memo=memo, semaphore=limit,
        )
        first_error = await run(first)
        second_error = await run(second)
        failure = first_error or second_error
        if failure is not None:
            raise failure

    def in_pool_or_stage(e: ConsensusEvent) -> bool:
        return _hit(in_pool, e) or any(_hit(hits, e) for hits in in_stage.values())

    def lead_hit(e: ConsensusEvent) -> bool:
        assert e.id is not None
        matched = in_issue[e.id]
        return any({c.key for c in i.ranked[:top_k]} & matched for i in windows[e.id].issues)

    days: list[DayResult] = []
    d = since
    while d <= until:
        today = [e for e in scored if e.news_date == d]
        multi = [e for e in today if e.n_curators >= 2 and e.id in windows]
        lead = next((e for e in today if e.is_consensus_lead), None)
        lead_scored = lead is not None and lead.id in windows
        days.append(
            DayResult(
                news_date=d,
                n_consensus=len(multi),
                pool_hits=sum(1 for e in multi if in_pool_or_stage(e)),
                stage_hits={
                    name: sum(1 for e in multi if _hit(hits, e))
                    for name, hits in in_stage.items()
                },
                issue_hits=sum(1 for e in multi if _hit(in_issue, e)),
                lead=lead.what if lead else None,
                lead_in_pool=in_pool_or_stage(lead) if lead and lead_scored else None,
                lead_hit=lead_hit(lead) if lead and lead_scored else None,
                pending=sum(1 for e in today if e.id not in windows),
            )
        )
        d += timedelta(days=1)
    return days


def _pct(rate: float | None) -> str:
    return "n/a" if rate is None else f"{rate * 100:.1f}%"


def _cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ")


def _flag(value: bool | None) -> str:
    return "" if value is None else ("yes" if value else "no")


def render_markdown(
    view_name: str,
    days: list[DayResult],
    summary: Summary,
    *,
    top_k: int = 3,
    excluded_reference_posts: int | None = None,
    mixed_reference_stories: int | None = None,
) -> str:
    """The report: summary table, funnel, one row per day, missed leads.

    ``top_k`` must be the value ``evaluate`` used; it only labels the lead rows.
    ``excluded_reference_posts`` and ``mixed_reference_stories``, when known, are
    the reference posts in the loaded pool range and the issue stories that mix a
    reference post with other items.
    """
    counts = []
    if excluded_reference_posts is not None:
        counts.append(f"{excluded_reference_posts} reference posts in the loaded pool range")
    if mixed_reference_stories is not None:
        counts.append(
            f"{mixed_reference_stories} issue stories mixing a reference post with other items"
        )
    excluded = f" ({'; '.join(counts)})" if counts else ""
    top = f"Lead in top {top_k}"
    stage_names = list(summary.stage_recall)
    span = f"{days[0].news_date} to {days[-1].news_date}" if days else "no days"
    total = summary.n_consensus
    out = [
        f"# Consensus measurement: {view_name}",
        "",
        f"News dates {span}. Recall and coverage count consensus events reported by two "
        "or more curators; lead rates count each day's consensus lead.",
        "",
        "The reference newsletters' own posts (AINews issues in our feeds) are excluded "
        f"from the candidates, so an event cannot match the post it came from{excluded}. "
        "A story made only of such posts keeps its rank in its issue but is never matched.",
        "",
        "## Summary",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Days | {summary.days} |",
        f"| Days with consensus events | {summary.days_with_data} |",
        f"| Consensus events scored | {total} |",
        f"| Pool recall | {_pct(summary.pool_recall)} |",
        *(f"| Recall {name} | {_pct(summary.stage_recall[name])} |" for name in stage_names),
        f"| Coverage (in issue) | {_pct(summary.coverage)} |",
        f"| Days with a scored lead | {summary.lead_days} |",
        f"| Lead in pool | {_pct(summary.lead_in_pool_rate)} |",
        f"| {top} | {_pct(summary.lead_hit_rate)} |",
        "",
        "## Funnel",
        "",
        "| Stage | Hits | Of | Rate |",
        "|---|---|---|---|",
        f"| Pool | {sum(d.pool_hits for d in days)} | {total} | {_pct(summary.pool_recall)} |",
        *(
            f"| {name} | {sum(d.stage_hits.get(name, 0) for d in days)} | {total} | "
            f"{_pct(summary.stage_recall[name])} |"
            for name in stage_names
        ),
        f"| In issue | {sum(d.issue_hits for d in days)} | {total} | {_pct(summary.coverage)} |",
        f"| {top} | {sum(1 for d in days if d.lead_hit)} | {summary.lead_days} | "
        f"{_pct(summary.lead_hit_rate)} |",
        "",
        "## Days",
        "",
        "| Date | Consensus | Pool | "
        + "".join(f"{name} | " for name in stage_names)
        + f"In issue | Pending | Lead | Lead in pool | {top} |",
        "|---|---|---|" + "---|" * len(stage_names) + "---|---|---|---|---|",
    ]
    for d in days:
        stages = "".join(f"{d.stage_hits.get(name, 0)} | " for name in stage_names)
        out.append(
            f"| {d.news_date} | {d.n_consensus} | {d.pool_hits} | {stages}{d.issue_hits} | "
            f"{d.pending} | {_cell(d.lead or '')} | {_flag(d.lead_in_pool)} | "
            f"{_flag(d.lead_hit)} |"
        )
    missed = [d for d in days if d.lead_hit is False]
    out += ["", "## Missed leads", ""]
    out += [f"- {d.news_date}: {_cell(d.lead or '')}" for d in missed] or ["None."]
    return "\n".join(out) + "\n"

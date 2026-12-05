"""Score a pipeline against the stored consensus events and write the report.

Usage (from `backend/`):
    python -m scripts.baseline_report --days 60 [--view legacy|published_pool|events|ranked]
        [--until YYYY-MM-DD]

Writes docs/measurements/<until>-<view>.md and .json at the repository root.
Run scripts.reference_build first so the consensus events exist.
"""

from __future__ import annotations

import argparse
import asyncio
import json
from dataclasses import asdict
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path

from aidigest.db.repo import Repo, get_repo
from aidigest.devdb import require_local_db
from aidigest.llm.factory import get_llm
from aidigest.measure.metrics import summarize
from aidigest.measure.replay import evaluate, render_markdown
from aidigest.measure.views import (
    EventsView,
    LegacyView,
    PipelineView,
    PublishedPoolView,
    RankedView,
)
from scripts._common import setup_logging, use_database_ledger

OUT_DIR = Path(__file__).resolve().parents[2] / "docs" / "measurements"
VIEWS = ("legacy", "published_pool", "events", "ranked")
TOP_K = 3  # the lead counts as hit in the first TOP_K stories of an eligible issue


def _view(name: str, repo: Repo) -> PipelineView:
    if name == "legacy":
        return LegacyView(repo)
    if name == "published_pool":
        return PublishedPoolView(repo)
    if name == "events":
        return EventsView(repo)
    if name == "ranked":
        return RankedView(repo)
    raise ValueError(f"unknown view {name!r}")


async def _main(days: int, view_name: str, last_day: date) -> None:
    """Score news dates ``last_day - days`` to ``last_day - 1``. Issues, pool and
    stage items are counted only up to the end of ``last_day`` (UTC)."""
    repo = await get_repo()
    since, until = last_day - timedelta(days=days), last_day - timedelta(days=1)
    pool_until = datetime.combine(last_day + timedelta(days=1), time.min, tzinfo=UTC)
    errors: list[str] = []
    view = _view(view_name, repo)
    results = await evaluate(
        view, repo, since=since, until=until, llm=get_llm(),
        top_k=TOP_K, errors=errors, pool_until=pool_until,
    )
    summary = summarize(results)
    for key, value in asdict(summary).items():
        print(f"{key}: {value}")
    if errors:
        print(f"match_confirm failures: {len(errors)} (pairs left unmatched, see the log)")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    stem = OUT_DIR / f"{last_day.isoformat()}-{view_name}"
    markdown = render_markdown(
        view_name, results, summary, top_k=TOP_K,
        excluded_reference_posts=view.excluded_reference_posts,
        mixed_reference_stories=view.mixed_reference_stories,
    )
    if errors:
        markdown += f"\n{len(errors)} match_confirm call(s) failed; their pairs count as misses.\n"
    stem.with_suffix(".md").write_text(markdown, encoding="utf-8")
    payload = {
        "view": view_name,
        "since": since.isoformat(),
        "until": until.isoformat(),
        "pool_until": pool_until.isoformat(),
        "top_k": TOP_K,
        "excluded_reference_posts": view.excluded_reference_posts,
        "mixed_reference_stories": view.mixed_reference_stories,
        "summary": asdict(summary),
        "days": [asdict(d) for d in results],
        "match_errors": errors,
    }
    stem.with_suffix(".json").write_text(
        json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8"
    )
    print(f"wrote {stem.with_suffix('.md')} and {stem.with_suffix('.json')}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Score a pipeline against consensus events.")
    parser.add_argument("--days", type=int, default=60)
    parser.add_argument("--view", choices=VIEWS, default="legacy")
    parser.add_argument(
        "--until",
        type=date.fromisoformat,
        default=datetime.now(UTC).date(),
        help="last day (YYYY-MM-DD, default today, UTC) whose issues and items are "
        "counted; news dates are scored up to the day before",
    )
    args = parser.parse_args()
    require_local_db()
    setup_logging()
    use_database_ledger()
    asyncio.run(_main(args.days, args.view, args.until))


if __name__ == "__main__":
    main()

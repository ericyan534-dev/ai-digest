"""Score a pipeline against the stored consensus events and write the report.

Usage (from `backend/`): python -m scripts.baseline_report --days 60 [--view legacy]

Writes docs/measurements/<today>-<view>.md and .json at the repository root.
Run scripts.reference_build first so the consensus events exist.
"""

from __future__ import annotations

import argparse
import asyncio
import json
from dataclasses import asdict
from datetime import UTC, datetime, timedelta
from pathlib import Path

from aidigest.db.repo import Repo, get_repo
from aidigest.devdb import require_local_db
from aidigest.llm.factory import get_llm
from aidigest.measure.metrics import summarize
from aidigest.measure.replay import evaluate, render_markdown
from aidigest.measure.views import LegacyView, PipelineView
from scripts._common import setup_logging

OUT_DIR = Path(__file__).resolve().parents[2] / "docs" / "measurements"
VIEWS = ("legacy",)
TOP_K = 3  # the lead counts as hit in the first TOP_K stories of an eligible issue


def _view(name: str, repo: Repo) -> PipelineView:
    if name == "legacy":
        return LegacyView(repo)
    raise ValueError(f"unknown view {name!r}")


async def _main(days: int, view_name: str) -> None:
    repo = await get_repo()
    today = datetime.now(UTC).date()
    since, until = today - timedelta(days=days), today - timedelta(days=1)
    errors: list[str] = []
    results = await evaluate(
        _view(view_name, repo), repo, since=since, until=until, llm=get_llm(),
        top_k=TOP_K, errors=errors,
    )
    summary = summarize(results)
    for key, value in asdict(summary).items():
        print(f"{key}: {value}")
    if errors:
        print(f"match_confirm failures: {len(errors)} (pairs left unmatched, see the log)")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    stem = OUT_DIR / f"{today.isoformat()}-{view_name}"
    markdown = render_markdown(view_name, results, summary, top_k=TOP_K)
    if errors:
        markdown += f"\n{len(errors)} match_confirm call(s) failed; their pairs count as misses.\n"
    stem.with_suffix(".md").write_text(markdown, encoding="utf-8")
    payload = {
        "view": view_name,
        "since": since.isoformat(),
        "until": until.isoformat(),
        "top_k": TOP_K,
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
    args = parser.parse_args()
    require_local_db()
    setup_logging()
    asyncio.run(_main(args.days, args.view))


if __name__ == "__main__":
    main()

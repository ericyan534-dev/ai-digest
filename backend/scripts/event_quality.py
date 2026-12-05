"""Measure event grouping quality on sampled item pairs labelled by the model.

    python -m scripts.event_quality --days 14

Prints the false-merge and split rates and writes
docs/measurements/<today>-event-quality.md at the repository root.
"""

from __future__ import annotations

import argparse
import asyncio
from datetime import UTC, datetime, timedelta
from pathlib import Path
from uuid import uuid4

from aidigest.db.repo import Repo, get_repo
from aidigest.devdb import require_local_db
from aidigest.llm.factory import get_llm
from aidigest.llm.ledger import get_ledger, run_scope
from aidigest.measure.pairs import LabelledPair, Quality, label_pairs, quality, sample_pairs
from scripts._common import setup_logging

OUT_DIR = Path(__file__).resolve().parents[2] / "docs" / "measurements"
TITLE_CHARS = 100


def _rate(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.1%}"


def _markdown(
    *, today: str, days: int, q: Quality, labelled: list[LabelledPair], titles: dict[str, str]
) -> str:
    def title(item_id: str) -> str:
        return titles.get(item_id, item_id)[:TITLE_CHARS].replace("|", "/")

    lines = [
        f"# Event grouping quality, {today}",
        "",
        f"Items published in the last {days} days; pairs sampled at the boundary "
        "(same-event pairs with the lowest cosine, cross-event pairs with the highest) "
        "and labelled by the model.",
        "",
        "| measure | value | labelled pairs |",
        "|---|---|---|",
        f"| false-merge rate (same event, labelled different) | {_rate(q.false_merge_rate)} "
        f"| {q.n_same} |",
        f"| split rate (different events, labelled same) | {_rate(q.split_rate)} | {q.n_cross} |",
        "",
        f"Unusable labels left out: {sum(p.label is None for p in labelled)}.",
        "",
        "## Pairs",
        "",
        "| grouped | label | cosine | item a | item b |",
        "|---|---|---|---|---|",
    ]
    for p in labelled:
        cosine = "" if p.cosine is None else f"{p.cosine:.3f}"
        label = {True: "same", False: "different", None: "unusable"}[p.label]
        grouped = "same" if p.same_event else "different"
        lines.append(
            f"| {grouped} | {label} | {cosine} | {title(p.item_a)} | {title(p.item_b)} |"
        )
    return "\n".join(lines) + "\n"


async def _titles(repo: Repo, labelled: list[LabelledPair]) -> dict[str, str]:
    ids = sorted({i for p in labelled for i in (p.item_a, p.item_b)})
    return {it.id: " ".join(it.title.split()) for it in await repo.get_items_by_ids(ids)}


async def _main(days: int, n_same: int, n_cross: int, seed: int) -> int:
    require_local_db()
    started = datetime.now(UTC)
    today = started.date().isoformat()
    run_id = f"event-quality-{started:%Y%m%dT%H%M%S}-{uuid4().hex[:6]}"
    repo = await get_repo()
    try:
        sampled = await sample_pairs(
            repo, since=started - timedelta(days=days), n_same=n_same, n_cross=n_cross, seed=seed
        )
        with run_scope(run_id):
            labelled = await label_pairs(repo, sampled, llm=get_llm())
        spent = await get_ledger().spent_since(started)
        titles = await _titles(repo, labelled)
    finally:
        await repo.close()

    q = quality(labelled)
    print(f"false_merge_rate={_rate(q.false_merge_rate)} (n={q.n_same})")
    print(f"split_rate={_rate(q.split_rate)} (n={q.n_cross})")
    print(f"unusable={sum(p.label is None for p in labelled)} spent_usd={spent:.4f}")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f"{today}-event-quality.md"
    out.write_text(
        _markdown(today=today, days=days, q=q, labelled=labelled, titles=titles), encoding="utf-8"
    )
    print(f"wrote {out}")
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description="Measure event grouping quality.")
    parser.add_argument("--days", type=int, required=True, help="look-back window in days")
    parser.add_argument("--same", type=int, default=150, help="same-event pairs to sample")
    parser.add_argument("--cross", type=int, default=150, help="cross-event pairs to sample")
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    setup_logging()
    raise SystemExit(asyncio.run(_main(args.days, args.same, args.cross, args.seed)))


if __name__ == "__main__":
    main()

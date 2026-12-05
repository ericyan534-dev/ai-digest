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
from aidigest.events import store, tuning
from aidigest.llm.factory import get_llm
from aidigest.llm.ledger import get_ledger, run_scope
from aidigest.measure.pairs import (
    LabelledPair,
    Population,
    Quality,
    StratumQuality,
    label_pairs,
    pair_population,
    quality,
    sample_pairs,
)
from scripts._common import setup_logging, use_database_ledger

OUT_DIR = Path(__file__).resolve().parents[2] / "docs" / "measurements"
SUMMARY_CHARS = 120


def _with_ci(value: float | None, ci: tuple[float, float] | None) -> str:
    if value is None or ci is None:
        return "n/a"
    return f"{value:.1%} ({ci[0]:.1%} to {ci[1]:.1%})"


def _split(q: StratumQuality) -> str:
    """The split rate; with no split seen, only its upper bound is meaningful."""
    if q.split_ci is not None and q.n_splits == 0:
        return f"at most {q.split_ci[1]:.1%} (95%)"
    return _with_ci(q.split_rate, q.split_ci)


def _recall(q: StratumQuality) -> str:
    if q.recall_ci is None:
        return "n/a"
    if q.n_splits == 0:
        return f"at least {q.recall_ci[0]:.1%} (95%)"
    return _with_ci(q.recall, q.recall_ci)


def _rows(name: str, q: StratumQuality) -> list[str]:
    return [
        f"| {name} | {_with_ci(q.precision, q.precision_ci)} | {_recall(q)} "
        f"| {q.n_false_merges} of {q.n_same} | {_split(q)} | {q.n_splits} of {q.n_cross} |"
    ]


def _markdown(
    *,
    today: str,
    days: int,
    q: Quality,
    population: Population,
    labelled: list[LabelledPair],
    summaries: dict[str, str],
) -> str:
    def summary(item_id: str) -> str:
        text = summaries.get(item_id, "")[:SUMMARY_CHARS].replace("|", "/")
        return f"`{item_id}` {text}"

    lines = [
        f"# Event grouping quality, {today}",
        "",
        f"Items published in the last {days} days: {population.same_pairs} same-event and "
        f"{population.cross_pairs} cross-event pairs. Each quota is half boundary (same-event "
        "pairs with the lowest centred cosine or none, cross-event pairs with the highest) and "
        f"half uniform at random; the boundary half has at most {tuning.PAIR_EVENT_CAP} pairs per "
        "event. The model labelled each pair from both items' title, source, date, text and "
        "summary.",
        "",
        "The headline is the uniform row, a simple random sample: it estimates the whole. "
        "The boundary row is a worst case and is not pooled into it. Ranges are 95% Wilson "
        "intervals; recall scales the uniform rates by the pair counts above.",
        "",
        "| sample | precision | recall | false merges | split rate | splits |",
        "|---|---|---|---|---|---|",
        *_rows("uniform (headline)", q),
        *_rows("boundary (worst case)", q.by_stratum["boundary"]),
        "",
        f"Unusable labels left out: {sum(p.label is None for p in labelled)}.",
        "",
        "## Pairs",
        "",
        "| stratum | grouped | label | cosine | item a | item b |",
        "|---|---|---|---|---|---|",
    ]
    for p in labelled:
        cosine = "" if p.cosine is None else f"{p.cosine:.3f}"
        label = {True: "same", False: "different", None: "unusable"}[p.label]
        grouped = "same" if p.same_event else "different"
        lines.append(
            f"| {p.stratum} | {grouped} | {label} | {cosine} | {summary(p.item_a)} "
            f"| {summary(p.item_b)} |"
        )
    return "\n".join(lines) + "\n"


async def _summaries(repo: Repo, labelled: list[LabelledPair]) -> dict[str, str]:
    ids = sorted({i for p in labelled for i in (p.item_a, p.item_b)})
    return {i: " ".join(f.what.split()) for i, f in (await store.get_facts(repo, ids)).items()}


async def _main(days: int, n_same: int, n_cross: int, seed: int) -> int:
    require_local_db()
    started = datetime.now(UTC)
    today = started.date().isoformat()
    since = started - timedelta(days=days)
    run_id = f"event-quality-{started:%Y%m%dT%H%M%S}-{uuid4().hex[:6]}"
    repo = await get_repo()
    try:
        population = await pair_population(repo, since=since)
        sampled = await sample_pairs(repo, since=since, n_same=n_same, n_cross=n_cross, seed=seed)
        with run_scope(run_id):
            labelled = await label_pairs(repo, sampled, llm=get_llm())
        spent = await get_ledger().spent_since(started)
        summaries = await _summaries(repo, labelled)
    finally:
        await repo.close()

    q = quality(labelled, population)
    for name, part in (("headline (uniform)", q),
                       ("worst case (boundary)", q.by_stratum["boundary"])):  # fmt: skip
        print(
            f"{name}: precision {_with_ci(part.precision, part.precision_ci)} "
            f"[{part.n_false_merges} false merges of {part.n_same}], recall {_recall(part)}, "
            f"split rate {_split(part)} [{part.n_splits} of {part.n_cross}]"
        )
    print(f"unusable={sum(p.label is None for p in labelled)} spent_usd={spent:.4f}")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f"{today}-event-quality.md"
    out.write_text(
        _markdown(today=today, days=days, q=q, population=population, labelled=labelled,
                  summaries=summaries),
        encoding="utf-8",
    )  # fmt: skip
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
    use_database_ledger()
    raise SystemExit(asyncio.run(_main(args.days, args.same, args.cross, args.seed)))


if __name__ == "__main__":
    main()

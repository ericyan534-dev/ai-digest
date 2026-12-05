"""Grouping quality measured on sampled item pairs labelled by the model.

"Same" pairs are two items the pipeline put in one event; "cross" pairs are two
items it put in different events. Each quota is split into two strata:

* ``boundary``: the pairs most likely to be wrong (same-event pairs with the
  lowest centred cosine, or no cosine at all; cross-event pairs with the highest);
* ``uniform``: pairs drawn uniformly at random with the seed.

No event contributes more than ``PAIR_EVENT_CAP`` pairs to the boundary stratum,
so one large or badly split event cannot fill it. The uniform stratum is a
simple random sample with no cap, so its rates estimate the whole and are the
headline; the boundary stratum is a worst case, reported on its own.
"""

from __future__ import annotations

import asyncio
import logging
import math
import random
from collections import Counter
from collections.abc import Iterable
from datetime import UTC, datetime, timedelta
from itertools import combinations
from typing import Any, Literal

import numpy as np
from psycopg.rows import dict_row
from pydantic import BaseModel, ConfigDict

from aidigest.db.repo import Repo
from aidigest.events import store, tuning
from aidigest.events.candidates import corpus_mean
from aidigest.events.consolidate import SAME_SCHEMA, SameReplyError, parse_same
from aidigest.events.models import ItemFacts
from aidigest.events.prompts import PAIR_LABEL, load_prompt
from aidigest.events.text import defuse_tags, utc_date
from aidigest.ingest._health import note_error
from aidigest.llm.base import LLMClient
from aidigest.llm.errors import is_transient
from aidigest.models import Item

log = logging.getLogger("aidigest.measure.pairs")

LABEL_STAGE = "event_assign_retry"
LABEL_CONCURRENCY = 4
# Rows of the similarity matrix computed at once when finding cross-event neighbours.
_CHUNK_ROWS = 256

Stratum = Literal["boundary", "uniform"]
STRATA: tuple[Stratum, ...] = ("boundary", "uniform")


class Pair(BaseModel):
    model_config = ConfigDict(frozen=True)

    item_a: str
    item_b: str
    same_event: bool
    cosine: float | None
    stratum: Stratum = "boundary"


class LabelledPair(Pair):
    label: bool | None


class Population(BaseModel):
    """How many same-event and cross-event item pairs exist in the sampled window."""

    same_pairs: int
    cross_pairs: int


Interval = tuple[float, float]


class StratumQuality(BaseModel):
    """Rates over one set of labelled pairs, each with its 95% Wilson interval.

    ``precision`` is the share of same-event pairs labelled the same event (one
    minus the false-merge rate). ``recall`` estimates the share of truly-same
    pairs the pipeline grouped together, scaling both rates by the population;
    it is given only for the uniform stratum, with a population and both rates.
    """

    false_merge_rate: float | None
    false_merge_ci: Interval | None = None
    split_rate: float | None
    split_ci: Interval | None = None
    precision: float | None
    precision_ci: Interval | None = None
    recall: float | None
    recall_ci: Interval | None = None
    n_same: int
    n_cross: int
    n_false_merges: int = 0
    n_splits: int = 0


class Quality(StratumQuality):
    """The headline rates, from the uniform stratum only, plus both strata.

    The boundary stratum is a worst case and is never pooled into the headline.
    """

    by_stratum: dict[str, StratumQuality] = {}


# ------------------------------------------------------------------ sampling
class _Members:
    """Non-recap members of open events, with centred unit fact embeddings."""

    def __init__(self, rows: list[dict[str, Any]], mean: list[float] | None) -> None:
        self.events_of: dict[str, set[str]] = {}
        self.by_event: dict[str, list[str]] = {}
        raw: dict[str, Any] = {}
        for row in rows:
            self.events_of.setdefault(row["item_id"], set()).add(row["event_id"])
            self.by_event.setdefault(row["event_id"], []).append(row["item_id"])
            if row["embedding"] is not None:
                raw.setdefault(row["item_id"], row["embedding"])
        self.items = sorted(self.events_of)
        centre = np.asarray(mean, dtype=float) if mean is not None else None
        self.vectors: dict[str, np.ndarray] = {}
        for item_id, value in raw.items():
            vec = np.asarray(value, dtype=float)
            if centre is not None and centre.shape == vec.shape:
                vec = vec - centre
            norm = float(np.linalg.norm(vec))
            if norm > 0.0:
                self.vectors[item_id] = vec / norm

    def cosine(self, a: str, b: str) -> float | None:
        va, vb = self.vectors.get(a), self.vectors.get(b)
        if va is None or vb is None or va.shape != vb.shape:
            return None
        return float((va * vb).sum())

    def shares_event(self, a: str, b: str) -> bool:
        return bool(self.events_of[a] & self.events_of[b])

    def same_pairs(self) -> list[tuple[str, str]]:
        found = {
            pair
            for members in self.by_event.values()
            for pair in combinations(sorted(set(members)), 2)
        }
        return sorted(found)


async def _load(repo: Repo, since: datetime) -> _Members:
    async with repo.connection() as conn, conn.cursor(row_factory=dict_row) as cur:
        await cur.execute(
            "SELECT ei.event_id, ei.item_id, f.embedding FROM event_items ei "
            "JOIN events e ON e.id = ei.event_id AND e.status = 'open' "
            "JOIN items i ON i.id = ei.item_id "
            "LEFT JOIN item_facts f ON f.item_id = ei.item_id "
            "WHERE ei.role <> 'recap' AND i.published_at >= %s "
            "ORDER BY ei.event_id, ei.item_id",
            (since,),
        )
        rows = list(await cur.fetchall())
    window = datetime.now(UTC) - timedelta(days=tuning.MEAN_WINDOW_DAYS)
    mean = corpus_mean(await store.fact_embeddings_since(repo, since=window))
    return _Members(rows, mean)


async def pair_population(repo: Repo, *, since: datetime) -> Population:
    """The number of same-event and cross-event pairs ``sample_pairs`` draws from."""
    members = await _load(repo, since)
    same = len(members.same_pairs())
    n = len(members.items)
    return Population(same_pairs=same, cross_pairs=n * (n - 1) // 2 - same)


async def sample_pairs(
    repo: Repo,
    *,
    since: datetime,
    n_same: int = 150,
    n_cross: int = 150,
    seed: int = 7,
) -> list[Pair]:
    """Up to ``n_same`` same-event and ``n_cross`` cross-event pairs among items
    published since ``since`` that are non-recap members of open events.

    Half of each quota (rounded up) is the boundary stratum, capped per event;
    the rest is a simple random sample of all such pairs (no cap, and drawn
    independently of the boundary stratum, so a pair can be in both). The sample
    depends only on the data and ``seed``.
    """
    members = await _load(repo, since)
    rng = random.Random(seed)
    out: list[Pair] = []

    same = [(a, b, members.cosine(a, b)) for a, b in members.same_pairs()]
    events_of = members.events_of
    # Without an embedding the pipeline judged the pair on keys or the model
    # alone, so such pairs are the most doubtful of all.
    doubt = _seeded_sort(same, rng, key=lambda p: (p[2] is not None, p[2] or 0.0))
    boundary = _capped(doubt, events_of, (n_same + 1) // 2)
    uniform = rng.sample(same, min(n_same - len(boundary), len(same)))
    out += [Pair(item_a=a, item_b=b, same_event=True, cosine=c, stratum="boundary")
            for a, b, c in boundary]  # fmt: skip
    out += [Pair(item_a=a, item_b=b, same_event=True, cosine=c, stratum="uniform")
            for a, b, c in uniform]  # fmt: skip

    near = _seeded_sort(_neighbours(members), rng, key=lambda p: -(p[2] or 0.0))
    boundary_x = _capped(near, events_of, (n_cross + 1) // 2)
    uniform_x = _uniform_cross(members, rng, n_cross - len(boundary_x))
    out += [Pair(item_a=a, item_b=b, same_event=False, cosine=c, stratum="boundary")
            for a, b, c in boundary_x]  # fmt: skip
    out += [Pair(item_a=a, item_b=b, same_event=False, cosine=c, stratum="uniform")
            for a, b, c in uniform_x]  # fmt: skip
    return out


Triple = tuple[str, str, float | None]


def _seeded_sort(pairs: list[Triple], rng: random.Random, *, key: Any) -> list[Triple]:
    """``pairs`` sorted by ``key``, ties in an order fixed by ``rng``."""
    shuffled = sorted(pairs)
    rng.shuffle(shuffled)
    return sorted(shuffled, key=key)


def _capped(pairs: Iterable[Triple], events_of: dict[str, set[str]], wanted: int) -> list[Triple]:
    """The first ``wanted`` pairs in order, skipping any that would give one event
    more than ``PAIR_EVENT_CAP`` pairs."""
    used: Counter[str] = Counter()
    out: list[Triple] = []
    for a, b, cos in pairs:
        if len(out) >= wanted:
            break
        touched = events_of[a] | events_of[b]
        if any(used[e] >= tuning.PAIR_EVENT_CAP for e in touched):
            continue
        used.update(touched)
        out.append((a, b, cos))
    return out


def _neighbours(members: _Members) -> list[Triple]:
    """Each embedded item's most similar items in other events, as pairs."""
    ids = sorted(members.vectors)
    if len(ids) < 2:
        return []
    matrix = np.stack([members.vectors[i] for i in ids])
    position = {item_id: n for n, item_id in enumerate(ids)}
    # Positions of each event's embedded members, to blank out same-event columns.
    in_event = {
        event: np.array([position[i] for i in item_ids if i in position], dtype=int)
        for event, item_ids in members.by_event.items()
    }
    k = min(tuning.PAIR_CROSS_NEIGHBOURS, len(ids) - 1)
    found: dict[tuple[str, str], float] = {}
    for start in range(0, len(ids), _CHUNK_ROWS):
        block = matrix[start : start + _CHUNK_ROWS]
        sims = np.einsum("id,jd->ij", block, matrix)
        for r in range(block.shape[0]):
            row = start + r
            a = ids[row]
            for event in members.events_of[a]:
                sims[r, in_event[event]] = -np.inf
            top = np.argpartition(-sims[r], k - 1)[:k]
            for col in top:
                value = float(sims[r, col])
                if not np.isfinite(value):
                    continue
                pair = (a, ids[col]) if a < ids[col] else (ids[col], a)
                found[pair] = value
    return [(a, b, c) for (a, b), c in sorted(found.items())]


def _uniform_cross(members: _Members, rng: random.Random, wanted: int) -> list[Triple]:
    """A simple random sample of cross-event pairs: two items drawn at random,
    redrawn when they share an event or were drawn before."""
    items = members.items
    if wanted <= 0 or len(items) < 2:
        return []
    seen: set[tuple[str, str]] = set()
    out: list[Triple] = []
    for _ in range(wanted * tuning.PAIR_UNIFORM_TRIES):
        if len(out) >= wanted:
            break
        a, b = sorted(rng.sample(items, 2))
        if (a, b) in seen or members.shares_event(a, b):
            continue
        seen.add((a, b))
        out.append((a, b, members.cosine(a, b)))
    return out


# ------------------------------------------------------------------ labelling
async def label_pairs(repo: Repo, pairs: list[Pair], *, llm: LLMClient) -> list[LabelledPair]:
    """Each pair with the model's yes-or-no on whether both items report one event.

    The model sees each item's title, source, the start of its text and its fact
    sentence. An unusable reply or a transient failure (``llm.errors.is_transient``)
    gives ``label=None``. Any other error (budget, configuration) is raised once
    every call has finished.
    """
    ids = sorted({i for p in pairs for i in (p.item_a, p.item_b)})
    facts = await store.get_facts(repo, ids)
    items = {it.id: it for it in await repo.get_items_by_ids(ids)}
    gate = asyncio.Semaphore(LABEL_CONCURRENCY)

    async def ask(pair: Pair) -> bool | None:
        prompt = _prompt(
            [_card(items.get(i), facts.get(i), i) for i in (pair.item_a, pair.item_b)]
        )
        try:
            async with gate:
                reply = await llm.generate_detailed(
                    prompt, stage=LABEL_STAGE, json_schema=SAME_SCHEMA
                )
            return parse_same(reply.text)
        except SameReplyError as exc:
            log.warning("pair label for %s and %s unusable: %s", pair.item_a, pair.item_b, exc)
        except Exception as exc:
            if not is_transient(exc):
                raise
            note_error(exc)
            log.warning("pair label for %s and %s failed: %r", pair.item_a, pair.item_b, exc)
        return None

    outcomes = await asyncio.gather(*(ask(p) for p in pairs), return_exceptions=True)
    fatal = [o for o in outcomes if isinstance(o, BaseException)]
    if fatal:
        raise fatal[0]
    return [
        LabelledPair(**p.model_dump(), label=o if isinstance(o, bool) else None)
        for p, o in zip(pairs, outcomes, strict=True)
    ]


def _card(item: Item | None, facts: ItemFacts | None, item_id: str) -> str:
    title = item.title if item else item_id
    source = item.source if item else "unknown"
    text = ((item.full_text or item.raw_text) if item else "").strip()
    what = facts.what if facts else ""
    published = utc_date(item.published_at).isoformat() if item else "unknown"
    return (
        f"title: {_line(title)}\n"
        f"source: {_line(source)}\n"
        f"published: {published}\n"
        f"text: {_line(text[: tuning.PAIR_TEXT_CHARS])}\n"
        f"summary: {_line(what)}"
    )


def _prompt(cards: list[str]) -> str:
    blocks = [f'<item n="{n}">\n{card}\n</item>' for n, card in enumerate(cards, start=1)]
    return load_prompt(PAIR_LABEL) + "\n\n" + "\n".join(blocks)


def _line(text: str) -> str:
    return defuse_tags(" ".join(text.split()), "item")


# ------------------------------------------------------------------ rates
WILSON_Z = 1.96  # 95% two-sided


def wilson(successes: int, n: int, *, z: float = WILSON_Z) -> Interval | None:
    """The Wilson score interval for ``successes`` out of ``n``; None when n is 0."""
    if n <= 0:
        return None
    p = successes / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def _recall(precision: float, split: float, population: Population) -> float | None:
    grouped_right = precision * population.same_pairs
    missed = split * population.cross_pairs
    total = grouped_right + missed
    return grouped_right / total if total > 0 else None


def _rates(
    labelled: list[LabelledPair], population: Population | None, *, with_recall: bool
) -> StratumQuality:
    same = [p.label for p in labelled if p.same_event and p.label is not None]
    cross = [p.label for p in labelled if not p.same_event and p.label is not None]
    wrong = sum(not x for x in same)
    splits = sum(cross)
    false_merge = wrong / len(same) if same else None
    split = splits / len(cross) if cross else None
    false_merge_ci = wilson(wrong, len(same))
    split_ci = wilson(splits, len(cross))
    precision = None if false_merge is None else 1.0 - false_merge
    precision_ci = None if false_merge_ci is None else (1 - false_merge_ci[1], 1 - false_merge_ci[0])
    recall = recall_ci = None
    if with_recall and population is not None and precision is not None and split is not None:
        recall = _recall(precision, split, population)
        assert precision_ci is not None and split_ci is not None
        low = _recall(precision_ci[0], split_ci[1], population)
        high = _recall(precision_ci[1], split_ci[0], population)
        if low is not None and high is not None:
            recall_ci = (low, high)
    return StratumQuality(
        false_merge_rate=false_merge,
        false_merge_ci=false_merge_ci,
        split_rate=split,
        split_ci=split_ci,
        precision=precision,
        precision_ci=precision_ci,
        recall=recall,
        recall_ci=recall_ci,
        n_same=len(same),
        n_cross=len(cross),
        n_false_merges=wrong,
        n_splits=splits,
    )


def quality(labelled: list[LabelledPair], population: Population | None = None) -> Quality:
    """Error rates with 95% intervals: the headline from the uniform stratum, and
    each stratum on its own. Unlabelled pairs are left out; a rate with no
    labelled pairs is None."""
    by_stratum = {
        s: _rates([p for p in labelled if p.stratum == s], population, with_recall=s == "uniform")
        for s in STRATA
    }
    return Quality(**by_stratum["uniform"].model_dump(), by_stratum=by_stratum)


__all__ = [
    "LABEL_STAGE",
    "LabelledPair",
    "Pair",
    "Population",
    "Quality",
    "STRATA",
    "StratumQuality",
    "label_pairs",
    "pair_population",
    "wilson",
    "quality",
    "sample_pairs",
]

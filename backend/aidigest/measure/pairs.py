"""Grouping quality measured on sampled item pairs labelled by the model.

"Same" pairs are two items the pipeline put in one event; "cross" pairs are two
items it put in different events. Sampling favours the pairs most likely to be
wrong: same-event pairs with the lowest cosine, cross-event pairs with the
highest. The model then says whether each pair reports one real-world event.
"""

from __future__ import annotations

import asyncio
import logging
import random
from datetime import datetime
from itertools import combinations
from typing import Any

import numpy as np
from psycopg.rows import dict_row
from pydantic import BaseModel, ConfigDict

from aidigest.db.repo import Repo
from aidigest.events import store
from aidigest.events.consolidate import SAME_SCHEMA, SameReplyError, parse_same
from aidigest.events.models import ItemFacts
from aidigest.events.prompts import PAIR_LABEL, load_prompt
from aidigest.events.text import defuse_tags, utc_date
from aidigest.llm.base import LLMClient
from aidigest.models import Item

log = logging.getLogger("aidigest.measure.pairs")

LABEL_STAGE = "event_assign_retry"
LABEL_CONCURRENCY = 4
# Cross-event candidates kept per wanted pair before the seeded tie-break.
CROSS_POOL_FACTOR = 4


class Pair(BaseModel):
    model_config = ConfigDict(frozen=True)

    item_a: str
    item_b: str
    same_event: bool
    cosine: float | None


class LabelledPair(Pair):
    label: bool | None


class Quality(BaseModel):
    false_merge_rate: float | None
    split_rate: float | None
    n_same: int
    n_cross: int


# ------------------------------------------------------------------ sampling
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

    Same-event pairs come lowest cosine first, cross-event pairs highest first;
    pairs without a cosine come after those with one. Ties are broken by a
    shuffle seeded with ``seed``, so the sample is the same for the same seed and
    data. Cross-event pairs need both fact embeddings.
    """
    members = await _members(repo, since)
    events_of: dict[str, set[str]] = {}
    by_event: dict[str, list[str]] = {}
    vectors: dict[str, np.ndarray] = {}
    for row in members:
        events_of.setdefault(row["item_id"], set()).add(row["event_id"])
        by_event.setdefault(row["event_id"], []).append(row["item_id"])
        if row["embedding"] is not None and row["item_id"] not in vectors:
            vectors[row["item_id"]] = _unit(row["embedding"])
    rng = random.Random(seed)

    same: dict[tuple[str, str], float | None] = {}
    for item_ids in by_event.values():
        for a, b in combinations(sorted(set(item_ids)), 2):
            same[(a, b)] = _cos(vectors.get(a), vectors.get(b))
    same_pairs = _ordered(same, rng, highest_first=False)[:n_same]

    cross_pairs = _ordered(_cross(vectors, events_of, n_cross), rng, highest_first=True)
    return [
        *(Pair(item_a=a, item_b=b, same_event=True, cosine=c) for (a, b), c in same_pairs),
        *(Pair(item_a=a, item_b=b, same_event=False, cosine=c) for (a, b), c in cross_pairs[:n_cross]),
    ]


async def _members(repo: Repo, since: datetime) -> list[dict[str, Any]]:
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
        return list(await cur.fetchall())


def _unit(value: Any) -> np.ndarray:
    vec = np.asarray(value, dtype=float)
    norm = float(np.linalg.norm(vec))
    return vec / norm if norm else vec


def _cos(a: np.ndarray | None, b: np.ndarray | None) -> float | None:
    if a is None or b is None or a.shape != b.shape:
        return None
    return float((a * b).sum())


def _cross(
    vectors: dict[str, np.ndarray], events_of: dict[str, set[str]], wanted: int
) -> dict[tuple[str, str], float | None]:
    """The most similar pairs of embedded items that share no event."""
    ids = sorted(vectors)
    if len(ids) < 2 or wanted <= 0:
        return {}
    matrix = np.stack([vectors[i] for i in ids])
    sims = matrix @ matrix.T
    rows, cols = np.triu_indices(len(ids), k=1)
    values = sims[rows, cols]
    order = np.argsort(-values, kind="stable")
    out: dict[tuple[str, str], float | None] = {}
    limit = wanted * CROSS_POOL_FACTOR
    for k in order:
        a, b = ids[rows[k]], ids[cols[k]]
        if events_of[a] & events_of[b]:
            continue
        out[(a, b)] = float(values[k])
        if len(out) >= limit:
            break
    return out


def _ordered(
    pairs: dict[tuple[str, str], float | None], rng: random.Random, *, highest_first: bool
) -> list[tuple[tuple[str, str], float | None]]:
    """Pairs by cosine (pairs without one last), ties in seeded random order."""
    items = sorted(pairs.items())
    rng.shuffle(items)

    def key(entry: tuple[tuple[str, str], float | None]) -> tuple[bool, float]:
        cosine = entry[1]
        if cosine is None:
            return (True, 0.0)
        return (False, -cosine if highest_first else cosine)

    return sorted(items, key=key)


# ------------------------------------------------------------------ labelling
async def label_pairs(repo: Repo, pairs: list[Pair], *, llm: LLMClient) -> list[LabelledPair]:
    """Each pair with the model's yes-or-no on whether both items report one event.

    An unusable reply gives ``label=None``. Other errors are raised after every
    pair has been asked.
    """
    ids = sorted({i for p in pairs for i in (p.item_a, p.item_b)})
    facts = await store.get_facts(repo, ids)
    items = {it.id: it for it in await repo.get_items_by_ids(ids)}
    gate = asyncio.Semaphore(LABEL_CONCURRENCY)

    async def ask(pair: Pair) -> bool | None:
        prompt = _prompt(
            [_card(items.get(i), facts.get(i), i) for i in (pair.item_a, pair.item_b)]
        )
        async with gate:
            reply = await llm.generate_detailed(prompt, stage=LABEL_STAGE, json_schema=SAME_SCHEMA)
        try:
            return parse_same(reply.text)
        except SameReplyError as exc:
            log.warning("pair label for %s and %s unusable: %s", pair.item_a, pair.item_b, exc)
            return None

    outcomes = await asyncio.gather(*(ask(p) for p in pairs), return_exceptions=True)
    unexpected = [o for o in outcomes if isinstance(o, BaseException)]
    if unexpected:
        raise unexpected[0]
    return [
        LabelledPair(**p.model_dump(), label=o if isinstance(o, bool) else None)
        for p, o in zip(pairs, outcomes, strict=True)
    ]


def _card(item: Item | None, facts: ItemFacts | None, item_id: str) -> str:
    what = (facts.what if facts else "") or (item.title if item else item_id)
    entities = ", ".join(facts.entities) if facts else ""
    when = (facts.event_date if facts else None) or (utc_date(item.published_at) if item else None)
    return (
        f"what: {_inert(what)}\n"
        f"entities: {_inert(entities)}\n"
        f"date: {when.isoformat() if when else 'unknown'}"
    )


def _prompt(cards: list[str]) -> str:
    blocks = [f'<item n="{n}">\n{card}\n</item>' for n, card in enumerate(cards, start=1)]
    return load_prompt(PAIR_LABEL) + "\n\n" + "\n".join(blocks)


def _inert(text: str) -> str:
    return defuse_tags(" ".join(text.split()), "item")


# ------------------------------------------------------------------ rates
def quality(labelled: list[LabelledPair]) -> Quality:
    """Error rates over the labelled pairs; unlabelled pairs are left out."""
    same = [p.label for p in labelled if p.same_event and p.label is not None]
    cross = [p.label for p in labelled if not p.same_event and p.label is not None]
    return Quality(
        false_merge_rate=(sum(not x for x in same) / len(same)) if same else None,
        split_rate=(sum(cross) / len(cross)) if cross else None,
        n_same=len(same),
        n_cross=len(cross),
    )


__all__ = [
    "LABEL_STAGE",
    "LabelledPair",
    "Pair",
    "Quality",
    "label_pairs",
    "quality",
    "sample_pairs",
]

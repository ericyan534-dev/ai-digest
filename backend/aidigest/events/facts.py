"""Read each item once into structured facts.

Papers, aggregator recaps and low-signal off-topic community posts are read by
rules. Everything else goes to the model in small batches; a batch reply that
cannot be used, or that leaves items out, is retried one item at a time.
"""

from __future__ import annotations

import asyncio
import json
import logging
from datetime import date, datetime
from typing import Any, get_args

from aidigest.db.repo import Repo
from aidigest.events import store, tuning
from aidigest.events.models import Decision, EventType, ItemFacts, ItemKind, Topic
from aidigest.events.prompts import ITEM_EXTRACT, load_prompt
from aidigest.events.text import defuse_tags, utc_date
from aidigest.ingest._health import note_error
from aidigest.ingest._util import is_ai_relevant
from aidigest.ingest.config import source_by_name
from aidigest.llm.base import LLMClient
from aidigest.llm.errors import is_transient
from aidigest.llm.ledger import current_run_id
from aidigest.models import Family, Item
from aidigest.process._signals import engagement_score

logger = logging.getLogger("aidigest.events.facts")

STAGE = "item_extract"
PAPER_SOURCES = frozenset({"arxiv", "hf_papers"})

_KINDS: tuple[str, ...] = get_args(ItemKind)
_EVENT_TYPES: tuple[str, ...] = get_args(EventType)
_TOPICS: tuple[str, ...] = get_args(Topic)

# No length, count or numeric bounds: the API rejects schemas with too many states.
# Bounds are enforced after parsing.
_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "items": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "n": {"type": "integer"},
                    "relevant": {"type": "boolean"},
                    "kind": {"type": "string", "enum": list(_KINDS)},
                    "event_type": {"type": "string", "enum": list(_EVENT_TYPES)},
                    "what": {"type": "string"},
                    "entities": {"type": "array", "items": {"type": "string"}},
                    "event_date": {"type": "string", "nullable": True},
                    "topic": {"type": "string", "enum": list(_TOPICS)},
                },
                "required": [
                    "n", "relevant", "kind", "event_type", "what", "entities", "event_date",
                    "topic",
                ],
            },
        }
    },
    "required": ["items"],
}  # fmt: skip


class FactsError(RuntimeError):
    """The model's reply could not be read as facts."""


# ------------------------------------------------------------------ rules
def rule_facts(item: Item) -> ItemFacts | None:
    """Facts decided without the model, or None when the item needs reading."""
    if item.source in PAPER_SOURCES:
        authors = [a.strip() for a in (item.author or "").split(",") if a.strip()]
        return ItemFacts(
            item_id=item.id,
            relevant=True,
            kind="paper",
            event_type="paper",
            topic="research",
            what=item.title,
            entities=authors[: tuning.PAPER_AUTHOR_ENTITIES],
            event_date=utc_date(item.published_at),
            method="rule",
        )
    spec = source_by_name(item.source)
    if spec is not None and (spec.aggregator or spec.is_recap_title(item.title)):
        return ItemFacts(item_id=item.id, relevant=True, kind="recap", method="rule")
    if (
        item.family is Family.COMMUNITY
        and engagement_score(item) < tuning.LOW_SIGNAL_ENGAGEMENT
        and not is_ai_relevant(item.title)
    ):
        return ItemFacts(item_id=item.id, relevant=False, kind="other", method="rule")
    return None


# ------------------------------------------------------------ model path
async def extract_batch(items: list[Item], *, llm: LLMClient) -> list[ItemFacts]:
    """Model-read facts for ``items``; items that cannot be read are left out.

    The batch is asked once. Items the reply leaves out, or every item when the
    reply is unusable, are asked again one at a time. A failed call for the whole
    batch is raised; a transient failure asking for one item leaves it out.
    """
    facts, _ = await _extract(items, llm=llm)
    return facts


async def _extract(items: list[Item], *, llm: LLMClient) -> tuple[list[ItemFacts], set[str]]:
    """``extract_batch``, also returning the ids of items whose single-item call
    failed transiently (not read, and not a failure of the item)."""
    unreached: set[str] = set()
    try:
        found = await _ask(items, llm=llm)
    except FactsError as exc:
        note_error(exc)
        logger.warning("item_extract reply for %d item(s) unusable: %s", len(items), exc)
        if len(items) == 1:
            return [], unreached
        found = {}
    out = list(found.values())
    if len(items) == 1:
        if not out:
            _no_facts(items[0])
        return out, unreached
    for item in items:
        if item.id in found:
            continue
        try:
            single = await _ask([item], llm=llm)
        except FactsError as exc:
            note_error(exc)
            logger.warning("item_extract reply for %s unusable: %s", item.id, exc)
            continue
        except Exception as exc:
            if not is_transient(exc):
                raise
            note_error(exc)
            logger.warning("item_extract call for %s failed: %r", item.id, exc)
            unreached.add(item.id)
            continue
        if not single:
            _no_facts(item)
        out.extend(single.values())
    return out, unreached


def _no_facts(item: Item) -> None:
    """Leave a trace for a readable reply that still gave nothing usable for ``item``."""
    message = f"item_extract reply gave no usable facts for {item.id}"
    note_error(message)
    logger.warning(message)


async def _ask(items: list[Item], *, llm: LLMClient) -> dict[str, ItemFacts]:
    """One model call; facts by item id for the items the reply covers.

    Raises FactsError when the reply as a whole cannot be used.
    """
    result = await llm.generate_detailed(_prompt(items), stage=STAGE, json_schema=_SCHEMA)
    try:
        payload = json.loads(result.text)
    except (json.JSONDecodeError, TypeError) as exc:
        raise FactsError(f"reply is not JSON: {exc}") from exc
    entries = payload.get("items") if isinstance(payload, dict) else None
    if not isinstance(entries, list):
        raise FactsError("reply has no 'items' list")
    found: dict[str, ItemFacts] = {}
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        n = entry.get("n")
        if not isinstance(n, int) or isinstance(n, bool) or not 1 <= n <= len(items):
            continue
        item = items[n - 1]
        if item.id in found:
            continue
        parsed = _entry_facts(entry, item)
        if parsed is not None:
            found[item.id] = parsed
    return found


def _entry_facts(entry: dict[str, Any], item: Item) -> ItemFacts | None:
    relevant = entry.get("relevant")
    if not isinstance(relevant, bool):
        return None
    what = entry.get("what")
    raw_entities = entry.get("entities")
    entities = [
        e.strip() for e in (raw_entities if isinstance(raw_entities, list) else [])
        if isinstance(e, str) and e.strip()
    ]  # fmt: skip
    return ItemFacts.model_validate(
        {
            "item_id": item.id,
            "relevant": relevant,
            "kind": _choice(entry.get("kind"), _KINDS),
            "event_type": _choice(entry.get("event_type"), _EVENT_TYPES),
            "what": what.strip()[: tuning.FACT_WHAT_MAX_CHARS] if isinstance(what, str) else "",
            "entities": list(dict.fromkeys(entities))[: tuning.FACT_MAX_ENTITIES],
            "event_date": _event_date(entry.get("event_date"), item.published_at),
            "topic": _choice(entry.get("topic"), _TOPICS),
            "method": "llm",
        }
    )


def _choice(value: Any, allowed: tuple[str, ...]) -> str:
    return value if isinstance(value, str) and value in allowed else "other"


def _event_date(value: Any, published_at: datetime) -> date | None:
    if not isinstance(value, str):
        return None
    try:
        when = date.fromisoformat(value.strip()[:10])
    except ValueError:
        return None
    if abs((when - utc_date(published_at)).days) > tuning.EVENT_DATE_MAX_DRIFT_DAYS:
        return None
    return when


def _prompt(items: list[Item]) -> str:
    blocks = []
    for n, item in enumerate(items, start=1):
        text = (item.full_text or item.raw_text).strip()[: tuning.EXTRACT_TEXT_CHARS]
        blocks.append(
            f'<item n="{n}">\n'
            f"source: {_inert(item.source)}\n"
            f"published: {utc_date(item.published_at).isoformat()}\n"
            f"title: {_inert(_one_line(item.title))}\n"
            f"text:\n{_inert(text)}\n"
            "</item>"
        )
    return load_prompt(ITEM_EXTRACT) + "\n\n" + "\n".join(blocks)


def _inert(text: str) -> str:
    return defuse_tags(text, "item")


def _one_line(text: str) -> str:
    return " ".join(text.split())


# ------------------------------------------------------------- embedding
async def embed_facts(
    facts: list[ItemFacts], items_by_id: dict[str, Item], *, llm: LLMClient
) -> list[ItemFacts]:
    """Facts with embeddings of ``"<what> | <title>"`` (the title alone when there is
    no ``what``) added for the relevant ones.

    A transient embedding failure leaves that batch's facts without embeddings;
    the next ``extract_pending`` run embeds them again. Other errors are raised.
    """
    by_id = {f.item_id: f for f in facts}
    todo = [f for f in facts if f.relevant and f.item_id in items_by_id]
    for start in range(0, len(todo), tuning.EMBED_BATCH_SIZE):
        batch = todo[start : start + tuning.EMBED_BATCH_SIZE]
        texts = [_embed_text(f, items_by_id[f.item_id]) for f in batch]
        try:
            vectors = await llm.embed(texts, task_type="CLUSTERING")
        except Exception as exc:
            if not is_transient(exc):
                raise
            note_error(exc)
            logger.warning("embedding %d facts failed: %s", len(batch), exc)
            continue
        if len(vectors) != len(batch):
            note_error(f"embedding returned {len(vectors)} vectors for {len(batch)} facts")
            logger.warning("embedding returned %d vectors for %d facts", len(vectors), len(batch))
            continue
        for f, vec in zip(batch, vectors, strict=True):
            by_id[f.item_id] = f.model_copy(update={"embedding": [float(x) for x in vec]})
    return [by_id[f.item_id] for f in facts]


def _embed_text(facts: ItemFacts, item: Item) -> str:
    return f"{facts.what} | {item.title}" if facts.what else item.title


def _unembedded(facts: list[ItemFacts]) -> int:
    return sum(1 for f in facts if f.relevant and f.embedding is None)


# ---------------------------------------------------------------- pending
async def extract_pending(
    repo: Repo,
    *,
    llm: LLMClient,
    since: datetime,
    limit: int = 2000,
    batch_size: int = tuning.EXTRACT_BATCH_SIZE,
    concurrency: int = tuning.EXTRACT_CONCURRENCY,
) -> dict[str, int]:
    """Read every item published since ``since`` that has no facts yet.

    First, relevant facts stored without an embedding are embedded again (up to
    ``limit`` of them, on top of up to ``limit`` new items). Facts
    are stored batch by batch. An item the model cannot read gets a ``failed``
    decision and no facts, so a later run tries it again; after
    ``EXTRACT_MAX_ATTEMPTS`` failures it is stored as irrelevant with
    ``method="gave_up"`` and a ``gave_up`` decision. When a batch raises, the other batches finish and are
    stored before the error is re-raised.

    A batch whose model call fails transiently (``llm.errors.is_transient``) is
    skipped: its items stay pending for the next run and the failure does not count
    towards their attempts.

    Returns counts: ``rule``, ``llm``, ``failed``, ``gave_up``, ``embed_failed``
    (relevant facts left without an embedding) and ``transient`` (items left for
    the next run because the model could not be reached).
    """
    counts = {
        "rule": 0, "llm": 0, "failed": 0, "gave_up": 0, "embed_failed": 0, "transient": 0,
    }  # fmt: skip
    run_id = current_run_id()

    unembedded = await store.facts_without_embedding(repo, since=since, limit=limit)
    if unembedded:
        items_by_id = {it.id: it for it, _ in unembedded}
        redone = await embed_facts([f for _, f in unembedded], items_by_id, llm=llm)
        await store.save_facts(repo, [f for f in redone if f.embedding is not None])
        counts["embed_failed"] += _unembedded(redone)

    items = await store.items_without_facts(repo, since=since, limit=limit)
    by_id = {it.id: it for it in items}
    ruled: list[ItemFacts] = []
    pending: list[Item] = []
    for item in items:
        decided = rule_facts(item)
        if decided is None:
            pending.append(item)
        else:
            ruled.append(decided)
    if ruled:
        ruled = await embed_facts(ruled, by_id, llm=llm)
        await store.save_facts(repo, ruled)
        counts["rule"] = len(ruled)
        counts["embed_failed"] += _unembedded(ruled)

    attempts = await store.failed_attempts(repo, [it.id for it in pending])

    async def give_up(item: Item) -> None:
        failures = attempts.get(item.id, 0)
        message = f"item_extract gave up on {item.id} after {failures} failed attempts"
        note_error(message)
        logger.warning(message)
        # Stored as irrelevant so it stops costing calls; method "gave_up" keeps these
        # rows apart from real rule decisions, so they can be found and reset.
        await store.save_facts(
            repo, [ItemFacts(item_id=item.id, relevant=False, kind="other", method="gave_up")]
        )
        await store.log_decision(
            repo,
            Decision(
                stage="facts",
                subject=item.id,
                verdict="gave_up",
                detail={"failed_attempts": attempts.get(item.id, 0)},
                run_id=run_id,
            ),
        )
        counts["gave_up"] += 1

    to_read: list[Item] = []
    for item in pending:
        if attempts.get(item.id, 0) >= tuning.EXTRACT_MAX_ATTEMPTS:
            await give_up(item)
        else:
            to_read.append(item)

    gate = asyncio.Semaphore(max(1, concurrency))

    async def run(batch: list[Item]) -> None:
        async with gate:
            try:
                got, unreached = await _extract(batch, llm=llm)
            except Exception as exc:
                if not is_transient(exc):
                    raise
                note_error(exc)
                logger.warning("item_extract call for %d item(s) failed: %r", len(batch), exc)
                counts["transient"] += len(batch)
                return
            if got:
                got = await embed_facts(got, by_id, llm=llm)
                await store.save_facts(repo, got)
                counts["embed_failed"] += _unembedded(got)
            counts["llm"] += len(got)
            done = {f.item_id for f in got}
            for item in batch:
                if item.id in done:
                    continue
                if item.id in unreached:
                    counts["transient"] += 1
                    continue
                counts["failed"] += 1
                attempts[item.id] = attempts.get(item.id, 0) + 1
                await store.log_decision(
                    repo,
                    Decision(
                        stage="facts",
                        subject=item.id,
                        verdict="failed",
                        detail={"reason": "model reply unusable for this item"},
                        run_id=run_id,
                    ),
                )
                if attempts[item.id] >= tuning.EXTRACT_MAX_ATTEMPTS:
                    await give_up(item)

    size = max(1, batch_size)
    outcomes = await asyncio.gather(
        *(run(to_read[i : i + size]) for i in range(0, len(to_read), size)),
        return_exceptions=True,
    )
    unexpected = [o for o in outcomes if isinstance(o, BaseException)]
    for extra in unexpected[1:]:
        logger.error("item_extract batch also failed: %r", extra)
    if unexpected:
        raise unexpected[0]
    return counts


__all__ = [
    "FactsError",
    "PAPER_SOURCES",
    "STAGE",
    "embed_facts",
    "extract_batch",
    "extract_pending",
    "rule_facts",
]

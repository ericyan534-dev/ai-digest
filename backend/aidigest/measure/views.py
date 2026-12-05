"""How a pipeline looks to the measurement harness: its issues, its pool, its funnel stages."""

from __future__ import annotations

import json
from datetime import datetime
from typing import Any, Literal, Protocol

from psycopg.rows import dict_row
from pydantic import BaseModel

from aidigest.db.repo import Repo
from aidigest.measure.fetch import is_reference_post
from aidigest.models import DailyDigest

POOL_TEXT_CHARS = 500


class Candidate(BaseModel):
    """Something a pipeline holds that may report a consensus event."""

    key: str
    title: str
    text: str = ""
    at: datetime
    embedding: list[float] | None = None
    # True for an issue story kept only to hold its rank: it is never matched
    matchable: bool = True


class IssueView(BaseModel):
    """One delivered issue: its candidates in the order the reader sees them."""

    issue_id: str
    created_at: datetime
    ranked: list[Candidate]


class PipelineView(Protocol):
    name: str

    async def issues(self, *, start: datetime, end: datetime) -> list[IssueView]:
        """Issues created from ``start`` to ``end`` inclusive, oldest first."""
        ...

    async def pool(self, *, start: datetime, end: datetime) -> list[Candidate]:
        """Everything ingested from ``start`` to ``end`` inclusive."""
        ...

    async def stages(self, *, start: datetime, end: datetime) -> dict[str, list[Candidate]]:
        """Funnel stages between pool and issue, by name (may be empty)."""
        ...


def _embedding(value: Any) -> list[float] | None:
    return None if value is None else [float(x) for x in value]


class LegacyView:
    """The current pipeline: daily digests, stories and items.

    The reference newsletters' own posts (``fetch.is_reference_post``) are never
    candidates: they are left out of the pool and the stages and out of a story's
    text. A story built only from them keeps its rank in the issue but is marked
    not matchable, so the stories after it do not move up.
    """

    name = "legacy"

    def __init__(self, repo: Repo) -> None:
        self.repo = repo
        # reference posts in the range loaded by the last ``pool`` call
        self.excluded_reference_posts = 0
        # stories in the last ``issues`` call that mix reference posts with other items
        self.mixed_reference_stories = 0

    async def issues(self, *, start: datetime, end: datetime) -> list[IssueView]:
        async with self.repo.connection() as conn, conn.cursor(row_factory=dict_row) as cur:
            await cur.execute(
                "SELECT id, content, created_at FROM digests WHERE kind = 'daily' "
                "AND created_at >= %s AND created_at <= %s ORDER BY created_at, id",
                (start, end),
            )
            rows = await cur.fetchall()
        digests = []
        for row in rows:
            content = row["content"]
            if isinstance(content, str):
                content = json.loads(content)
            digests.append((row, DailyDigest.model_validate(content)))
        story_ids = sorted(
            {s.story_id for _, d in digests for sec in d.sections for s in sec.summaries}
        )
        members, mixed = await self._story_members(story_ids)
        self.mixed_reference_stories = len(mixed)
        out: list[IssueView] = []
        for row, digest in digests:
            ranked: list[Candidate] = []
            seen: set[str] = set()
            for section in digest.sections:
                for summary in section.summaries:
                    if summary.story_id in seen:
                        continue
                    seen.add(summary.story_id)
                    titles = members.get(summary.story_id)
                    # every member item is a reference post: keep the rank only
                    matchable = titles is None or bool(titles)
                    text = "\n".join([summary.takeaway, *(titles or [])])
                    ranked.append(
                        Candidate(
                            key=summary.story_id, title=summary.title, text=text,
                            at=row["created_at"], matchable=matchable,
                        )
                    )
            out.append(IssueView(issue_id=row["id"], created_at=row["created_at"], ranked=ranked))
        return out

    async def _story_members(
        self, story_ids: list[str]
    ) -> tuple[dict[str, list[str]], set[str]]:
        """Titles of each story's member items (from ``story_items``), reference
        posts left out, and the ids of stories that mix reference posts with other
        items. A story whose members are all reference posts maps to an empty list;
        a story with no recorded members is absent."""
        if not story_ids:
            return {}, set()
        async with self.repo.connection() as conn:
            cur = await conn.execute(
                "SELECT si.story_id, i.source, i.title FROM story_items si "
                "JOIN items i ON i.id = si.item_id WHERE si.story_id = ANY(%s) "
                "ORDER BY si.story_id, i.fetched_at, i.id",
                (story_ids,),
            )
            rows = await cur.fetchall()
        out: dict[str, list[str]] = {}
        with_reference: set[str] = set()
        for story_id, source, title in rows:
            titles = out.setdefault(story_id, [])
            if is_reference_post(source, title):
                with_reference.add(story_id)
            else:
                titles.append(title)
        return out, {s for s in with_reference if out[s]}

    async def _items(
        self,
        start: datetime,
        end: datetime,
        *,
        in_story: bool,
        time_column: Literal["fetched_at", "published_at"] = "fetched_at",
    ) -> tuple[list[Candidate], int]:
        """Items whose ``time_column`` lies in ``[start, end]``, with ``at`` set to it,
        reference posts left out; and the number left out."""
        story_filter = (
            "AND EXISTS (SELECT 1 FROM story_items si WHERE si.item_id = i.id) "
            if in_story
            else ""
        )
        async with self.repo.connection() as conn, conn.cursor(row_factory=dict_row) as cur:
            await cur.execute(
                f"SELECT i.id, i.source, i.title, left(i.raw_text, %s) AS text, "
                f"i.{time_column} AS at, i.embedding "
                f"FROM items i WHERE i.{time_column} >= %s AND i.{time_column} <= %s "
                f"{story_filter}ORDER BY i.{time_column}, i.id",
                (POOL_TEXT_CHARS, start, end),
            )
            rows = await cur.fetchall()
        kept = [r for r in rows if not is_reference_post(r["source"], r["title"])]
        candidates = [
            Candidate(
                key=r["id"], title=r["title"], text=r["text"], at=r["at"],
                embedding=_embedding(r["embedding"]),
            )
            for r in kept
        ]
        return candidates, len(rows) - len(kept)

    async def pool(self, *, start: datetime, end: datetime) -> list[Candidate]:
        pool, self.excluded_reference_posts = await self._items(start, end, in_story=False)
        return pool

    async def stages(self, *, start: datetime, end: datetime) -> dict[str, list[Candidate]]:
        in_story, _ = await self._items(start, end, in_story=True)
        return {"in_story": in_story}


class PublishedPoolView(LegacyView):
    """``LegacyView`` with the pool dated by each item's ``published_at``.

    Items backfilled long after publication then count on the day they were
    published, not the day they were fetched. Issues and stages are as in
    ``LegacyView``.
    """

    name = "published_pool"

    async def pool(self, *, start: datetime, end: datetime) -> list[Candidate]:
        pool, self.excluded_reference_posts = await self._items(
            start, end, in_story=False, time_column="published_at"
        )
        return pool


class EventsView:
    """The events pipeline: items, their facts and the events they were grouped into.

    Items count on the day they were published (many were backfilled long after),
    so item candidates carry ``published_at``; events carry ``first_seen_at``.
    """

    name = "events"

    def __init__(self, repo: Repo) -> None:
        self.repo = repo

    async def issues(self, *, start: datetime, end: datetime) -> list[IssueView]:
        return []

    async def pool(self, *, start: datetime, end: datetime) -> list[Candidate]:
        return await self._items(start, end, "")

    async def stages(self, *, start: datetime, end: datetime) -> dict[str, list[Candidate]]:
        relevant = "AND f.relevant "
        # Any membership counts, a recap's link to an event included: the item was placed.
        in_event = "AND EXISTS (SELECT 1 FROM event_items ei WHERE ei.item_id = i.id) "
        return {
            "relevant": await self._items(start, end, relevant),
            "in_event": await self._items(start, end, in_event),
            "event": await self._events(start, end),
        }

    async def _items(self, start: datetime, end: datetime, condition: str) -> list[Candidate]:
        # The pool shows every item with its own embedding; the stages, which only
        # hold items with facts, prefer the fact embedding the pipeline groups by.
        embedding = "COALESCE(f.embedding, i.embedding)" if condition else "i.embedding"
        async with self.repo.connection() as conn, conn.cursor(row_factory=dict_row) as cur:
            await cur.execute(
                f"SELECT i.id, i.title, left(i.raw_text, %s) AS text, i.published_at, "
                f"{embedding} AS embedding "
                "FROM items i LEFT JOIN item_facts f ON f.item_id = i.id "
                "WHERE i.published_at >= %s AND i.published_at <= %s "
                f"{condition}ORDER BY i.published_at, i.id",
                (POOL_TEXT_CHARS, start, end),
            )
            rows = await cur.fetchall()
        return [
            Candidate(
                key=r["id"], title=r["title"], text=r["text"] or "", at=r["published_at"],
                embedding=_embedding(r["embedding"]),
            )
            for r in rows
        ]

    async def _events(self, start: datetime, end: datetime) -> list[Candidate]:
        async with self.repo.connection() as conn, conn.cursor(row_factory=dict_row) as cur:
            await cur.execute(
                "SELECT e.id, e.title, f.what, e.first_seen_at, e.embedding FROM events e "
                "LEFT JOIN item_facts f ON f.item_id = e.primary_item_id "
                "WHERE e.status = 'open' AND e.first_seen_at >= %s AND e.first_seen_at <= %s "
                "ORDER BY e.first_seen_at, e.id",
                (start, end),
            )
            rows = await cur.fetchall()
        return [
            Candidate(
                key=r["id"], title=r["title"], text=r["what"] or "", at=r["first_seen_at"],
                embedding=_embedding(r["embedding"]),
            )
            for r in rows
        ]

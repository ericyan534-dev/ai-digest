"""How a pipeline looks to the measurement harness: its issues, its pool, its funnel stages."""

from __future__ import annotations

import json
from datetime import datetime
from typing import Any, Protocol

from psycopg.rows import dict_row
from pydantic import BaseModel

from aidigest.db.repo import Repo
from aidigest.models import DailyDigest

POOL_TEXT_CHARS = 500


class Candidate(BaseModel):
    """Something a pipeline holds that may report a consensus event."""

    key: str
    title: str
    text: str = ""
    at: datetime
    embedding: list[float] | None = None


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
    """The current pipeline: daily digests, stories and items."""

    name = "legacy"

    def __init__(self, repo: Repo) -> None:
        self.repo = repo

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
        item_titles = await self._item_titles(story_ids)
        out: list[IssueView] = []
        for row, digest in digests:
            ranked: list[Candidate] = []
            seen: set[str] = set()
            for section in digest.sections:
                for summary in section.summaries:
                    if summary.story_id in seen:
                        continue
                    seen.add(summary.story_id)
                    text = "\n".join([summary.takeaway, *item_titles.get(summary.story_id, [])])
                    ranked.append(
                        Candidate(
                            key=summary.story_id, title=summary.title, text=text,
                            at=row["created_at"],
                        )
                    )
            out.append(IssueView(issue_id=row["id"], created_at=row["created_at"], ranked=ranked))
        return out

    async def _item_titles(self, story_ids: list[str]) -> dict[str, list[str]]:
        if not story_ids:
            return {}
        async with self.repo.connection() as conn:
            cur = await conn.execute(
                "SELECT si.story_id, i.title FROM story_items si "
                "JOIN items i ON i.id = si.item_id WHERE si.story_id = ANY(%s) "
                "ORDER BY si.story_id, i.fetched_at, i.id",
                (story_ids,),
            )
            rows = await cur.fetchall()
        out: dict[str, list[str]] = {}
        for story_id, title in rows:
            out.setdefault(story_id, []).append(title)
        return out

    async def _items(self, start: datetime, end: datetime, *, in_story: bool) -> list[Candidate]:
        story_filter = (
            "AND EXISTS (SELECT 1 FROM story_items si WHERE si.item_id = i.id) "
            if in_story
            else ""
        )
        async with self.repo.connection() as conn, conn.cursor(row_factory=dict_row) as cur:
            await cur.execute(
                "SELECT i.id, i.title, left(i.raw_text, %s) AS text, i.fetched_at, i.embedding "
                "FROM items i WHERE i.fetched_at >= %s AND i.fetched_at <= %s "
                f"{story_filter}ORDER BY i.fetched_at, i.id",
                (POOL_TEXT_CHARS, start, end),
            )
            rows = await cur.fetchall()
        return [
            Candidate(
                key=r["id"], title=r["title"], text=r["text"], at=r["fetched_at"],
                embedding=_embedding(r["embedding"]),
            )
            for r in rows
        ]

    async def pool(self, *, start: datetime, end: datetime) -> list[Candidate]:
        return await self._items(start, end, in_story=False)

    async def stages(self, *, start: datetime, end: datetime) -> dict[str, list[Candidate]]:
        return {"in_story": await self._items(start, end, in_story=True)}

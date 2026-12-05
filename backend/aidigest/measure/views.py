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
    # reference posts in the range loaded by the last ``pool`` call
    excluded_reference_posts: int
    # candidates in the last ``issues`` (or event stage) call that mix a reference
    # post with other items
    mixed_reference_stories: int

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
    The reference newsletters' own posts are left out as in ``LegacyView``: they
    are never pool or stage items, never part of an event's text or embedding,
    and an event whose every non-recap member is one is not an event candidate.
    """

    name = "events"

    def __init__(self, repo: Repo) -> None:
        self.repo = repo
        # reference posts in the range loaded by the last ``pool`` call
        self.excluded_reference_posts = 0
        # events in the last ``stages`` call mixing a reference post with other items
        self.mixed_reference_stories = 0

    async def issues(self, *, start: datetime, end: datetime) -> list[IssueView]:
        return []

    async def pool(self, *, start: datetime, end: datetime) -> list[Candidate]:
        pool, self.excluded_reference_posts = await self._items(start, end, "")
        return pool

    async def stages(self, *, start: datetime, end: datetime) -> dict[str, list[Candidate]]:
        relevant = "AND f.relevant "
        # Any membership counts, a recap's link to an event included: the item was placed.
        in_event = "AND EXISTS (SELECT 1 FROM event_items ei WHERE ei.item_id = i.id) "
        relevant_items, _ = await self._items(start, end, relevant)
        in_event_items, _ = await self._items(start, end, in_event)
        return {
            "relevant": relevant_items,
            "in_event": in_event_items,
            "event": await self._events(start, end),
        }

    async def _items(
        self, start: datetime, end: datetime, condition: str
    ) -> tuple[list[Candidate], int]:
        """Items published in ``[start, end]`` meeting ``condition``, reference posts left
        out; and the number left out."""
        # The pool shows every item with its own embedding; the stages, which only
        # hold items with facts, prefer the fact embedding the pipeline groups by.
        embedding = "COALESCE(f.embedding, i.embedding)" if condition else "i.embedding"
        async with self.repo.connection() as conn, conn.cursor(row_factory=dict_row) as cur:
            await cur.execute(
                f"SELECT i.id, i.source, i.title, left(i.raw_text, %s) AS text, i.published_at, "
                f"{embedding} AS embedding "
                "FROM items i LEFT JOIN item_facts f ON f.item_id = i.id "
                "WHERE i.published_at >= %s AND i.published_at <= %s "
                f"{condition}ORDER BY i.published_at, i.id",
                (POOL_TEXT_CHARS, start, end),
            )
            rows = await cur.fetchall()
        kept = [r for r in rows if not is_reference_post(r["source"], r["title"])]
        candidates = [
            Candidate(
                key=r["id"], title=r["title"], text=r["text"] or "", at=r["published_at"],
                embedding=_embedding(r["embedding"]),
            )
            for r in kept
        ]
        return candidates, len(rows) - len(kept)

    async def _events(self, start: datetime, end: datetime) -> list[Candidate]:
        async with self.repo.connection() as conn, conn.cursor(row_factory=dict_row) as cur:
            await cur.execute(
                "SELECT id, first_seen_at FROM events "
                "WHERE status = 'open' AND first_seen_at >= %s AND first_seen_at <= %s "
                "ORDER BY first_seen_at, id",
                (start, end),
            )
            rows = await cur.fetchall()
        reads = await _read_events(self.repo, [r["id"] for r in rows], until=end, inclusive=True)
        self.mixed_reference_stories = sum(1 for r in reads.values() if r.mixed)
        out = []
        for r in rows:
            read = reads[r["id"]]
            if read.matchable:
                # The stored title may be a reference post's own fact; only then is
                # the title rebuilt from the other members.
                title = read.title if read.has_reference else read.stored_title
                out.append(
                    Candidate(
                        key=r["id"], title=title, text=read.text, at=r["first_seen_at"],
                        embedding=read.embedding,
                    )
                )  # fmt: skip
        return out


class RankedView:
    """The ranked daily issues, each event a candidate in slot rank order.

    An issue is dated by its ``window_end``, the cutoff it would be sent at, so a
    day ranked again later still counts on its own day. Each candidate is read
    as of that cutoff, as the ranking reads it (see ``_read_events``). An event
    whose every non-recap member is a reference post keeps its rank but is not
    matchable, as ``LegacyView`` does for stories. An event placed twice (a
    paper among the top stories and in the papers section) appears once, at its
    best rank; an issue with no slots appears with no candidates. Pool and
    stages are those of ``EventsView``.
    """

    name = "ranked"

    def __init__(self, repo: Repo) -> None:
        self.repo = repo
        self._events = EventsView(repo)
        # reference posts in the range loaded by the last ``pool`` call
        self.excluded_reference_posts = 0
        # events in the last ``issues`` call mixing a reference post with other items
        self.mixed_reference_stories = 0

    async def issues(self, *, start: datetime, end: datetime) -> list[IssueView]:
        async with self.repo.connection() as conn, conn.cursor(row_factory=dict_row) as cur:
            await cur.execute(
                """
                SELECT s.id AS issue_id, s.window_end, e.id, e.first_seen_at
                FROM issues s
                LEFT JOIN issue_events ie ON ie.issue_id = s.id
                LEFT JOIN events e ON e.id = ie.event_id
                WHERE s.kind = 'daily' AND s.window_end >= %s AND s.window_end <= %s
                ORDER BY s.window_end, s.id, ie.rank
                """,
                (start, end),
            )
            rows = await cur.fetchall()
        by_issue: dict[str, list[dict[str, Any]]] = {}
        for r in rows:
            by_issue.setdefault(r["issue_id"], []).append(r)
        out: list[IssueView] = []
        mixed: set[str] = set()
        for issue_id, issue_rows in by_issue.items():
            cutoff = issue_rows[0]["window_end"]
            slots = [r for r in issue_rows if r["id"] is not None]
            reads = await _read_events(
                self.repo, [r["id"] for r in slots], until=cutoff, inclusive=False
            )
            mixed |= {eid for eid, read in reads.items() if read.mixed}
            ranked = [
                Candidate(
                    key=r["id"], title=reads[r["id"]].title, text=reads[r["id"]].text,
                    at=r["first_seen_at"], embedding=reads[r["id"]].embedding,
                    matchable=reads[r["id"]].matchable,
                )
                for r in slots
            ]  # fmt: skip
            out.append(IssueView(issue_id=issue_id, created_at=cutoff, ranked=ranked))
        self.mixed_reference_stories = len(mixed)
        return out

    async def pool(self, *, start: datetime, end: datetime) -> list[Candidate]:
        pool = await self._events.pool(start=start, end=end)
        self.excluded_reference_posts = self._events.excluded_reference_posts
        return pool

    async def stages(self, *, start: datetime, end: datetime) -> dict[str, list[Candidate]]:
        return await self._events.stages(start=start, end=end)


class _EventRead(BaseModel):
    """An event as its members up to a cutoff describe it, reference posts left out."""

    title: str
    stored_title: str
    text: str
    embedding: list[float] | None
    matchable: bool
    mixed: bool
    has_reference: bool


async def _read_events(
    repo: Repo, event_ids: list[str], *, until: datetime, inclusive: bool
) -> dict[str, _EventRead]:
    """Each event as of ``until`` (members published before it, or at it when ``inclusive``).

    Reference posts are dropped first. The lead member is then the
    earliest-published primary-role member, else the earliest non-recap member,
    else the earliest member; the title is its fact (else its item title, else
    the event's title) and the text its fact. The embedding is the normalised
    mean fact embedding of the non-recap members. An event with a reference
    post (in any role) and no non-recap member that is not one is not matchable; ``mixed``
    marks an event holding both reference posts and other members.
    """
    if not event_ids:
        return {}
    op = "<=" if inclusive else "<"
    async with repo.connection() as conn, conn.cursor(row_factory=dict_row) as cur:
        await cur.execute(
            "SELECT e.id AS event_id, e.title AS event_title, ei.role, i.id AS item_id, "
            "i.source, i.title, i.published_at, f.what, f.embedding "
            "FROM events e "
            "LEFT JOIN event_items ei ON ei.event_id = e.id "
            "LEFT JOIN items i ON i.id = ei.item_id "
            f"AND i.published_at {op} %s "
            "LEFT JOIN item_facts f ON f.item_id = i.id "
            "WHERE e.id = ANY(%s) ORDER BY e.id, i.published_at, i.id",
            (until, list(dict.fromkeys(event_ids))),
        )
        rows = await cur.fetchall()
    members: dict[str, list[dict[str, Any]]] = {}
    titles: dict[str, str] = {}
    for r in rows:
        titles[r["event_id"]] = r["event_title"]
        members.setdefault(r["event_id"], [])
        if r["item_id"] is not None:
            members[r["event_id"]].append(r)
    out: dict[str, _EventRead] = {}
    for eid, ms in members.items():
        reference = [m for m in ms if is_reference_post(m["source"], m["title"])]
        kept = [m for m in ms if m not in reference]
        core = [m for m in kept if m["role"] != "recap"]
        lead = next(
            (m for m in core if m["role"] == "primary"), core[0] if core else None
        ) or (kept[0] if kept else None)
        vectors = [_embedding(m["embedding"]) for m in core if m["embedding"] is not None]
        out[eid] = _EventRead(
            title=(lead["what"] or lead["title"]) if lead is not None else titles[eid],
            stored_title=titles[eid],
            text=(lead["what"] or "") if lead is not None else "",
            embedding=_unit(_mean([v for v in vectors if v is not None])),
            matchable=not (reference and not core),
            mixed=bool(reference) and bool(kept),
            has_reference=bool(reference),
        )
    return out


def _mean(vectors: list[list[float]]) -> list[float] | None:
    if not vectors:
        return None
    return [sum(column) / len(vectors) for column in zip(*vectors, strict=True)]


def _unit(vector: list[float] | None) -> list[float] | None:
    if vector is None:
        return None
    norm = sum(x * x for x in vector) ** 0.5
    return [x / norm for x in vector] if norm > 0.0 else None

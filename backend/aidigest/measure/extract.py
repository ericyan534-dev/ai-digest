"""Extract the news events a reference newsletter issue covered (stage ``reference_extract``)."""

from __future__ import annotations

import asyncio
import logging
from datetime import UTC
from typing import Any

from aidigest.db.repo import Repo
from aidigest.llm.base import LLMClient
from aidigest.measure import store
from aidigest.measure.models import ReferenceEvent, ReferenceIssue
from aidigest.measure.prompts import REFERENCE_EXTRACT, load_prompt
from aidigest.measure.replies import ReplyError, json_list_field

log = logging.getLogger(__name__)

CHUNK_CHARS = 24_000
MAX_EVENTS = 40  # per model call (one chunk)
MAX_ISSUE_EVENTS = 60  # per issue, across chunks
MAX_WHAT_CHARS = 250
MAX_WHO = 6
MAX_WHO_CHARS = 80

# The API rejects response schemas with string length limits or nested array
# limits ("too many states for serving"), so the bounds on `what` and `who` are
# enforced after parsing (see `_parse_events`). Only the top-level `maxItems`
# on `events` is sent.

EXTRACT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "events": {
            "type": "array",
            "maxItems": MAX_EVENTS,
            "items": {
                "type": "object",
                "properties": {
                    "what": {"type": "string"},
                    "who": {"type": "array", "items": {"type": "string"}},
                    "url": {"type": "string", "nullable": True},
                    "is_lead": {"type": "boolean"},
                },
                "required": ["what", "who", "url", "is_lead"],
            },
        }
    },
    "required": ["events"],
}

_FIRST_CHUNK_NOTE = (
    "This text is part {part} of {parts} of the issue, the beginning. The headline "
    "story is in this part."
)
_LATER_CHUNK_NOTE = (
    "This text is part {part} of {parts} of the issue, a continuation. The headline "
    "story was in part 1, so set `is_lead` to false for every event here."
)
_ALREADY_LISTED = (
    "These events were already listed from earlier parts of this issue. Do not list "
    "them again, even if this part mentions them:\n{lines}"
)


class ExtractionError(RuntimeError):
    """The model's reply for an issue could not be turned into events."""


def split_text(text: str, *, limit: int = CHUNK_CHARS) -> list[str]:
    """Split ``text`` on paragraph boundaries into chunks of at most ``limit`` characters.

    A single paragraph longer than ``limit`` is cut into ``limit``-sized pieces.
    """
    pieces: list[str] = []
    for para in text.split("\n\n"):
        while len(para) > limit:
            pieces.append(para[:limit])
            para = para[limit:]
        pieces.append(para)
    chunks: list[str] = []
    current: str | None = None
    for piece in pieces:
        if current is None:
            current = piece
        elif len(current) + 2 + len(piece) <= limit:
            current = f"{current}\n\n{piece}"
        else:
            chunks.append(current)
            current = piece
    if current is not None:
        chunks.append(current)
    return chunks


def clip(text: str, limit: int) -> str:
    """``text`` cut to at most ``limit`` characters, at a word boundary when possible."""
    if len(text) <= limit:
        return text
    cut = text[: limit + 1]
    head, sep, _ = cut.rpartition(" ")
    return (head if sep and head.strip() else text[:limit]).rstrip()


def _parse_events(text: str) -> list[dict[str, Any]]:
    """Validated entries from one reply: blank entries dropped, `what` and `who`
    cut to their bounds."""
    try:
        entries = json_list_field(text, "events")
    except ReplyError as exc:
        raise ExtractionError(str(exc)) from exc
    out: list[dict[str, Any]] = []
    for entry in entries:
        if not isinstance(entry, dict) or not isinstance(entry.get("what"), str):
            raise ExtractionError(f"event entry has no text: {entry!r}")
        what = entry["what"].strip()
        if not what:
            continue
        who_raw = entry.get("who")
        names = who_raw if isinstance(who_raw, list) else []
        who = [
            clip(w.strip(), MAX_WHO_CHARS) for w in names if isinstance(w, str) and w.strip()
        ][:MAX_WHO]
        url = entry.get("url")
        out.append(
            {
                "what": clip(what, MAX_WHAT_CHARS),
                "who": who,
                "url": url.strip() if isinstance(url, str) and url.strip() else None,
                "is_lead": entry.get("is_lead") is True,
            }
        )
    return out


def _chunk_note(n: int, parts: int, earlier: list[ReferenceEvent]) -> str:
    if parts == 1:
        return ""
    note = (_FIRST_CHUNK_NOTE if n == 0 else _LATER_CHUNK_NOTE).format(part=n + 1, parts=parts)
    if earlier:
        lines = "\n".join(f"- {e.what}" for e in earlier)
        note += "\n\n" + _ALREADY_LISTED.format(lines=lines)
    return note


async def extract_events(issue: ReferenceIssue, *, llm: LLMClient) -> list[ReferenceEvent]:
    """The issue's events in reading order, positions from 0, exactly one lead.

    Later chunks are shown the events already listed so they do not repeat them,
    and the issue is capped at ``MAX_ISSUE_EVENTS``. When the first chunk names no
    lead, the first event becomes the lead. Raises ``ExtractionError`` when a reply
    is not JSON of the expected shape.
    """
    chunks = split_text(issue.raw_text)
    events: list[ReferenceEvent] = []
    have_lead = False
    for n, chunk in enumerate(chunks):
        if len(events) >= MAX_ISSUE_EVENTS:
            break
        prompt = load_prompt(REFERENCE_EXTRACT).format(
            chunk_note=_chunk_note(n, len(chunks), events),
            curator=issue.curator,
            title=issue.title,
            published=issue.published_at.astimezone(UTC).date().isoformat(),
            text=chunk,
        )
        result = await llm.generate_detailed(
            prompt, stage="reference_extract", json_schema=EXTRACT_SCHEMA
        )
        for entry in _parse_events(result.text)[: MAX_ISSUE_EVENTS - len(events)]:
            is_lead = n == 0 and entry["is_lead"] and not have_lead
            have_lead = have_lead or is_lead
            events.append(
                ReferenceEvent(
                    issue_id=issue.id,
                    position=len(events),
                    is_lead=is_lead,
                    what=entry["what"],
                    who=entry["who"],
                    url=entry["url"],
                )
            )
    if events and not have_lead:
        log.warning("no lead marked in %s; taking its first event as the lead", issue.id)
        events[0] = events[0].model_copy(update={"is_lead": True})
    return events


async def extract_pending(
    repo: Repo, *, llm: LLMClient, concurrency: int = 6
) -> dict[str, int]:
    """Extract every issue not yet extracted, up to ``concurrency`` issues at a time.

    A reply that cannot be parsed marks that issue failed; the other issues go on.
    The chunks of one issue stay sequential, since later chunks are shown the
    earlier chunks' events. Any other error (for example a transport failure
    after the client's retries) is raised once every issue has finished, so the
    issues that succeeded are still saved.
    """
    semaphore = asyncio.Semaphore(concurrency)

    async def one(issue: ReferenceIssue) -> bool:
        async with semaphore:
            try:
                events = await extract_events(issue, llm=llm)
            except ExtractionError as exc:
                log.warning("reference extraction failed for %s: %s", issue.id, exc)
                await store.mark_extract_failed(repo, issue.id)
                return False
            await store.save_events(repo, issue.id, events)
            return True

    issues = await store.issues_needing_extraction(repo)
    outcomes = await asyncio.gather(*(one(i) for i in issues), return_exceptions=True)
    unexpected = [o for o in outcomes if isinstance(o, BaseException)]
    if unexpected:
        raise unexpected[0]
    return {
        "extracted": sum(1 for o in outcomes if o is True),
        "failed": sum(1 for o in outcomes if o is False),
    }

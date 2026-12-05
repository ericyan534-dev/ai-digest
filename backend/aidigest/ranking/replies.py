"""Shared plumbing for the ranking model calls: framing cards, calling, parsing replies.

Only an unusable reply, a transient failure of the call (see ``llm.errors``) or a response
body that is not JSON is turned into the caller's named error. Budget, configuration and
programming errors propagate, and cancel any sibling calls still running.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
from collections.abc import Coroutine
from typing import Any

import httpx

from aidigest.llm.base import JsonSchema, LLMClient
from aidigest.llm.errors import is_transient

logger = logging.getLogger("aidigest.ranking.replies")

# Failures of one model call that may leave the rest of the ranking usable. Of these, only the
# transient ones (`is_transient`) are tolerated; a rejected request or a bad key stops the run.
TOLERATED_CALL_ERRORS: tuple[type[Exception], ...] = (httpx.HTTPError, json.JSONDecodeError)


def one_line(text: str) -> str:
    """``text`` with all runs of whitespace collapsed to single spaces."""
    return " ".join(text.split())


def neutralise_tag(text: str, tag: str) -> str:
    """``text`` with any opening or closing ``tag`` markup defused, so it cannot end its block."""
    return re.sub(rf"<(\s*/?\s*{tag})\b", r"&lt;\1", text, flags=re.IGNORECASE)


def event_blocks(ids: list[str], cards: dict[str, str]) -> str:
    """Numbered ``<event>`` blocks holding each id's card; a missing card is logged and left empty."""
    blocks = []
    for n, eid in enumerate(ids, start=1):
        text = cards.get(eid)
        if text is None:
            logger.warning("no card for event %s; it is shown empty", eid)
            text = ""
        blocks.append(f'<event n="{n}">\n{neutralise_tag(text.strip(), "event")}\n</event>')
    return "\n".join(blocks)


async def generate_reply(
    llm: LLMClient,
    prompt: str,
    *,
    stage: str,
    schema: JsonSchema,
    error: type[RuntimeError],
) -> str:
    """The reply text of one model call.

    A transient failure (see ``is_transient``) becomes ``error``; anything else propagates.
    """
    try:
        result = await llm.generate_detailed(prompt, stage=stage, json_schema=schema)
    except TOLERATED_CALL_ERRORS as exc:
        if not is_transient(exc):
            raise
        raise error(f"model call failed: {exc}") from exc
    return result.text


async def run_all[T](calls: list[Coroutine[Any, Any, T]]) -> list[T]:
    """Run the calls concurrently and return their results in order.

    The first error that escapes a call cancels the others and is raised as
    itself, not wrapped in an exception group.
    """
    try:
        async with asyncio.TaskGroup() as group:
            tasks = [group.create_task(call) for call in calls]
    except ExceptionGroup as failed:
        raise failed.exceptions[0] from None
    return [task.result() for task in tasks]


def json_object(text: str, error: type[RuntimeError]) -> dict[str, Any]:
    """The reply parsed as a JSON object, else ``error``."""
    try:
        payload = json.loads(text)
    except (json.JSONDecodeError, TypeError) as exc:
        raise error(f"reply is not JSON: {exc}") from exc
    if not isinstance(payload, dict):
        raise error("reply is not a JSON object")
    return payload


def reply_number(value: Any, count: int) -> int | None:
    """A 1-based event number within ``1..count``, or None."""
    if isinstance(value, int) and not isinstance(value, bool) and 1 <= value <= count:
        return value
    return None


__all__ = [
    "TOLERATED_CALL_ERRORS",
    "event_blocks",
    "generate_reply",
    "json_object",
    "neutralise_tag",
    "one_line",
    "reply_number",
    "run_all",
]

"""Hacker News discussion: the top of the comment tree for a story."""

from __future__ import annotations

import asyncio
import html
import re
from collections import deque
from typing import Any

import httpx

from aidigest.ingest.base import make_async_client

ITEM_URL = "https://hn.algolia.com/api/v1/items/{id}"
MAX_COMMENT_CHARS = 1_200
TIMEOUT_SECONDS = 10.0
# Top-level comments and the replies directly under them; deeper threads add length
# without adding the shape of the conversation.
MAX_DEPTH = 1


_TAG = re.compile(r"<[^>]+>")


def _plain(markup: str) -> str:
    """Comment HTML as plain text: tags dropped, entities decoded once, whitespace collapsed."""
    return re.sub(r"\s+", " ", html.unescape(_TAG.sub(" ", markup))).strip()[:MAX_COMMENT_CHARS]


def _by_points(nodes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Top comments first: the API lists replies by time and rarely carries points for
    comments, so rank by points when they are present and otherwise keep the given order."""
    return sorted(nodes, key=lambda n: n.get("points") or 0, reverse=True)


def _count(root: dict[str, Any]) -> int:
    total = 0
    stack = list(root.get("children") or [])
    while stack:
        node = stack.pop()
        total += bool(node.get("text"))
        stack.extend(node.get("children") or [])
    return total


def _flatten(root: dict[str, Any], limit: int) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    queue = deque((child, 0) for child in _by_points(root.get("children") or []))
    while queue and len(out) < limit:
        node, depth = queue.popleft()
        if node.get("text"):
            out.append(
                {
                    "author": node.get("author"),
                    "text": _plain(node["text"]),
                    "points": node.get("points"),
                    "depth": depth,
                }
            )
        if depth < MAX_DEPTH:
            queue.extend((child, depth + 1) for child in node.get("children") or [])
    return out


async def fetch_hn_discussion(
    hn_id: str, *, limit: int = 12, client: httpx.AsyncClient | None = None
) -> tuple[int, list[dict[str, Any]]]:
    """(total comments, the first `limit` comments breadth-first) for a Hacker News story.

    Raises on HTTP and transport errors; the caller decides how to report them.
    """
    owned = client is None
    http = client or make_async_client()
    try:
        async with asyncio.timeout(TIMEOUT_SECONDS):
            response = await http.get(ITEM_URL.format(id=hn_id), timeout=TIMEOUT_SECONDS)
            response.raise_for_status()
            tree = response.json()
    finally:
        if owned:
            await http.aclose()
    return _count(tree), _flatten(tree, limit)


__all__ = ["fetch_hn_discussion"]

"""Per-run source health: what an adapter run reported, and how adapters report it.

Adapters swallow their own failures (so one bad source never aborts a batch),
which used to make a dead source indistinguishable from a quiet one. Every
swallowed failure now also calls :func:`note_error`; the registry wraps each
adapter run in :func:`collecting` and turns what it saw into a :class:`SourceRun`.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import datetime
from typing import Literal

import httpx
from pydantic import BaseModel, Field

Status = Literal["ok", "partial", "empty", "error"]
_MAX_ERROR_CHARS = 300


class SourceRun(BaseModel):
    """The recorded outcome of one adapter run."""

    source: str
    started_at: datetime
    duration_ms: int
    status: Status
    http_status: int | None
    error: str | None
    items_fetched: int
    items_new: int = 0
    detail: dict[str, int] = Field(default_factory=dict)  # adapter-specific counts


@dataclass
class Collector:
    error: str | None = None
    http_status: int | None = None
    count: int = field(default=0)
    known: int = field(default=0)  # entries seen but not returned (stored, or out of range)
    detail: dict[str, int] = field(default_factory=dict)


_CURRENT: ContextVar[Collector | None] = ContextVar("source_run_collector", default=None)


def note_error(exc: BaseException | str, *, http_status: int | None = None) -> None:
    """Record a failure into the adapter run in progress (no-op outside one).

    The first error's text and status code win; later ones only bump the count.
    """
    collector = _CURRENT.get()
    if collector is None:
        return
    collector.count += 1
    if collector.count > 1:
        return
    if http_status is None and isinstance(exc, httpx.HTTPStatusError):
        http_status = exc.response.status_code
    text = str(exc) or type(exc).__name__
    collector.error = text[:_MAX_ERROR_CHARS]
    collector.http_status = http_status


def note_known(count: int) -> None:
    """Record entries an adapter saw but left out because they are already stored.

    They count as fetched in the run's record, so a source whose latest entries
    are all known reads as healthy rather than empty.
    """
    collector = _CURRENT.get()
    if collector is not None:
        collector.known += count


def note_detail(key: str, count: int) -> None:
    """Add to a named count recorded with the run (e.g. pages skipped as old)."""
    collector = _CURRENT.get()
    if collector is not None:
        collector.detail[key] = collector.detail.get(key, 0) + count


@contextmanager
def collecting() -> Iterator[Collector]:
    """Scope in which :func:`note_error` records into the yielded collector."""
    collector = Collector()
    token = _CURRENT.set(collector)
    try:
        yield collector
    finally:
        _CURRENT.reset(token)


def status_for(*, items: int, errored: bool, raised: bool) -> Status:
    if raised:
        return "error"
    if items:
        return "partial" if errored else "ok"
    return "error" if errored else "empty"


__all__ = ["Collector", "SourceRun", "Status", "collecting", "note_detail", "note_error", "note_known", "status_for"]

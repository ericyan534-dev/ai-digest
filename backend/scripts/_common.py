"""Shared helpers for the thin CLI entrypoints in `scripts/`.

Keeps each script tiny: configure structured logging once, then call a single
pipeline coroutine. Run from inside `backend/` (e.g. `python -m scripts.run_daily`).
"""

from __future__ import annotations

import logging
import os

from aidigest.config import get_settings
from aidigest.llm.ledger import DbLedger, get_ledger, set_ledger


def setup_logging(level: str | None = None) -> None:
    """Configure root logging with a compact, grep-able structured format."""
    raw = level or os.environ.get("AIDIGEST_LOG_LEVEL") or "INFO"
    lvl = raw.upper()
    logging.basicConfig(
        level=getattr(logging, lvl, logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S",
    )


def use_database_ledger() -> None:
    """Record model calls in the database, so the daily budget holds across script runs.

    The ledger defaults to memory, which starts every run with a fresh budget. A mocked model
    (tests, offline runs) keeps the memory ledger.
    """
    if get_settings().llm_mock or isinstance(get_ledger(), DbLedger):
        return
    set_ledger(DbLedger())


__all__ = ["setup_logging", "use_database_ledger"]

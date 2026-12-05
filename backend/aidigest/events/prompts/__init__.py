"""Prompt templates for the event pipeline, kept as Markdown beside this module."""

from __future__ import annotations

from functools import cache
from pathlib import Path

_PROMPT_DIR = Path(__file__).resolve().parent

ITEM_EXTRACT = "item_extract"
EVENT_ASSIGN = "event_assign"
CONSOLIDATE = "consolidate"
PAIR_LABEL = "pair_label"


@cache
def load_prompt(name: str) -> str:
    """Load a prompt template by base name (without extension), cached."""
    path = _PROMPT_DIR / f"{name}.md"
    if not path.is_file():
        raise FileNotFoundError(f"prompt template not found: {path}")
    return path.read_text(encoding="utf-8").strip()


__all__ = ["CONSOLIDATE", "EVENT_ASSIGN", "ITEM_EXTRACT", "PAIR_LABEL", "load_prompt"]

"""Prompt templates for ranking, kept as Markdown beside this module."""

from __future__ import annotations

from functools import cache
from pathlib import Path

_PROMPT_DIR = Path(__file__).resolve().parent

EVENT_CHECKLIST = "event_checklist"
RANK_LIST = "rank_list"
PERSONAL_RERANK = "personal_rerank"
PAPER_READ = "paper_read"


@cache
def load_prompt(name: str) -> str:
    """Load a prompt template by base name (without extension), cached."""
    path = _PROMPT_DIR / f"{name}.md"
    if not path.is_file():
        raise FileNotFoundError(f"prompt template not found: {path}")
    return path.read_text(encoding="utf-8").strip()


__all__ = ["EVENT_CHECKLIST", "PAPER_READ", "PERSONAL_RERANK", "RANK_LIST", "load_prompt"]

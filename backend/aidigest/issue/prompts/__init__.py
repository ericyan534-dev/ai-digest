"""Prompt templates for writing and checking issues, kept as Markdown beside this module."""

from __future__ import annotations

from functools import cache
from pathlib import Path

_PROMPT_DIR = Path(__file__).resolve().parent

CLAIM_VERIFY = "claim_verify"
STORY_WRITE = "story_write"
LEAD_WRITE = "lead_write"
BRIEF_WRITE = "brief_write"
LEAD_JUDGE = "lead_judge"


@cache
def load_prompt(name: str) -> str:
    """Load a prompt template by base name (without extension), cached."""
    path = _PROMPT_DIR / f"{name}.md"
    if not path.is_file():
        raise FileNotFoundError(f"prompt template not found: {path}")
    return path.read_text(encoding="utf-8").strip()


__all__ = [
    "BRIEF_WRITE",
    "CLAIM_VERIFY",
    "LEAD_JUDGE",
    "LEAD_WRITE",
    "STORY_WRITE",
    "load_prompt",
]

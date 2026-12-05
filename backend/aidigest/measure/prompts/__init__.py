"""Prompt templates for the measurement stages, stored beside this module as Markdown.

Templates are rendered with ``str.format``; literal braces in them are doubled.
"""

from __future__ import annotations

from functools import cache
from pathlib import Path

_PROMPT_DIR = Path(__file__).resolve().parent

REFERENCE_EXTRACT = "reference_extract"
REFERENCE_GROUP = "reference_group"
MATCH_CONFIRM = "match_confirm"


@cache
def load_prompt(name: str) -> str:
    """Load a template by base name (without extension), cached."""
    path = _PROMPT_DIR / f"{name}.md"
    if not path.is_file():
        raise FileNotFoundError(f"prompt template not found: {path}")
    return path.read_text(encoding="utf-8").strip()


__all__ = ["MATCH_CONFIRM", "REFERENCE_EXTRACT", "REFERENCE_GROUP", "load_prompt"]

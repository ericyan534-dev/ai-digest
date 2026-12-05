"""Per-stage LLM settings (model, thinking level, output limit), from ``llm_stages.yaml``."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import yaml
from pydantic import BaseModel

from aidigest.llm.base import ThinkingLevel

_DEFAULT_PATH = Path(__file__).resolve().parents[2] / "llm_stages.yaml"


class StageConfig(BaseModel):
    model: str
    thinking: ThinkingLevel
    max_output_tokens: int
    temperature: float = 0.3


@lru_cache(maxsize=1)
def _load() -> dict[str, StageConfig]:
    path = Path(os.environ.get("AIDIGEST_LLM_STAGES") or _DEFAULT_PATH)
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return {name: StageConfig(**cfg) for name, cfg in raw.items()}


def get_stage(name: str) -> StageConfig:
    stages = _load()
    try:
        return stages[name]
    except KeyError:
        raise KeyError(f"unknown LLM stage {name!r}; known: {', '.join(sorted(stages))}") from None

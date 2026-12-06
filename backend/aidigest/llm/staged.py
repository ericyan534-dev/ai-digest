"""A client wrapper that runs every generation call under one named stage.

The stage supplies the model, thinking level and output limit from `llm_stages.yaml` and names
the calls in the ledger, so a step written before stages existed can be priced and tuned.
"""

from __future__ import annotations

from typing import Any, cast

from aidigest.llm.base import LLMClient, Message


class StagedLLM:
    """Forwards to `inner`, adding `stage` to `generate` and `generate_detailed` calls."""

    def __init__(self, inner: LLMClient, stage: str) -> None:
        self._inner = inner
        self._stage = stage

    async def generate(self, prompt: str | list[Message], **kwargs: Any) -> str:
        kwargs.setdefault("stage", self._stage)
        return await self._inner.generate(prompt, **kwargs)

    async def generate_detailed(self, prompt: str | list[Message], **kwargs: Any) -> Any:
        kwargs.setdefault("stage", self._stage)
        return await self._inner.generate_detailed(prompt, **kwargs)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


def staged(inner: LLMClient, stage: str) -> LLMClient:
    """`inner` with its generation calls run under `stage`."""
    return cast(LLMClient, StagedLLM(inner, stage))


__all__ = ["StagedLLM", "staged"]

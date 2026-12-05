"""A scripted, offline model client for the event pipeline tests."""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Callable
from typing import Any

import httpx

from aidigest.llm.base import GenerationResult, JsonSchema, Message, ThinkingLevel

# A stage's script: a fixed reply, a list of replies used in turn, or a function of
# the prompt text. Dicts and lists are sent as JSON; strings are sent verbatim.
Script = Any


def _text(prompt: str | list[Message]) -> str:
    if isinstance(prompt, str):
        return prompt
    return "\n".join(m.content for m in prompt)


class FakeLLM:
    """Replies from per-stage scripts and counts calls per stage."""

    model = "fake"
    embed_model = "fake-embed"
    embed_dim = 1536

    def __init__(
        self,
        scripts: dict[str, Script] | None = None,
        *,
        embed: Callable[[list[str]], list[list[float]]] | None = None,
    ) -> None:
        self.scripts: dict[str, Script] = dict(scripts or {})
        self._turn: Counter[str] = Counter()
        self._embed = embed
        self.calls: Counter[str] = Counter()
        self.prompts: dict[str, list[str]] = {}
        self.schemas: dict[str, list[JsonSchema]] = {}
        self.embedded: list[tuple[str, str]] = []  # (text, task_type)
        self.embed_batches: list[int] = []

    def _reply(self, stage: str, prompt: str) -> str:
        script = self.scripts[stage]
        if callable(script):
            out = script(prompt)
        elif isinstance(script, list):
            out = script[min(self._turn[stage], len(script) - 1)]
            self._turn[stage] += 1
        else:
            out = script
        if isinstance(out, Exception):
            raise out
        return out if isinstance(out, str) else json.dumps(out)

    async def generate(
        self,
        prompt: str | list[Message],
        *,
        max_output_tokens: int | None = None,
        temperature: float | None = None,
        json_schema: JsonSchema = None,
        stage: str | None = None,
        thinking: ThinkingLevel | None = None,
        model: str | None = None,
    ) -> str:
        result = await self.generate_detailed(
            prompt, json_schema=json_schema, stage=stage, thinking=thinking, model=model
        )
        return result.text

    async def generate_detailed(
        self,
        prompt: str | list[Message],
        *,
        max_output_tokens: int | None = None,
        temperature: float | None = None,
        json_schema: JsonSchema = None,
        stage: str | None = None,
        thinking: ThinkingLevel | None = None,
        model: str | None = None,
    ) -> GenerationResult:
        name = stage or ""
        text = _text(prompt)
        self.calls[name] += 1
        self.prompts.setdefault(name, []).append(text)
        self.schemas.setdefault(name, []).append(json_schema)
        return GenerationResult(text=self._reply(name, text), stage=name, model=self.model)

    async def embed(
        self, texts: list[str], *, task_type: str = "RETRIEVAL_DOCUMENT"
    ) -> list[list[float]]:
        self.embed_batches.append(len(texts))
        self.embedded.extend((t, task_type) for t in texts)
        if self._embed is not None:
            return self._embed(texts)
        out: list[list[float]] = []
        for t in texts:
            vec = [0.0] * self.embed_dim
            vec[sum(map(ord, t)) % self.embed_dim] = 1.0
            out.append(vec)
        return out

    async def judge(self, *, candidates: list[str], rubric: dict, context: str = "") -> dict:
        raise NotImplementedError


def http_status_error(status: int) -> httpx.HTTPStatusError:
    """The error the model client raises for an HTTP ``status`` reply."""
    request = httpx.Request("POST", "https://model.example/v1")
    return httpx.HTTPStatusError(
        f"HTTP {status}", request=request, response=httpx.Response(status, request=request)
    )

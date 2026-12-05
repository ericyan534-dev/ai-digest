"""A scripted, offline LLM for the measurement tests."""

from __future__ import annotations

import asyncio
import json
import re
from collections import Counter
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from typing import Any

from aidigest.llm.base import GenerationResult, JsonSchema, Message, ThinkingLevel

# A stage's script: a fixed reply, a list of replies used in turn, or a function
# of the prompt text. Dicts and lists are sent as JSON; strings are sent verbatim.
Script = Any


def _text(prompt: str | list[Message]) -> str:
    if isinstance(prompt, str):
        return prompt
    return "\n".join(m.content for m in prompt)


class FakeLLM:
    """Returns scripted JSON per stage and counts calls per stage."""

    model = "fake"
    embed_model = "fake-embed"
    embed_dim = 1536

    def __init__(self, scripts: dict[str, Script] | None = None, *, delay: float = 0.0) -> None:
        self.scripts: dict[str, Script] = dict(scripts or {})
        self.delay = delay  # seconds each call takes, so concurrent calls overlap
        self.in_flight = 0
        self.max_in_flight = 0  # most model calls (generate or embed) running at once
        self.calls: Counter[str] = Counter()
        self.prompts: dict[str, list[str]] = {}
        self.embedded: list[tuple[str, str]] = []  # (text, task_type)
        self.embed_batches: list[int] = []  # size of each embed call

    @asynccontextmanager
    async def _call(self) -> AsyncIterator[None]:
        self.in_flight += 1
        self.max_in_flight = max(self.max_in_flight, self.in_flight)
        try:
            await asyncio.sleep(self.delay)
            yield
        finally:
            self.in_flight -= 1

    def _reply(self, stage: str, prompt: str) -> str:
        script = self.scripts[stage]
        if callable(script):
            out = script(prompt)
        elif isinstance(script, _Sequence):
            out = script.next()
        else:
            out = script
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
        async with self._call():
            reply = self._reply(name, text)
        return GenerationResult(text=reply, stage=name, model=self.model)

    async def embed(
        self, texts: list[str], *, task_type: str = "RETRIEVAL_DOCUMENT"
    ) -> list[list[float]]:
        self.embed_batches.append(len(texts))
        async with self._call():
            pass
        out: list[list[float]] = []
        for t in texts:
            self.embedded.append((t, task_type))
            vec = [0.0] * self.embed_dim
            vec[sum(map(ord, t)) % self.embed_dim] = 1.0
            out.append(vec)
        return out

    async def judge(self, *, candidates: list[str], rubric: dict, context: str = "") -> dict:
        raise NotImplementedError


class _Sequence:
    def __init__(self, replies: list[Any]) -> None:
        self.replies = list(replies)

    def next(self) -> Any:
        return self.replies.pop(0)


def replies(*items: Any) -> _Sequence:
    """Script a stage to answer with ``items`` in order, one per call."""
    return _Sequence(list(items))


def lines_matching(prompt: str, *needles: str) -> list[int]:
    """Indices of the numbered ``[i] ...`` lines in ``prompt`` that contain any needle."""
    found: list[int] = []
    for line in prompt.splitlines():
        if line.startswith("[") and "]" in line:
            head, _, rest = line.partition("]")
            if head[1:].isdigit() and any(n in rest for n in needles):
                found.append(int(head[1:]))
    return found


def grouping(*needle_sets: tuple[str, ...]) -> Callable[[str], dict[str, Any]]:
    """A ``reference_group`` script that groups the lines matching each needle set."""

    def script(prompt: str) -> dict[str, Any]:
        groups = [lines_matching(prompt, *needles) for needles in needle_sets]
        return {"groups": [g for g in groups if len(g) > 1]}

    return script


_MARKER = re.compile(r"#[a-z0-9]+")


def match_by_marker(prompt: str) -> dict[str, Any]:
    """A ``match_confirm`` script: a candidate matches an event when both carry the
    same ``#marker`` (blocks start ``## Event i``; candidates are ``[j] ...`` lines)."""
    matches: list[dict[str, Any]] = []
    event: int | None = None
    markers: set[str] = set()
    for line in prompt.splitlines():
        if line.startswith("## Event "):
            event = int(line.removeprefix("## Event ").split()[0].rstrip(":"))
            markers = set()
            matches.append({"event": event, "candidates": []})
        elif event is not None and line.startswith("[") and "]" in line:
            j = int(line[1 : line.index("]")])
            if markers & set(_MARKER.findall(line)):
                matches[-1]["candidates"].append(j)
        elif event is not None:
            markers |= set(_MARKER.findall(line))
    return {"matches": [m for m in matches if m["candidates"]]}


def schema_limits(schema: Any, path: str = "$", depth: int = 0) -> list[str]:
    """Constraints the serving API rejects: string lengths, numeric ranges, and
    ``maxItems`` / ``minItems`` below the top-level array."""
    found: list[str] = []
    if not isinstance(schema, dict):
        return found
    for key in ("maxLength", "minLength", "minimum", "maximum"):
        if key in schema:
            found.append(f"{path}.{key}")
    if schema.get("type") == "array":
        if depth > 0:
            found += [f"{path}.{k}" for k in ("maxItems", "minItems") if k in schema]
        found += schema_limits(schema.get("items"), f"{path}[]", depth + 1)
    for name, sub in (schema.get("properties") or {}).items():
        found += schema_limits(sub, f"{path}.{name}", depth)
    return found

"""Real Google Gemini client (REST) implementing the `LLMClient` Protocol.

HARD REQUIREMENTS (see `aidigest/llm/base.py` docstring) honored here:

* gemini-3.5-flash is a REASONING model. A `generateContent` call spends
  "thoughts" tokens and the response `parts` may contain THOUGHT parts
  (``part.thought == true``). We set a GENEROUS ``maxOutputTokens`` (default
  8192 from settings), collect ONLY non-thought text parts, and handle
  ``finishReason == "MAX_TOKENS"`` WITHOUT raising (return partial text).
* Every outbound HTTP call goes through ``make_async_client()`` +
  ``with_retry()`` (>= 5 tries, exponential backoff) — the network is
  intermittent (TLS resets even when up).
* Embeddings (gemini-embedding-001) are requested at
  ``outputDimensionality=1536`` (Matryoshka) and L2-normalized; returned
  vectors always have length ``settings.embed_dim`` (1536).
* The API key is read ONLY from settings (``get_settings().gemini_api_key``);
  it is never hardcoded.
* JSON mode: when ``json_schema`` is provided we set
  ``responseMimeType="application/json"`` + ``responseSchema`` so the visible
  text parses as JSON.
"""

from __future__ import annotations

import json
import logging
import math
import time
from datetime import UTC, datetime
from typing import Any, cast

import httpx

from aidigest.config import Settings, get_settings
from aidigest.eval.rubric import criteria_names
from aidigest.ingest.base import make_async_client, with_retry
from aidigest.llm.base import GenerationResult, JsonSchema, Message, ThinkingLevel
from aidigest.llm.ledger import LLMCall, check_budget, get_ledger
from aidigest.llm.pricing import cost_usd
from aidigest.llm.stages import get_stage
from aidigest.obs.langfuse import get_tracer

logger = logging.getLogger("aidigest.llm")

# Embeddings go up to 100 texts per batchEmbedContents request (one embedContent
# request per text if the batch endpoint is missing); generation is one request
# per prompt.
_EMBED_TASK_DEFAULT = "RETRIEVAL_DOCUMENT"
_EMBED_BATCH = 100  # texts per batchEmbedContents request
# Ceiling for the one doubled-limit retry after a truncated JSON response.
_MAX_LIMIT = 65_536


def _l2_normalize(vec: list[float], *, dim: int) -> list[float]:
    """Pad/truncate to ``dim`` then L2-normalize to a unit vector."""
    trimmed = list(vec[:dim])
    if len(trimmed) < dim:
        trimmed.extend([0.0] * (dim - len(trimmed)))
    norm = math.sqrt(sum(v * v for v in trimmed))
    if norm == 0.0:
        return trimmed
    return [v / norm for v in trimmed]


def _prompt_to_contents(prompt: str | list[Message]) -> tuple[list[dict], str | None]:
    """Convert a prompt into Gemini `contents` + an optional systemInstruction text.

    Gemini roles are "user"/"model"; "system" turns become a systemInstruction.
    """
    if isinstance(prompt, str):
        return [{"role": "user", "parts": [{"text": prompt}]}], None

    system_chunks: list[str] = []
    contents: list[dict] = []
    for msg in prompt:
        if msg.role == "system":
            system_chunks.append(msg.content)
            continue
        role = "model" if msg.role == "assistant" else "user"
        contents.append({"role": role, "parts": [{"text": msg.content}]})
    if not contents:
        contents = [{"role": "user", "parts": [{"text": ""}]}]
    system = "\n\n".join(system_chunks) if system_chunks else None
    return contents, system


def _prompt_preview(prompt: str | list[Message], *, limit: int = 4000) -> str:
    """A bounded plain-text preview of a prompt (for observability traces)."""
    text = prompt if isinstance(prompt, str) else "\n".join(m.content for m in prompt)
    return text[:limit]


def _extract_text(candidate: dict) -> str:
    """Collect ONLY non-thought text parts from a candidate."""
    content = candidate.get("content") or {}
    parts = content.get("parts") or []
    chunks: list[str] = []
    for part in parts:
        if part.get("thought"):
            continue
        text = part.get("text")
        if text:
            chunks.append(text)
    return "".join(chunks)


async def _record(call: LLMCall) -> None:
    """Write the ledger entry; a failed write must not lose a call that was already paid for."""
    try:
        await get_ledger().record(call)
    except Exception:
        logger.exception("ledger write failed for stage=%r model=%s", call.stage, call.model)


def _usage_tokens(payload: dict) -> tuple[int, int, int]:
    """Return (prompt, output, thought) token counts from usageMetadata."""
    usage = payload.get("usageMetadata") or {}
    prompt = int(usage.get("promptTokenCount", 0) or 0)
    output = int(usage.get("candidatesTokenCount", 0) or 0)
    thought = int(usage.get("thoughtsTokenCount", 0) or 0)
    return prompt, output, thought


class GeminiClient:
    """Real Gemini REST client. Structurally satisfies ``LLMClient``."""

    def __init__(self, *, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()
        self.model = self._settings.gemini_model
        self.embed_model = self._settings.gemini_embed_model
        self.embed_dim = self._settings.embed_dim
        self._batch_embed_missing = False  # set when batchEmbedContents answers 404
        if not self._settings.gemini_api_key:
            raise RuntimeError(
                "GEMINI_API_KEY is empty. Set it in .env or use AIDIGEST_LLM_MOCK=1."
            )

    # --------------------------------------------------------------- internals
    @property
    def _base_url(self) -> str:
        return self._settings.gemini_base_url

    @property
    def _key(self) -> str:
        return self._settings.gemini_api_key

    async def _post(self, url: str, body: dict) -> dict:
        """POST JSON with retry. The API key is sent in the ``x-goog-api-key``
        HEADER, never the URL query string, so it cannot leak into request logs."""
        headers = {"x-goog-api-key": self._key}

        async def _do() -> dict:
            async with make_async_client() as client:
                resp = await client.post(url, json=body, headers=headers)
                resp.raise_for_status()
                return resp.json()  # type: ignore[no-any-return]

        return await with_retry(_do)

    # ---------------------------------------------------------------- generate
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
            prompt,
            max_output_tokens=max_output_tokens,
            temperature=temperature,
            json_schema=json_schema,
            stage=stage,
            thinking=thinking,
            model=model,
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
        cfg = get_stage(stage) if stage else None
        model_name = model or (cfg.model if cfg else self.model)
        level = thinking or (
            cfg.thinking if cfg else cast(ThinkingLevel, self._settings.gemini_default_thinking)
        )
        budget = (
            max_output_tokens
            or (cfg.max_output_tokens if cfg else 0)
            or self._settings.gemini_max_output_tokens
        )
        temp = temperature if temperature is not None else (cfg.temperature if cfg else 0.7)
        sends_thinking = model_name.startswith("gemini-4")

        contents, system = _prompt_to_contents(prompt)
        url = f"{self._base_url}/models/{model_name}:generateContent"
        spent = 0.0
        tokens = [0, 0, 0]  # prompt, output, thought, summed over a retry
        duration = 0
        retried = False
        while True:
            gen_config: dict[str, Any] = {"maxOutputTokens": budget, "temperature": temp}
            if sends_thinking:
                gen_config["thinkingConfig"] = {"thinkingLevel": level}
            if json_schema is not None:
                gen_config["responseMimeType"] = "application/json"
                gen_config["responseSchema"] = _sanitize_schema(json_schema)
            body: dict[str, Any] = {"contents": contents, "generationConfig": gen_config}
            if system is not None:
                body["systemInstruction"] = {"parts": [{"text": system}]}

            if self._settings.daily_budget_usd > 0:
                await check_budget(limit_usd=self._settings.daily_budget_usd)
            call = LLMCall(
                at=datetime.now(UTC),
                stage=stage or "",
                model=model_name,
                thinking=level if sends_thinking else "",
            )
            started = time.monotonic()
            try:
                payload = await self._post(url, body)
            except Exception:
                call.duration_ms = int((time.monotonic() - started) * 1000)
                call.ok = False
                await _record(call)
                raise
            call.duration_ms = int((time.monotonic() - started) * 1000)

            candidates = payload.get("candidates") or []
            text = ""
            finish_reason = ""
            if candidates:
                text = _extract_text(candidates[0])
                finish_reason = candidates[0].get("finishReason", "") or ""

            prompt_tok, output_tok, thought_tok = _usage_tokens(payload)
            call.prompt_tokens, call.output_tokens, call.thought_tokens = (
                prompt_tok,
                output_tok,
                thought_tok,
            )
            call.truncated = finish_reason == "MAX_TOKENS"
            call.cost_usd = cost_usd(
                model_name,
                prompt_tokens=prompt_tok,
                output_tokens=output_tok,
                thought_tokens=thought_tok,
            )
            await _record(call)
            spent += call.cost_usd
            tokens[0] += prompt_tok
            tokens[1] += output_tok
            tokens[2] += thought_tok
            duration += call.duration_ms

            if call.truncated:
                # Truncation is why a JSON-mode response silently fails to parse and the
                # caller ends up with an empty digest. Say so in the run log.
                logger.warning(
                    "gemini truncated: finish_reason=MAX_TOKENS budget=%d output_tokens=%d "
                    "thought_tokens=%d json_mode=%s",
                    budget,
                    output_tok,
                    thought_tok,
                    json_schema is not None,
                )
            get_tracer().generation(
                name="gemini.generate",
                model=model_name,
                prompt=_prompt_preview(prompt),
                output=text,
                usage={
                    "prompt_tokens": prompt_tok,
                    "output_tokens": output_tok,
                    "thought_tokens": thought_tok,
                },
                metadata={"json_mode": json_schema is not None, "finish_reason": finish_reason},
            )
            if call.truncated and json_schema is not None and not retried and budget < _MAX_LIMIT:
                retried = True
                budget = min(budget * 2, _MAX_LIMIT)
                continue
            return GenerationResult(
                text=text,
                truncated=call.truncated,
                prompt_tokens=tokens[0],
                output_tokens=tokens[1],
                thought_tokens=tokens[2],
                model=model_name,
                stage=stage or "",
                thinking=call.thinking,
                cost_usd=spent,
                duration_ms=duration,
            )

    # ------------------------------------------------------------------- embed
    async def embed(
        self,
        texts: list[str],
        *,
        task_type: str = _EMBED_TASK_DEFAULT,
    ) -> list[list[float]]:
        """Embed texts (1536-dim, L2-normalized), up to 100 per batchEmbedContents
        request. If the batch endpoint answers 404, fall back to one embedContent
        request per text for the rest of this client's life."""
        vectors: list[list[float]] = []
        for start in range(0, len(texts), _EMBED_BATCH):
            chunk = texts[start : start + _EMBED_BATCH]
            if not self._batch_embed_missing:
                try:
                    vectors += await self._embed_batch(chunk, task_type)
                    continue
                except httpx.HTTPStatusError as exc:
                    if exc.response.status_code != 404:
                        raise
                    logger.warning(
                        "batchEmbedContents not found for %s; embedding one text per request",
                        self.embed_model,
                    )
                    self._batch_embed_missing = True
            for text in chunk:
                vectors.append(await self._embed_one(text, task_type))
        return vectors

    async def _recorded_post(self, url: str, body: dict, texts: list[str]) -> dict:
        """POST an embedding request and write one ledger entry for it. The
        response carries no token counts, so input tokens are estimated as
        characters / 4."""
        tokens = max(1, sum(len(t) for t in texts) // 4)
        call = LLMCall(
            at=datetime.now(UTC),
            stage="embed",
            model=self.embed_model,
            prompt_tokens=tokens,
            cost_usd=cost_usd(
                self.embed_model, prompt_tokens=tokens, output_tokens=0, thought_tokens=0
            ),
        )
        started = time.monotonic()
        try:
            return await self._post(url, body)
        except Exception:
            call.ok = False
            call.cost_usd = 0.0  # as for a failed generation call
            raise
        finally:
            call.duration_ms = int((time.monotonic() - started) * 1000)
            await _record(call)

    def _embed_request(self, text: str, task_type: str) -> dict[str, Any]:
        return {
            "model": f"models/{self.embed_model}",
            "content": {"parts": [{"text": text}]},
            "outputDimensionality": self.embed_dim,
            "taskType": task_type,
        }

    async def _embed_batch(self, texts: list[str], task_type: str) -> list[list[float]]:
        url = f"{self._base_url}/models/{self.embed_model}:batchEmbedContents"
        body = {"requests": [self._embed_request(t, task_type) for t in texts]}
        payload = await self._recorded_post(url, body, texts)
        embeddings = payload.get("embeddings") or []
        if len(embeddings) != len(texts):
            raise RuntimeError(
                f"batchEmbedContents returned {len(embeddings)} embeddings for "
                f"{len(texts)} texts"
            )
        values = [(e or {}).get("values") or [] for e in embeddings]
        empty = sum(1 for v in values if not v)
        if empty:
            logger.warning(
                "batchEmbedContents returned %d empty embedding(s) of %d; they become "
                "zero vectors",
                empty, len(values),
            )
        return [_l2_normalize([float(x) for x in v], dim=self.embed_dim) for v in values]

    async def _embed_one(self, text: str, task_type: str) -> list[float]:
        url = f"{self._base_url}/models/{self.embed_model}:embedContent"
        payload = await self._recorded_post(url, self._embed_request(text, task_type), [text])
        raw = (payload.get("embedding") or {}).get("values") or []
        return _l2_normalize([float(v) for v in raw], dim=self.embed_dim)

    # ------------------------------------------------------------------- judge
    async def judge(
        self,
        *,
        candidates: list[str],
        rubric: dict,
        context: str = "",
    ) -> dict:
        """LLM-as-judge in a separate generation pass with a strict JSON schema."""
        if not candidates:
            return {"winner": 0, "scores": [], "rationale": "no candidates"}

        criteria = list((rubric.get("criteria") or {}).keys()) or criteria_names()
        scale = rubric.get("scale") or {"min": 1, "max": 5}
        schema = _judge_schema(criteria, n=len(candidates))
        prompt = _judge_prompt(candidates, criteria, scale, context)

        text = await self.generate(prompt, temperature=0.0, json_schema=schema)
        try:
            parsed = json.loads(text)
        except (json.JSONDecodeError, TypeError):
            parsed = {}

        scores = parsed.get("scores")
        if not isinstance(scores, list) or len(scores) != len(candidates):
            scores = [{c: 0.0 for c in criteria} for _ in candidates]
        winner = parsed.get("winner")
        if not isinstance(winner, int) or not 0 <= winner < len(candidates):
            winner = _argmax_by_total(scores, criteria)
        rationale = parsed.get("rationale")
        if not isinstance(rationale, str):
            rationale = ""
        return {"winner": winner, "scores": scores, "rationale": rationale}


# --------------------------------------------------------------------------- #
# Judge helpers
# --------------------------------------------------------------------------- #


def _argmax_by_total(scores: list[dict], criteria: list[str]) -> int:
    totals = [sum(float(s.get(c, 0.0)) for c in criteria) for s in scores]
    return max(range(len(totals)), key=lambda i: totals[i]) if totals else 0


def _judge_schema(criteria: list[str], *, n: int) -> dict:
    score_props = {c: {"type": "number"} for c in criteria}
    return {
        "type": "object",
        "properties": {
            "winner": {"type": "integer"},
            "scores": {
                "type": "array",
                "minItems": n,
                "items": {
                    "type": "object",
                    "properties": score_props,
                    "required": list(criteria),
                },
            },
            "rationale": {"type": "string"},
        },
        "required": ["winner", "scores", "rationale"],
    }


def _judge_prompt(
    candidates: list[str], criteria: list[str], scale: dict, context: str
) -> str:
    lo, hi = scale.get("min", 1), scale.get("max", 5)
    crit_lines = "\n".join(f"- {c}" for c in criteria)
    cand_blocks = "\n\n".join(
        f"### Candidate {i}\n{cand}" for i, cand in enumerate(candidates)
    )
    ctx = f"\nContext:\n{context}\n" if context else ""
    return (
        "You are a strict editorial judge. Score each candidate on every "
        f"criterion ({lo}-{hi}), pick the best (index), and explain briefly.\n"
        f"Criteria:\n{crit_lines}\n{ctx}\n{cand_blocks}\n\n"
        "Return JSON: winner (int index), scores (one object per candidate in "
        "order), rationale (string). Be honest: do not reward manufactured "
        "importance; reward calling a quiet day quiet."
    )


def _sanitize_schema(schema: dict) -> dict:
    """Drop keys Gemini's responseSchema does not accept; keep the structural subset.

    The BOUNDS matter as much as the shape: a schema with no length limits lets a
    reasoning model run a single string field away until it burns the whole output
    budget (see generate/weekly.py). These were previously stripped here, so any
    limit an author wrote was silently discarded before the request was sent.
    """
    allowed = {
        "type",
        "properties",
        "items",
        "enum",
        "required",
        "nullable",
        "format",
        "description",
        "minLength",
        "maxLength",
        "minItems",
        "maxItems",
        "propertyOrdering",
    }
    out: dict[str, Any] = {}
    for key, value in schema.items():
        if key not in allowed:
            continue
        if key == "properties" and isinstance(value, dict):
            out[key] = {k: _sanitize_schema(v) for k, v in value.items()}
        elif key == "items" and isinstance(value, dict):
            out[key] = _sanitize_schema(value)
        else:
            out[key] = value
    # Gemini wants UPPER_CASE types.
    if isinstance(out.get("type"), str):
        out["type"] = out["type"].upper()
    return out


__all__ = ["GeminiClient"]

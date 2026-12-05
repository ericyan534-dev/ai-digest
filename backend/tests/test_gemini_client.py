"""Tests for the real Gemini client (aidigest.llm.gemini) via a mocked transport.

No network, no real key. We inject an ``httpx.MockTransport`` into the shared
``make_async_client`` so we can assert the HARD REQUIREMENTS:
  * thought parts are stripped; only answer text returned,
  * finishReason MAX_TOKENS sets truncated without raising,
  * transient TLS resets are retried (>= 5 tries),
  * embeddings are 1536-dim, L2-normalized, requested at outputDimensionality=1536,
  * judge returns {winner, scores, rationale}.
"""

from __future__ import annotations

import json
import logging
import math
from collections.abc import Iterator
from datetime import UTC, datetime
from unittest.mock import patch

import httpx
import pytest

from aidigest.config import Settings
from aidigest.eval.rubric import rubric
from aidigest.llm.base import GenerationResult, LLMClient, Message
from aidigest.llm.gemini import (
    GeminiClient,
    _extract_text,
    _l2_normalize,
    _prompt_to_contents,
    _sanitize_schema,
)
from aidigest.llm.ledger import (
    BudgetExceeded,
    LLMCall,
    MemoryLedger,
    get_ledger,
    set_ledger,
)


def _settings() -> Settings:
    return Settings(GEMINI_API_KEY="test-key", AIDIGEST_LLM_MOCK=False)  # type: ignore[call-arg]


def _patched_client_factory(transport: httpx.MockTransport):
    import aidigest.ingest.base as base

    orig = base.make_async_client

    def patched(**kwargs: object) -> httpx.AsyncClient:
        kwargs["transport"] = transport
        return orig(**kwargs)

    return patched


def test_gemini_requires_key() -> None:
    with pytest.raises(RuntimeError):
        GeminiClient(settings=Settings(GEMINI_API_KEY="", AIDIGEST_LLM_MOCK=False))  # type: ignore[call-arg]


def test_gemini_is_llmclient() -> None:
    assert isinstance(GeminiClient(settings=_settings()), LLMClient)


def test_l2_normalize_pads_and_units() -> None:
    v = _l2_normalize([3.0, 4.0], dim=1536)
    assert len(v) == 1536
    assert math.isclose(math.sqrt(sum(x * x for x in v)), 1.0, rel_tol=1e-9)
    assert math.isclose(v[0], 0.6) and math.isclose(v[1], 0.8)


def test_l2_normalize_truncates() -> None:
    assert len(_l2_normalize([1.0] * 4096, dim=1536)) == 1536


def test_l2_normalize_zero_vector_is_safe() -> None:
    v = _l2_normalize([0.0, 0.0], dim=4)
    assert v == [0.0, 0.0, 0.0, 0.0]


def test_extract_text_skips_thoughts() -> None:
    cand = {
        "content": {
            "parts": [
                {"thought": True, "text": "secret thinking"},
                {"text": "visible "},
                {"text": "answer"},
            ]
        }
    }
    assert _extract_text(cand) == "visible answer"


def test_prompt_to_contents_extracts_system() -> None:
    contents, system = _prompt_to_contents(
        [
            Message(role="system", content="SYS"),
            Message(role="user", content="hi"),
            Message(role="assistant", content="yo"),
        ]
    )
    assert system == "SYS"
    assert contents[0]["role"] == "user"
    assert contents[1]["role"] == "model"


def test_sanitize_schema_uppercases_and_filters() -> None:
    out = _sanitize_schema(
        {
            "type": "object",
            "additionalProperties": False,
            "properties": {"t": {"type": "string", "enum": ["a", "b"]}},
            "required": ["t"],
        }
    )
    assert out["type"] == "OBJECT"
    assert "additionalProperties" not in out
    assert out["properties"]["t"]["type"] == "STRING"


@pytest.mark.asyncio
async def test_generate_strips_thoughts_and_handles_max_tokens() -> None:
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            raise httpx.RemoteProtocolError("reset")  # transient -> retried
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "finishReason": "MAX_TOKENS",
                        "content": {
                            "parts": [
                                {"thought": True, "text": "thinking"},
                                {"text": "partial"},
                            ]
                        },
                    }
                ],
                "usageMetadata": {
                    "promptTokenCount": 9,
                    "candidatesTokenCount": 3,
                    "thoughtsTokenCount": 50,
                },
            },
        )

    transport = httpx.MockTransport(handler)
    with patch("aidigest.llm.gemini.make_async_client", _patched_client_factory(transport)):
        client = GeminiClient(settings=_settings())
        res = await client.generate_detailed("hello")
    assert res.text == "partial"
    assert res.truncated is True
    assert res.thought_tokens == 50
    assert calls["n"] == 2  # retried past the reset


# --------------------------------------------------------------------------- #
# maxOutputTokens budget wiring (regression: 2026-07-26 blank weekly digest —
# GEMINI_MAX_OUTPUT_TOKENS existed but was never actually passed to the API).
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_generate_detailed_default_budget_uses_configured_setting() -> None:
    seen: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["body"] = json.loads(request.content)
        return httpx.Response(
            200, json={"candidates": [{"content": {"parts": [{"text": "ok"}]}}]}
        )

    transport = httpx.MockTransport(handler)
    settings = _settings()
    with patch("aidigest.llm.gemini.make_async_client", _patched_client_factory(transport)):
        client = GeminiClient(settings=settings)
        await client.generate_detailed("hello")
    body = seen["body"]
    assert isinstance(body, dict)
    assert body["generationConfig"]["maxOutputTokens"] == settings.gemini_max_output_tokens


@pytest.mark.asyncio
async def test_generate_detailed_explicit_budget_overrides_setting() -> None:
    seen: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["body"] = json.loads(request.content)
        return httpx.Response(
            200, json={"candidates": [{"content": {"parts": [{"text": "ok"}]}}]}
        )

    transport = httpx.MockTransport(handler)
    with patch("aidigest.llm.gemini.make_async_client", _patched_client_factory(transport)):
        client = GeminiClient(settings=_settings())
        await client.generate_detailed("hello", max_output_tokens=32768)
    body = seen["body"]
    assert isinstance(body, dict)
    assert body["generationConfig"]["maxOutputTokens"] == 32768


@pytest.mark.asyncio
async def test_generate_detailed_max_tokens_logs_warning_without_raising(
    caplog: pytest.LogCaptureFixture,
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "finishReason": "MAX_TOKENS",
                        "content": {"parts": [{"text": "partial output"}]},
                    }
                ],
                "usageMetadata": {
                    "promptTokenCount": 10,
                    "candidatesTokenCount": 5,
                    "thoughtsTokenCount": 100,
                },
            },
        )

    transport = httpx.MockTransport(handler)
    with patch("aidigest.llm.gemini.make_async_client", _patched_client_factory(transport)):
        client = GeminiClient(settings=_settings())
        with caplog.at_level(logging.WARNING, logger="aidigest.llm"):
            result = await client.generate_detailed("hello")
    assert result.truncated is True
    assert result.text == "partial output"  # never raises; returns the partial text
    assert any(
        record.levelno == logging.WARNING and "MAX_TOKENS" in record.message
        for record in caplog.records
    )


@pytest.mark.asyncio
async def test_embed_is_1536_normalized_and_requests_matryoshka() -> None:
    seen: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json={"embeddings": [{"values": [0.5] * 1536}]})

    transport = httpx.MockTransport(handler)
    with patch("aidigest.llm.gemini.make_async_client", _patched_client_factory(transport)):
        client = GeminiClient(settings=_settings())
        vecs = await client.embed(["doc"], task_type="RETRIEVAL_DOCUMENT")
    assert len(vecs) == 1 and len(vecs[0]) == 1536
    assert math.isclose(math.sqrt(sum(x * x for x in vecs[0])), 1.0, rel_tol=1e-9)
    assert str(seen["url"]).endswith(":batchEmbedContents")
    body = seen["body"]
    assert isinstance(body, dict)
    [req] = body["requests"]
    assert req["model"] == f"models/{client.embed_model}"
    assert req["content"] == {"parts": [{"text": "doc"}]}
    assert req["outputDimensionality"] == 1536
    assert req["taskType"] == "RETRIEVAL_DOCUMENT"


def _batch_handler(sizes: list[int]):
    """Answer batchEmbedContents with one vector per request, recording batch sizes;
    vector i points along axis i so the order can be checked."""
    counter = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        sizes.append(len(body["requests"]))
        out = []
        for _ in body["requests"]:
            vec = [0.0] * 1536
            vec[counter["n"]] = 2.0
            counter["n"] += 1
            out.append({"values": vec})
        return httpx.Response(200, json={"embeddings": out})

    return handler


@pytest.mark.asyncio
async def test_embed_sends_at_most_100_texts_per_request_in_order(
    ledger: MemoryLedger,
) -> None:
    sizes: list[int] = []
    transport = httpx.MockTransport(_batch_handler(sizes))
    with patch("aidigest.llm.gemini.make_async_client", _patched_client_factory(transport)):
        client = GeminiClient(settings=_settings())
        vecs = await client.embed([f"text {i}" for i in range(250)])
    assert sizes == [100, 100, 50]
    assert [v.index(1.0) for v in vecs] == list(range(250))  # order kept, normalised
    embed_calls = [c for c in ledger.calls if c.stage == "embed"]
    assert len(embed_calls) == 3 and all(c.ok and c.prompt_tokens > 0 for c in embed_calls)
    assert all(c.model == client.embed_model for c in embed_calls)


@pytest.mark.asyncio
async def test_embed_falls_back_to_one_request_per_text_on_404(ledger: MemoryLedger) -> None:
    urls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        urls.append(request.url.path.rsplit(":", 1)[-1])
        if request.url.path.endswith(":batchEmbedContents"):
            return httpx.Response(404, json={"error": {"message": "not found"}})
        return httpx.Response(200, json={"embedding": {"values": [0.5] * 1536}})

    transport = httpx.MockTransport(handler)
    with patch("aidigest.llm.gemini.make_async_client", _patched_client_factory(transport)):
        client = GeminiClient(settings=_settings())
        first = await client.embed(["a", "b"])
        second = await client.embed(["c"])
    assert len(first) == 2 and len(second) == 1
    # the batch endpoint is tried once; after the 404 every text goes on its own
    assert urls == ["batchEmbedContents", "embedContent", "embedContent", "embedContent"]
    embed_calls = [c for c in ledger.calls if c.stage == "embed"]
    assert [c.ok for c in embed_calls] == [False, True, True, True]
    assert embed_calls[0].cost_usd == 0.0  # a failed request is not charged
    assert all(c.cost_usd > 0 for c in embed_calls[1:])


@pytest.mark.asyncio
async def test_empty_vectors_in_a_batch_are_warned_about(
    caplog: pytest.LogCaptureFixture,
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200, json={"embeddings": [{"values": [1.0] * 1536}, {"values": []}, {}]}
        )

    with patch(
        "aidigest.llm.gemini.make_async_client",
        _patched_client_factory(httpx.MockTransport(handler)),
    ), caplog.at_level(logging.WARNING, logger="aidigest.llm"):
        client = GeminiClient(settings=_settings())
        vecs = await client.embed(["a", "b", "c"])
    assert len(vecs) == 3 and not any(vecs[1]) and not any(vecs[2])
    assert any("2 empty embedding(s) of 3" in r.message for r in caplog.records)


@pytest.mark.asyncio
async def test_embed_raises_on_other_errors_and_on_a_short_reply() -> None:
    def server_error(request: httpx.Request) -> httpx.Response:
        return httpx.Response(400, json={"error": {"message": "bad request"}})

    with patch(
        "aidigest.llm.gemini.make_async_client",
        _patched_client_factory(httpx.MockTransport(server_error)),
    ):
        client = GeminiClient(settings=_settings())
        with pytest.raises(httpx.HTTPStatusError):
            await client.embed(["a"])

    def short(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"embeddings": [{"values": [1.0]}]})

    with patch(
        "aidigest.llm.gemini.make_async_client",
        _patched_client_factory(httpx.MockTransport(short)),
    ):
        client = GeminiClient(settings=_settings())
        with pytest.raises(RuntimeError, match="1 embeddings for 2 texts"):
            await client.embed(["a", "b"])


@pytest.mark.asyncio
async def test_generate_json_mode_sets_response_schema() -> None:
    seen: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            json={"candidates": [{"content": {"parts": [{"text": '{"ok": true}'}]}}]},
        )

    transport = httpx.MockTransport(handler)
    schema = {"type": "object", "properties": {"ok": {"type": "boolean"}}}
    with patch("aidigest.llm.gemini.make_async_client", _patched_client_factory(transport)):
        client = GeminiClient(settings=_settings())
        out = await client.generate("x", json_schema=schema)
    assert json.loads(out) == {"ok": True}
    body = seen["body"]
    assert isinstance(body, dict)
    cfg = body["generationConfig"]
    assert cfg["responseMimeType"] == "application/json"
    assert cfg["responseSchema"]["type"] == "OBJECT"


@pytest.mark.asyncio
async def test_judge_returns_winner_scores_rationale() -> None:
    payload = {
        "winner": 1,
        "scores": [
            {"insight": 2, "accuracy": 3, "narrative": 2, "personal_fit": 2, "honesty": 3},
            {"insight": 5, "accuracy": 5, "narrative": 4, "personal_fit": 4, "honesty": 5},
        ],
        "rationale": "second is sharper",
    }

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"candidates": [{"content": {"parts": [{"text": json.dumps(payload)}]}}]},
        )

    transport = httpx.MockTransport(handler)
    with patch("aidigest.llm.gemini.make_async_client", _patched_client_factory(transport)):
        client = GeminiClient(settings=_settings())
        res = await client.judge(candidates=["a", "b"], rubric=rubric())
    assert res["winner"] == 1
    assert len(res["scores"]) == 2
    assert res["rationale"] == "second is sharper"


@pytest.mark.asyncio
async def test_judge_empty_candidates() -> None:
    client = GeminiClient(settings=_settings())
    res = await client.judge(candidates=[], rubric=rubric())
    assert res["winner"] == 0
    assert res["scores"] == []


# --------------------------------------------------------------------------- #
# Stages, thinking level, call ledger, budget
# --------------------------------------------------------------------------- #


@pytest.fixture
def ledger() -> Iterator[MemoryLedger]:
    previous = get_ledger()
    led = MemoryLedger()
    set_ledger(led)
    yield led
    set_ledger(previous)


def _reply(
    finish: str = "STOP", text: str = "ok", *, prompt: int = 1000, out: int = 200, thought: int = 300
) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "candidates": [{"finishReason": finish, "content": {"parts": [{"text": text}]}}],
            "usageMetadata": {
                "promptTokenCount": prompt,
                "candidatesTokenCount": out,
                "thoughtsTokenCount": thought,
            },
        },
    )


async def _run(
    replies: list[httpx.Response],
    sent: list[httpx.Request] | None = None,
    **kwargs: object,
) -> tuple[GenerationResult, list[httpx.Request]]:
    """Call generate_detailed against canned replies; return (result, requests).

    Pass ``sent`` to keep the request list even when the call raises.
    """
    requests: list[httpx.Request] = sent if sent is not None else []
    queue = list(replies)

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return queue.pop(0)

    transport = httpx.MockTransport(handler)
    with patch("aidigest.llm.gemini.make_async_client", _patched_client_factory(transport)):
        client = GeminiClient(settings=_settings())
        result = await client.generate_detailed("hello", **kwargs)  # type: ignore[arg-type]
    return result, requests


def _body(request: httpx.Request) -> dict:
    return json.loads(request.content)  # type: ignore[no-any-return]


async def test_stage_sets_model_thinking_and_limit(ledger: MemoryLedger) -> None:
    result, requests = await _run([_reply()], stage="rank_list")
    assert "/models/gemini-4-hydrogen:generateContent" in str(requests[0].url)
    cfg = _body(requests[0])["generationConfig"]
    assert cfg["thinkingConfig"] == {"thinkingLevel": "high"}
    assert cfg["maxOutputTokens"] == 16384
    assert cfg["temperature"] == 0.3
    assert (result.stage, result.thinking, result.model) == ("rank_list", "high", "gemini-4-hydrogen")


async def test_explicit_arguments_beat_the_stage(ledger: MemoryLedger) -> None:
    _, requests = await _run(
        [_reply()],
        stage="rank_list",
        thinking="low",
        model="gemini-4-neon",
        max_output_tokens=500,
        temperature=0.9,
    )
    assert "/models/gemini-4-neon:generateContent" in str(requests[0].url)
    cfg = _body(requests[0])["generationConfig"]
    assert cfg["thinkingConfig"] == {"thinkingLevel": "low"}
    assert (cfg["maxOutputTokens"], cfg["temperature"]) == (500, 0.9)


async def test_non_gemini4_model_sends_no_thinking_config(ledger: MemoryLedger) -> None:
    _, requests = await _run([_reply()], model="gemini-3.5-flash", thinking="high")
    assert "thinkingConfig" not in _body(requests[0])["generationConfig"]


async def test_unstaged_call_uses_settings_defaults(ledger: MemoryLedger) -> None:
    _, requests = await _run([_reply()], model="gemini-4-hydrogen")
    cfg = _body(requests[0])["generationConfig"]
    assert cfg["thinkingConfig"] == {"thinkingLevel": "medium"}
    assert (cfg["maxOutputTokens"], cfg["temperature"]) == (8192, 0.7)


async def test_call_is_recorded_with_cost(ledger: MemoryLedger) -> None:
    result, _ = await _run([_reply()], stage="item_extract")
    call = ledger.calls[-1]
    assert (call.stage, call.thinking, call.ok) == ("item_extract", "low", True)
    assert call.cost_usd == pytest.approx(0.00525)
    assert (call.prompt_tokens, call.output_tokens, call.thought_tokens) == (1000, 200, 300)
    assert result.cost_usd == pytest.approx(0.00525)


async def test_failed_call_is_recorded_and_raised(ledger: MemoryLedger) -> None:
    with pytest.raises(httpx.HTTPStatusError):
        await _run([httpx.Response(400, json={"error": "bad"})], stage="item_extract")
    assert [(c.ok, c.cost_usd) for c in ledger.calls] == [(False, 0.0)]


async def test_truncated_json_retries_with_doubled_limit(ledger: MemoryLedger) -> None:
    schema = {"type": "object", "properties": {"a": {"type": "string"}}}
    result, requests = await _run(
        [_reply("MAX_TOKENS", '{"a": "tr'), _reply("STOP", '{"a": "x"}')],
        stage="item_extract",
        json_schema=schema,
    )
    limits = [_body(r)["generationConfig"]["maxOutputTokens"] for r in requests]
    assert limits == [4096, 8192]
    assert len(ledger.calls) == 2 and ledger.calls[0].truncated is True
    assert result.text == '{"a": "x"}' and result.truncated is False
    assert result.cost_usd == pytest.approx(0.0105)
    assert (result.prompt_tokens, result.output_tokens, result.thought_tokens) == (2000, 400, 600)


async def test_truncated_json_retry_is_capped(ledger: MemoryLedger) -> None:
    schema = {"type": "object", "properties": {"a": {"type": "string"}}}
    _, requests = await _run(
        [_reply("MAX_TOKENS"), _reply("STOP")], json_schema=schema, max_output_tokens=60000
    )
    assert _body(requests[1])["generationConfig"]["maxOutputTokens"] == 65536


async def test_truncated_text_is_not_retried(ledger: MemoryLedger) -> None:
    result, requests = await _run([_reply("MAX_TOKENS")])
    assert len(requests) == 1 and result.truncated is True


async def test_budget_exceeded_raises_before_any_request(ledger: MemoryLedger) -> None:
    await ledger.record(
        LLMCall(at=datetime.now(UTC), stage="x", model="gemini-4-hydrogen", cost_usd=8.01)
    )
    sent: list[httpx.Request] = []
    with pytest.raises(BudgetExceeded):
        await _run([_reply()], sent, stage="item_extract")
    assert sent == []
    assert len(ledger.calls) == 1


async def test_budget_zero_disables_the_check(ledger: MemoryLedger) -> None:
    await ledger.record(
        LLMCall(at=datetime.now(UTC), stage="x", model="gemini-4-hydrogen", cost_usd=100.0)
    )
    settings = Settings(GEMINI_API_KEY="k", AIDIGEST_LLM_MOCK=False, AIDIGEST_DAILY_BUDGET_USD=0)  # type: ignore[call-arg]
    transport = httpx.MockTransport(lambda r: _reply())
    with patch("aidigest.llm.gemini.make_async_client", _patched_client_factory(transport)):
        res = await GeminiClient(settings=settings).generate_detailed("hi")
    assert res.text == "ok"


class _BrokenLedger:
    async def record(self, call: LLMCall) -> None:
        raise RuntimeError("database down")

    async def spent_since(self, since: datetime) -> float:
        return 0.0


async def test_ledger_write_failure_does_not_lose_the_result(
    ledger: MemoryLedger, caplog: pytest.LogCaptureFixture
) -> None:
    set_ledger(_BrokenLedger())
    with caplog.at_level(logging.ERROR, logger="aidigest.llm"):
        result, _ = await _run([_reply()], stage="item_extract")
    assert result.text == "ok"
    assert "item_extract" in caplog.text and "gemini-4-hydrogen" in caplog.text

"""Which model-call failures count as transient."""

from __future__ import annotations

import json

import httpx
import pytest

from aidigest.llm.errors import is_transient
from aidigest.llm.ledger import BudgetExceeded
from tests.events_fakes import http_status_error


@pytest.mark.parametrize(
    "exc",
    [
        httpx.ConnectError("refused"),
        httpx.ReadTimeout("slow"),
        httpx.RemoteProtocolError("closed"),
        http_status_error(408),
        http_status_error(429),
        http_status_error(500),
        http_status_error(503),
        json.JSONDecodeError("Expecting value", "<html>", 0),
    ],
)
def test_transient(exc: BaseException) -> None:
    assert is_transient(exc)


@pytest.mark.parametrize(
    "exc",
    [
        http_status_error(400),
        http_status_error(401),
        http_status_error(403),
        http_status_error(404),
        BudgetExceeded("spent"),
        KeyError("unknown LLM stage"),
        RuntimeError("GEMINI_API_KEY is empty"),
        ValueError("bad"),
    ],
)
def test_not_transient(exc: BaseException) -> None:
    assert not is_transient(exc)

"""Sending an issue to Telegram: rich message first, chunked fallback."""

from __future__ import annotations

import json

import httpx
import pytest
from pytest_httpx import HTTPXMock

from aidigest.config import get_settings
from aidigest.deliver import telegram_issue
from aidigest.issue.document import IssueSection, Point
from tests.test_render_email import doc, full_doc, item

BASE = "https://api.telegram.org/botSECRET-TOKEN-123"


@pytest.fixture(autouse=True)
def configured(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "SECRET-TOKEN-123")
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "42")
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


@pytest.fixture
def sleeps(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    calls: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        calls.append(seconds)

    monkeypatch.setattr(telegram_issue.asyncio, "sleep", fake_sleep)
    return calls


def big_doc():
    items = [
        item(n, "top", f"Story {n}", points=[Point(label="Note", text="Sentence. " * 30)])
        for n in range(1, 40)
    ]
    return doc(None, [IssueSection(key="top", heading="Top stories", items=items)])


async def test_rich_message_is_used_first(httpx_mock: HTTPXMock, sleeps: list[float]) -> None:
    httpx_mock.add_response(url=f"{BASE}/sendRichMessage", json={"ok": True})
    assert await telegram_issue.send_issue(full_doc(), site_url="https://s.example/1") is True
    request = httpx_mock.get_requests()[0]
    body = json.loads(request.content)
    assert body["chat_id"] == "42"
    assert body["link_preview_options"] == {"is_disabled": True}
    assert body["text"].startswith("# A Headline") and "reply_markup" not in body
    assert len(httpx_mock.get_requests()) == 1 and sleeps == []


@pytest.mark.parametrize("status", [400, 404])
async def test_falls_back_to_chunks(
    httpx_mock: HTTPXMock, sleeps: list[float], status: int
) -> None:
    httpx_mock.add_response(url=f"{BASE}/sendRichMessage", status_code=status, json={"ok": False})
    httpx_mock.add_response(url=f"{BASE}/sendMessage", json={"ok": True}, is_reusable=True)
    d = big_doc()
    assert await telegram_issue.send_issue(d) is True
    sends = [r for r in httpx_mock.get_requests() if r.url.path.endswith("sendMessage")]
    assert len(sends) > 1
    assert all(json.loads(r.content)["parse_mode"] == "HTML" for r in sends)
    assert sleeps == [1.0] * (len(sends) - 1)


async def test_rejected_part_returns_false(httpx_mock: HTTPXMock, sleeps: list[float]) -> None:
    httpx_mock.add_response(url=f"{BASE}/sendRichMessage", status_code=404, json={"ok": False})
    httpx_mock.add_response(url=f"{BASE}/sendMessage", json={"ok": True})
    httpx_mock.add_response(url=f"{BASE}/sendMessage", status_code=400, json={"ok": False})
    assert await telegram_issue.send_issue(big_doc()) is False
    sends = [r for r in httpx_mock.get_requests() if r.url.path.endswith("sendMessage")]
    assert len(sends) == 2


async def test_not_configured_is_a_noop(
    monkeypatch: pytest.MonkeyPatch, httpx_mock: HTTPXMock
) -> None:
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "")
    get_settings.cache_clear()
    assert await telegram_issue.send_issue(full_doc()) is False
    assert httpx_mock.get_requests() == []


@pytest.mark.parametrize("status", [401, 403, 500, 429])
async def test_http_failures_return_false_and_never_leak_the_token(
    httpx_mock: HTTPXMock, caplog: pytest.LogCaptureFixture, status: int
) -> None:
    httpx_mock.add_response(url=f"{BASE}/sendRichMessage", status_code=status, is_reusable=True)
    with caplog.at_level("DEBUG"):
        assert await telegram_issue.send_issue(full_doc()) is False
    assert "SECRET-TOKEN-123" not in caplog.text
    assert f"HTTP {status}" in caplog.text
    sends = [r for r in httpx_mock.get_requests() if r.url.path.endswith("sendMessage")]
    assert sends == []


@pytest.mark.parametrize("status", [401, 500])
async def test_post_error_text_has_no_token(httpx_mock: HTTPXMock, status: int) -> None:
    httpx_mock.add_response(status_code=status, is_reusable=True)
    with pytest.raises(telegram_issue.TelegramError) as caught:
        await telegram_issue._post(BASE, "sendRichMessage", {})
    assert "SECRET-TOKEN-123" not in str(caught.value)
    assert "SECRET-TOKEN-123" not in repr(caught.value)
    assert caught.value.status == status and caught.value.method == "sendRichMessage"


async def test_transport_error_is_reported_without_the_url(
    httpx_mock: HTTPXMock, caplog: pytest.LogCaptureFixture
) -> None:
    httpx_mock.add_exception(httpx.ConnectError("boom"), is_reusable=True)
    with caplog.at_level("DEBUG"):
        assert await telegram_issue.send_issue(full_doc()) is False
    assert "SECRET-TOKEN-123" not in caplog.text


async def test_server_error_on_rich_method_is_not_a_silent_fallback(httpx_mock: HTTPXMock) -> None:
    httpx_mock.add_response(url=f"{BASE}/sendRichMessage", status_code=502, is_reusable=True)
    assert await telegram_issue.send_issue(full_doc()) is False
    assert all(r.url.path.endswith("sendRichMessage") for r in httpx_mock.get_requests())


async def test_non_json_body_is_not_accepted(httpx_mock: HTTPXMock) -> None:
    httpx_mock.add_response(url=f"{BASE}/sendRichMessage", status_code=200, content=b"<html>")
    assert await telegram_issue.send_issue(full_doc()) is False


@pytest.mark.parametrize("status", [401, 500])
async def test_error_is_not_chained_to_the_http_error(httpx_mock: HTTPXMock, status: int) -> None:
    httpx_mock.add_response(status_code=status, is_reusable=True)
    with pytest.raises(telegram_issue.TelegramError) as caught:
        await telegram_issue._post(BASE, "sendMessage", {})
    assert caught.value.__cause__ is None and caught.value.__context__ is None


async def test_transport_error_is_not_chained(httpx_mock: HTTPXMock) -> None:
    httpx_mock.add_exception(httpx.ConnectError("boom"), is_reusable=True)
    with pytest.raises(telegram_issue.TelegramError) as caught:
        await telegram_issue._post(BASE, "sendMessage", {})
    assert caught.value.__cause__ is None and caught.value.__context__ is None


async def test_daily_sender_logs_status_only(
    httpx_mock: HTTPXMock, caplog: pytest.LogCaptureFixture
) -> None:
    from datetime import UTC, datetime

    from aidigest.deliver import telegram_bot
    from aidigest.models import DailyDigest, ImportanceTier

    digest = DailyDigest(
        id="daily-2026-06-21",
        date="2026-06-21",
        tldr="Quiet.",
        overall_tier=ImportanceTier.QUIET_DAY,
        quiet_day=True,
        created_at=datetime(2026, 6, 21, tzinfo=UTC),
    )
    httpx_mock.add_response(status_code=403, is_reusable=True)
    with caplog.at_level("DEBUG"):
        assert await telegram_bot.send_daily(digest) is False
    assert "SECRET-TOKEN-123" not in caplog.text
    assert "HTTP 403" in caplog.text


@pytest.mark.parametrize(
    "failure",
    [httpx.ConnectError("refused"), httpx.ReadTimeout("slow"), httpx.ConnectTimeout("slower")],
)
async def test_transport_failures_become_a_telegram_error_without_the_url(
    httpx_mock: HTTPXMock, failure: Exception
) -> None:
    httpx_mock.add_exception(failure, is_reusable=True)
    with pytest.raises(telegram_issue.TelegramError) as caught:
        await telegram_issue._post(BASE, "sendMessage", {})
    assert "SECRET-TOKEN-123" not in str(caught.value) and "SECRET-TOKEN-123" not in repr(
        caught.value
    )
    assert caught.value.__cause__ is None and caught.value.__context__ is None

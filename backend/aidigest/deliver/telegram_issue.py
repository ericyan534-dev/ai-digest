"""Send an issue document to the configured Telegram chat.

The rich-message method takes the whole issue as Markdown. When the Bot API does not
offer it (HTTP 400 or 404) the issue is sent as HTML chunks, one message per chunk.
"""

from __future__ import annotations

import asyncio
import logging
import re

import httpx

from aidigest.config import get_settings
from aidigest.deliver.telegram_bot import telegram_base_url
from aidigest.ingest.base import make_async_client, with_retry
from aidigest.issue.document import IssueDocument
from aidigest.render import telegram

log = logging.getLogger("aidigest.deliver")

_NOT_AVAILABLE = (400, 404)
_TOKEN_IN_PATH = re.compile(r"/bot[^/\s\"]+/")
_CHUNK_PAUSE_SECONDS = 1.0


class _RedactBotToken(logging.Filter):
    """Mask the bot token in the request lines the HTTP client logs (the token is in the URL path)."""

    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.args, tuple):
            record.args = tuple(
                _TOKEN_IN_PATH.sub("/bot***/", str(arg)) if "/bot" in str(arg) else arg
                for arg in record.args
            )
        return True


def _install_log_redaction() -> None:
    logger = logging.getLogger("httpx")
    if not any(isinstance(f, _RedactBotToken) for f in logger.filters):
        logger.addFilter(_RedactBotToken())


_install_log_redaction()


class TelegramError(RuntimeError):
    """A failed Bot API call. Carries the method and HTTP status only: the request URL holds the bot token."""

    def __init__(self, method: str, status: int | None = None) -> None:
        self.method = method
        self.status = status
        super().__init__(
            f"telegram {method} failed: {'HTTP ' + str(status) if status else 'no response'}"
        )


def _is_transient(status: int) -> bool:
    return status == 429 or status >= 500


async def _post(base: str, method: str, payload: dict[str, object]) -> httpx.Response:
    """POST one Bot API method.

    400 and 404 come back to the caller. Transient statuses and transport errors are retried;
    every other failure raises `TelegramError`, which never mentions the URL.
    """
    url = f"{base}/{method}"

    async def attempt() -> httpx.Response:
        async with make_async_client() as client:
            resp = await client.post(url, json=payload)
        if resp.is_success or resp.status_code in _NOT_AVAILABLE:
            return resp
        if _is_transient(resp.status_code):
            # Raised only so the retry helper sees a transient status; the message omits the URL.
            raise httpx.HTTPStatusError(
                f"telegram {method}: HTTP {resp.status_code}", request=resp.request, response=resp
            )
        raise TelegramError(method, resp.status_code)

    failure: TelegramError
    try:
        return await with_retry(attempt)
    except TelegramError as exc:
        failure = TelegramError(method, exc.status)
    except httpx.HTTPStatusError as exc:
        failure = TelegramError(method, exc.response.status_code)
    except httpx.HTTPError:
        failure = TelegramError(method)
    # Raised outside the handlers so the HTTP error, whose text holds the URL, is not chained.
    raise failure


def _accepted(resp: httpx.Response) -> bool:
    if resp.status_code != 200:
        return False
    try:
        body = resp.json()
    except ValueError:
        return False
    return isinstance(body, dict) and bool(body.get("ok", False))


async def send_issue(doc: IssueDocument, *, site_url: str | None = None) -> bool:
    """Send the issue; True only when every part was accepted.

    False when Telegram is not configured, when a part is rejected, or when the Bot API
    fails; the failure is logged by method and status, never by URL.
    """
    cfg = get_settings()
    if not cfg.telegram_enabled:
        return False
    try:
        return await _send(
            doc,
            site_url,
            base=telegram_base_url(cfg.telegram_bot_token),
            chat_id=cfg.telegram_chat_id,
        )
    except TelegramError as exc:
        log.warning("%s", exc)
        return False


async def _send(doc: IssueDocument, site_url: str | None, *, base: str, chat_id: str) -> bool:
    rich = await _post(
        base,
        "sendRichMessage",
        {
            "chat_id": chat_id,
            "text": telegram.render_markdown(doc, site_url=site_url),
            "link_preview_options": {"is_disabled": True},
        },
    )
    if rich.status_code not in _NOT_AVAILABLE:
        return _accepted(rich)

    log.info("telegram rich message unavailable (%s); sending chunks", rich.status_code)
    chunks = telegram.render_html_chunks(doc, site_url=site_url)
    for index, chunk in enumerate(chunks):
        if index:
            await asyncio.sleep(_CHUNK_PAUSE_SECONDS)
        resp = await _post(
            base,
            "sendMessage",
            {
                "chat_id": chat_id,
                "text": chunk,
                "parse_mode": "HTML",
                "link_preview_options": {"is_disabled": True},
            },
        )
        if not _accepted(resp):
            log.warning(
                "telegram chunk %d of %d rejected (%s)", index + 1, len(chunks), resp.status_code
            )
            return False
    return True

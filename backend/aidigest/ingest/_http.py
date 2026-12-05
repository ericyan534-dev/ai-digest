"""Small fetch helpers shared by the JSON and XML adapters."""

from __future__ import annotations

import json
from typing import Any

import httpx

from aidigest.ingest._health import note_error
from aidigest.ingest.base import fetch_text


async def get_json(url: str, *, client: httpx.AsyncClient) -> Any | None:
    """The decoded JSON at `url`, or None (with an error noted) when it is not JSON.

    Network and HTTP errors propagate to the caller.
    """
    text = await fetch_text(url, client=client)
    try:
        return json.loads(text)
    except ValueError:
        note_error(f"{url}: expected JSON, got {text[:60]!r}")
        return None

"""Defensive parsing of JSON replies from the model."""

from __future__ import annotations

import json
from typing import Any


class ReplyError(ValueError):
    """A model reply was not JSON or did not have the expected shape."""


def json_list_field(text: str, key: str) -> list[Any]:
    """Parse ``text`` as a JSON object and return its list under ``key``.

    Raises ``ReplyError`` when the text is not JSON, not an object, or the field
    is missing or not a list.
    """
    try:
        payload = json.loads(text)
    except (json.JSONDecodeError, TypeError) as exc:
        raise ReplyError(f"reply is not JSON: {text[:200]!r}") from exc
    if not isinstance(payload, dict):
        raise ReplyError(f"reply is not a JSON object: {text[:200]!r}")
    value = payload.get(key)
    if not isinstance(value, list):
        raise ReplyError(f"reply has no list field {key!r}: {text[:200]!r}")
    return value

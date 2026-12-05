"""Which failures of a model call are worth tolerating.

A transient failure (the network, a timeout, the service busy or failing, a body
that is not JSON) may be skipped and retried on a later run. Anything else, such
as a rejected request, a bad key, an unknown model or stage, or the spending limit,
is a configuration error and must stop the run.
"""

from __future__ import annotations

import json

import httpx

_TRANSIENT_STATUS = frozenset({408, 429})


def is_transient(exc: BaseException) -> bool:
    """True for transport errors, HTTP 408, 429 and 5xx, and a body that is not JSON."""
    if isinstance(exc, httpx.TransportError):
        return True
    if isinstance(exc, httpx.HTTPStatusError):
        status = exc.response.status_code
        return status in _TRANSIENT_STATUS or 500 <= status <= 599
    return isinstance(exc, json.JSONDecodeError)


__all__ = ["is_transient"]

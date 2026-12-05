"""Token prices and per-call cost."""

from __future__ import annotations

import logging

logger = logging.getLogger("aidigest.llm")

# model -> (input, output) USD per million tokens. Thinking is billed as output.
_PRICES: dict[str, tuple[float, float]] = {
    "gemini-4-hydrogen": (1.50, 7.50),
    "gemini-4-carbon": (4.00, 20.00),
    "gemini-4-neon": (3.00, 15.00),
    "gemini-3.5-flash-lite": (0.30, 2.50),
    "gemini-embedding-001": (0.15, 0.0),
}
_warned: set[str] = set()


def cost_usd(model: str, *, prompt_tokens: int, output_tokens: int, thought_tokens: int) -> float:
    """Dollar cost of one call; an unknown model costs 0.0 (one warning per model)."""
    price = _PRICES.get(model)
    if price is None:
        if model not in _warned:
            _warned.add(model)
            logger.warning("no price known for model %r; recording cost 0.0", model)
        return 0.0
    in_price, out_price = price
    return (prompt_tokens * in_price + (output_tokens + thought_tokens) * out_price) / 1_000_000

"""Stage table and pricing."""

from __future__ import annotations

import pytest

from aidigest.llm.pricing import cost_usd
from aidigest.llm.stages import StageConfig, get_stage


def test_stage_table_values() -> None:
    assert get_stage("item_extract") == StageConfig(
        model="gemini-4-hydrogen", thinking="low", max_output_tokens=4096
    )
    assert get_stage("rank_list").thinking == "high"
    assert get_stage("rank_list").max_output_tokens == 16384
    # long newsletter chunks spend thousands of thought tokens even at low thinking
    assert get_stage("reference_extract") == StageConfig(
        model="gemini-4-hydrogen", thinking="low", max_output_tokens=16384
    )
    assert get_stage("judge").model == "gemini-4-carbon"
    with pytest.raises(KeyError, match="item_extract"):
        get_stage("nope")


def test_cost_of_a_hydrogen_call() -> None:
    assert cost_usd(
        "gemini-4-hydrogen", prompt_tokens=1000, output_tokens=200, thought_tokens=300
    ) == pytest.approx(0.00525)
    assert cost_usd("some-unknown-model", prompt_tokens=10, output_tokens=10, thought_tokens=0) == 0.0

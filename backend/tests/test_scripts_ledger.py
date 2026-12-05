"""Scripts that call the model record their spend in the database."""

from __future__ import annotations

import importlib

import pytest

from aidigest.config import get_settings
from aidigest.llm.ledger import DbLedger, MemoryLedger, get_ledger, set_ledger
from scripts._common import use_database_ledger

MODEL_SCRIPTS = [
    "extract_facts",
    "assign_events",
    "consolidate_events",
    "event_quality",
    "rank_day",
    "write_issue",
    "run_shadow",
    "reference_build",
    "baseline_report",
]


@pytest.fixture
def restore_ledger() -> object:
    previous = get_ledger()
    yield None
    set_ledger(previous)


def test_a_mocked_model_keeps_the_memory_ledger(restore_ledger: object) -> None:
    set_ledger(MemoryLedger())
    assert get_settings().llm_mock
    use_database_ledger()
    assert isinstance(get_ledger(), MemoryLedger)


def test_a_real_model_gets_the_database_ledger(
    restore_ledger: object, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("AIDIGEST_LLM_MOCK", "0")
    get_settings.cache_clear()
    try:
        set_ledger(MemoryLedger())
        use_database_ledger()
        first = get_ledger()
        assert isinstance(first, DbLedger)
        use_database_ledger()
        assert get_ledger() is first
    finally:
        monkeypatch.delenv("AIDIGEST_LLM_MOCK", raising=False)
        get_settings.cache_clear()


@pytest.mark.parametrize("name", MODEL_SCRIPTS)
def test_every_script_that_calls_the_model_selects_the_database_ledger(name: str) -> None:
    module = importlib.import_module(f"scripts.{name}")
    assert module.use_database_ledger is use_database_ledger
    source = importlib.util.find_spec(f"scripts.{name}").origin  # type: ignore[union-attr]
    text = open(source, encoding="utf-8").read()
    assert text.index("setup_logging()\n    use_database_ledger()") > 0

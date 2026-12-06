"""Calls made through a staged client are named in the ledger and priced by their stage."""

from __future__ import annotations

from aidigest.llm.staged import staged
from aidigest.llm.stages import get_stage
from tests.events_fakes import FakeLLM


async def test_generation_calls_run_under_the_stage() -> None:
    llm = FakeLLM({"stories_curate": "{}", "other": "{}"})
    client = staged(llm, "stories_curate")
    assert await client.generate("prompt", temperature=0.0) == "{}"
    result = await client.generate_detailed("prompt")
    assert result.text == "{}"
    assert llm.calls["stories_curate"] == 2
    await client.generate("prompt", stage="other")  # an explicit stage is kept
    assert llm.calls["other"] == 1 and llm.calls["stories_curate"] == 2


async def test_other_methods_reach_the_wrapped_client() -> None:
    llm = FakeLLM({})
    client = staged(llm, "stories_curate")
    assert client.embed_dim == llm.embed_dim
    await client.embed(["a"])
    assert llm.embedded and llm.embedded[0][0] == "a"


def test_the_curation_stage_uses_the_current_model_at_the_lowest_thinking_level() -> None:
    stage = get_stage("stories_curate")
    assert stage.model == "gemini-4-hydrogen" and stage.thinking == "low"


async def _build_stories(repo, monkeypatch, llm=None):  # type: ignore[no-untyped-def]
    from datetime import UTC, datetime

    from aidigest.flows import pipeline
    from aidigest.models import Family, Item

    item = Item(
        id="it1",
        source="rss:acme",
        family=Family.INDUSTRY,
        url="https://acme.example/post",
        title="Acme releases Orion",
        published_at=datetime.now(UTC),
        raw_text="Acme released Orion today for everyone to use and test.",
    )
    await repo.upsert_items([item])
    seen: dict[str, object] = {}

    async def get_repo():  # type: ignore[no-untyped-def]
        return repo

    async def spy(stories, *, profile, llm=None):  # type: ignore[no-untyped-def]
        seen["llm"] = llm
        await llm.generate("curate")
        return stories

    monkeypatch.setattr(pipeline, "get_repo", get_repo)
    monkeypatch.setattr(pipeline, "curate_stories", spy)
    return pipeline, seen


async def test_a_caller_can_have_story_building_curate_under_its_own_stage(  # type: ignore[no-untyped-def]
    repo, monkeypatch
) -> None:
    pipeline, seen = await _build_stories(repo, monkeypatch)
    llm = FakeLLM({"stories_curate": "{}"})
    assert await pipeline.run_process(llm=staged(llm, "stories_curate")) >= 1
    assert llm.calls["stories_curate"] == 1


async def test_story_building_on_its_own_makes_no_call_through_a_staged_client(  # type: ignore[no-untyped-def]
    repo, monkeypatch
) -> None:
    from aidigest.llm.staged import StagedLLM

    pipeline, seen = await _build_stories(repo, monkeypatch)
    llm = FakeLLM({"": "{}"})
    monkeypatch.setattr(pipeline, "get_llm", lambda: llm)
    assert await pipeline.run_process() >= 1
    assert not isinstance(seen["llm"], StagedLLM) and seen["llm"] is llm
    assert llm.calls["stories_curate"] == 0 and llm.calls[""] == 1


def test_every_stage_names_its_model() -> None:
    from pathlib import Path

    import yaml

    from aidigest.llm import stages

    raw = yaml.safe_load(Path(stages._DEFAULT_PATH).read_text(encoding="utf-8"))
    assert raw and all(isinstance(cfg.get("model"), str) and cfg["model"] for cfg in raw.values())
    for name in ("item_extract", "event_assign", "rank_list", "story_write", "stories_curate"):
        assert stages.get_stage(name).model.startswith("gemini-4")

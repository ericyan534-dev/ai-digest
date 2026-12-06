"""The sources file: loading, validation, adapter building, and the item columns."""

from __future__ import annotations

from pathlib import Path
from typing import get_args

import pytest

from aidigest.db.repo import Repo
from aidigest.ingest import registry
from aidigest.ingest.config import (
    Kind,
    SourceConfigError,
    critical_sources,
    load_sources,
    source_by_name,
)
from aidigest.models import Family, Item
from aidigest.process._signals import is_aggregator_item


def _write(tmp_path: Path, text: str) -> str:
    path = tmp_path / "sources.yaml"
    path.write_text(text, encoding="utf-8")
    return str(path)


def test_shipped_file_lists_every_running_source() -> None:
    names = {s.name for s in load_sources()}
    assert {"hn", "arxiv", "openreview", "hf_papers", "smol.ai", "rss:openai"} <= names
    assert "reddit" not in names
    assert len([n for n in names if n.startswith("rss:")]) == 16
    assert source_by_name("openreview").enabled is False  # type: ignore[union-attr]
    assert source_by_name("nope") is None


def test_exactly_hn_and_arxiv_are_critical() -> None:
    assert critical_sources() == {"hn", "arxiv"}


def test_policy_defaults(tmp_path: Path) -> None:
    path = _write(tmp_path, "sources:\n  - {name: a, kind: hn, family: community}\n")
    spec = load_sources(path)[0]
    assert (spec.enabled, spec.critical, spec.aggregator, spec.public) == (True, False, False, True)
    assert (spec.authority, spec.max_quote_chars, spec.terms, spec.params) == (0.5, 280, "", {})


def test_unknown_kind_names_the_entry(tmp_path: Path) -> None:
    path = _write(tmp_path, "sources:\n  - {name: weird, kind: carrier-pigeon, family: meta}\n")
    with pytest.raises(SourceConfigError, match="weird"):
        load_sources(path)


def test_duplicate_name_names_the_entry(tmp_path: Path) -> None:
    path = _write(
        tmp_path,
        "sources:\n  - {name: dup, kind: hn, family: community}\n"
        "  - {name: dup, kind: arxiv, family: academia}\n",
    )
    with pytest.raises(SourceConfigError, match="dup"):
        load_sources(path)


def test_rss_without_url_names_the_entry(tmp_path: Path) -> None:
    path = _write(tmp_path, "sources:\n  - {name: rss:nourl, kind: rss, family: meta}\n")
    with pytest.raises(SourceConfigError, match="rss:nourl"):
        load_sources(path)


def test_all_adapters_skips_disabled_entries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = _write(
        tmp_path,
        "sources:\n  - {name: hn, kind: hn, family: community}\n"
        "  - {name: openreview, kind: openreview, family: academia, enabled: false}\n",
    )
    monkeypatch.setenv("AIDIGEST_SOURCES", path)
    registry.all_adapters.cache_clear()
    try:
        assert [a.name for a in registry.all_adapters()] == ["hn"]
    finally:
        registry.all_adapters.cache_clear()


def test_every_kind_has_an_adapter_builder() -> None:
    assert set(registry.KIND_BUILDERS) == set(get_args(Kind))


def test_archive_source_ships_disabled_and_private() -> None:
    spec = source_by_name("reddit:archive")
    assert spec is not None and not spec.enabled and not spec.public and spec.terms


def test_every_shipped_source_builds_an_adapter() -> None:
    for spec in load_sources():
        assert registry.build_adapter(spec).name


def test_unsupported_hf_trending_kind_names_the_entry(tmp_path: Path) -> None:
    path = _write(
        tmp_path,
        "sources:\n  - {name: hf:x, kind: hf_trending, family: industry, params: {kind: space}}\n",
    )
    with pytest.raises(SourceConfigError, match="hf:x"):
        registry.build_adapter(load_sources(path)[0])


def test_aggregator_flag_comes_from_the_config() -> None:
    def item(source: str) -> Item:
        return Item.create(
            source=source, family=Family.META, title="t", url="https://example.com/x"
        )

    assert is_aggregator_item(item("smol.ai"))
    assert not is_aggregator_item(item("rss:openai"))
    assert not is_aggregator_item(item("unknown-source"))


@pytest.mark.db
async def test_migration_adds_item_columns_and_tables(repo: Repo) -> None:
    async with repo.connection() as conn:
        cur = await conn.execute(
            "select column_name from information_schema.columns "
            "where table_name = 'items' and column_name = any(%s)",
            (["full_text", "full_text_status", "identity_keys", "links"],),
        )
        assert len(await cur.fetchall()) == 4
        cur = await conn.execute(
            "select to_regclass('public.item_metrics'), to_regclass('public.item_discussions')"
        )
        assert all(await cur.fetchone())  # type: ignore[misc]


def test_recap_title_marks_round_up_posts(tmp_path: Path) -> None:
    path = _write(
        tmp_path,
        "sources:\n"
        "  - name: rss:mixed\n    kind: rss\n    family: meta\n"
        "    recap_title: '^\\s*\\[Roundup\\]'\n    params: {url: https://example.com/feed}\n",
    )
    spec = load_sources(path)[0]
    assert spec.is_recap_title("[Roundup] Everything this week")
    assert spec.is_recap_title("  [roundup] lower case")
    assert not spec.is_recap_title("An interview about [Roundup]")
    plain = tmp_path / "plain"
    plain.mkdir()
    other = load_sources(_write(plain, "sources:\n  - {name: a, kind: hn, family: community}\n"))
    assert other[0].recap_title is None and not other[0].is_recap_title("[Roundup] x")


def test_invalid_recap_title_names_the_entry(tmp_path: Path) -> None:
    path = _write(
        tmp_path,
        "sources:\n  - name: rss:broken\n    kind: rss\n    family: meta\n"
        "    recap_title: '[unclosed'\n    params: {url: https://example.com/feed}\n",
    )
    with pytest.raises(SourceConfigError, match="rss:broken.*recap_title"):
        load_sources(path)


def test_ainews_arrives_through_latent_space() -> None:
    latent = source_by_name("rss:latent-space")
    assert latent is not None and latent.is_recap_title("[AINews] A quiet day")
    assert source_by_name("smol.ai").enabled is False  # type: ignore[union-attr]


def test_techmeme_is_a_discovery_source_not_an_aggregator() -> None:
    spec = source_by_name("rss:techmeme")
    assert spec is not None
    assert (spec.discovery, spec.aggregator, spec.authority) == (True, False, 0.8)


def test_a_source_cannot_be_both_aggregator_and_discovery(tmp_path: Path) -> None:
    path = _write(
        tmp_path,
        "sources:\n  - {name: rss:both, kind: rss, family: meta, aggregator: true, discovery: true,"
        " params: {url: u}}\n",
    )
    with pytest.raises(SourceConfigError, match="rss:both.*both aggregator and discovery"):
        load_sources(path)

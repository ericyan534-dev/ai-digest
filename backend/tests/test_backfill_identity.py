"""Backfilling identity keys for items stored before keys existed."""

from __future__ import annotations

import pytest

from aidigest.db.repo import Repo
from aidigest.ingest.enrich_store import backfill_identity_keys
from aidigest.ingest.identity import with_identity
from aidigest.models import Family, Item


def _item(n: int, url: str | None, raw_text: str = "", raw: dict | None = None) -> Item:
    return Item.create(
        source="arxiv", family=Family.ACADEMIA, title=f"paper {n}", url=url, raw_text=raw_text, raw=raw
    )


async def _store_without_keys(repo: Repo, items: list[Item]) -> None:
    await repo.upsert_items(items)  # as stored before keys existed: empty keys and links


async def _keys(repo: Repo) -> dict[str, list[str]]:
    async with repo.connection() as conn:
        cur = await conn.execute("select title, identity_keys from items")
        return {r[0]: r[1] for r in await cur.fetchall()}


@pytest.mark.db
async def test_items_without_keys_get_them_and_the_same_paper_now_links(repo: Repo) -> None:
    v1 = _item(1, "https://arxiv.org/abs/2611.40408v1", raw={"arxiv_id": "2611.40408v1"})
    v2 = _item(2, "https://arxiv.org/abs/2611.40408v2", raw_text="code: https://github.com/a/b")
    await _store_without_keys(repo, [v1, v2])
    assert await backfill_identity_keys(repo) == (2, 2)
    keys = await _keys(repo)
    assert set(keys["paper 1"]) & set(keys["paper 2"]) >= {"arxiv:2611.40408"}
    assert "link:gh:a/b" in keys["paper 2"]
    async with repo.connection() as conn:
        cur = await conn.execute("select links from items where title = 'paper 2'")
        assert (await cur.fetchone()) == (["https://github.com/a/b"],)


@pytest.mark.db
async def test_an_item_that_already_has_keys_is_untouched(repo: Repo) -> None:
    keyed = with_identity(_item(1, "https://arxiv.org/abs/2611.00001")).model_copy(
        update={"identity_keys": ["custom:key"]}
    )
    await repo.upsert_items([keyed, _item(2, "https://example.com/x")])
    assert await backfill_identity_keys(repo) == (1, 1)
    keys = await _keys(repo)
    assert keys["paper 1"] == ["custom:key"]
    assert keys["paper 2"] == ["url:example.com/x"]


@pytest.mark.db
async def test_dry_run_writes_nothing(repo: Repo) -> None:
    await _store_without_keys(repo, [_item(1, "https://example.com/a"), _item(2, "https://example.com/b")])
    assert await backfill_identity_keys(repo, dry_run=True) == (2, 2)
    assert set(map(tuple, (await _keys(repo)).values())) == {()}


@pytest.mark.db
async def test_rerun_is_a_no_op_and_keyless_items_do_not_loop(repo: Repo) -> None:
    await _store_without_keys(repo, [_item(1, "https://example.com/a"), _item(2, None)])
    assert await backfill_identity_keys(repo, batch=1) == (2, 1)
    # The item with nothing to derive stays keyless and is examined again, but changes nothing.
    assert await backfill_identity_keys(repo, batch=1) == (1, 0)


@pytest.mark.db
async def test_batches_cover_every_item(repo: Repo) -> None:
    await _store_without_keys(repo, [_item(n, f"https://example.com/{n}") for n in range(7)])
    assert await backfill_identity_keys(repo, batch=3) == (7, 7)
    assert all(v for v in (await _keys(repo)).values())


@pytest.mark.db
async def test_keys_written_since_selection_are_not_replaced(
    repo: Repo, monkeypatch: pytest.MonkeyPatch
) -> None:
    from aidigest.ingest import enrich_store

    item = _item(1, "https://example.com/a")
    await _store_without_keys(repo, [item])
    real = repo.get_items_by_ids

    async def keys_arrive_meanwhile(ids: list[str]) -> list[Item]:
        loaded = await real(ids)
        async with repo.connection() as conn:  # a live ingest writes between read and update
            await conn.execute("update items set identity_keys = array['written:meanwhile']")
        return loaded

    monkeypatch.setattr(repo, "get_items_by_ids", keys_arrive_meanwhile)
    await enrich_store.backfill_identity_keys(repo)
    assert (await _keys(repo))["paper 1"] == ["written:meanwhile"]

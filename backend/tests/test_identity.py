"""Canonical URLs, outbound links and identity keys."""

from __future__ import annotations

import pytest

from aidigest.db.repo import Repo
from aidigest.ingest.identity import (
    canonical_url,
    extract_links,
    identity_keys,
    with_identity,
)
from aidigest.models import Family, Item


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("HTTPS://WWW.Example.COM/Post/?utm_source=x&utm_medium=y", "https://example.com/Post"),
        ("https://example.com/a?ref=nl&id=7&fbclid=z", "https://example.com/a?id=7"),
        ("https://example.com/a#section", "https://example.com/a"),
        ("https://example.com/a/", "https://example.com/a"),
        ("https://example.com/a?gclid=1&mc_cid=2&mc_eid=3&ref_src=tw&source=x", "https://example.com/a"),
        ("https://example.com/a?s=1&t=2", "https://example.com/a?s=1&t=2"),
        ("https://x.com/user/status/1?s=20&t=abc", "https://x.com/user/status/1"),
        ("https://twitter.com/user/status/1?s=20", "https://twitter.com/user/status/1"),
        ("https://arxiv.org/pdf/2406.01234", "https://arxiv.org/abs/2406.01234"),
        ("https://arxiv.org/pdf/2406.01234v3.pdf", "https://arxiv.org/abs/2406.01234"),
        ("https://arxiv.org/abs/2406.01234v2", "https://arxiv.org/abs/2406.01234"),
        ("https://www.arxiv.org/abs/2406.01234", "https://arxiv.org/abs/2406.01234"),
        ("https://huggingface.co/papers/2406.01234", "https://arxiv.org/abs/2406.01234"),
        ("https://arxiv.org/abs/2406.01234/", "https://arxiv.org/abs/2406.01234"),
        ("https://example.com/a?b=2&a=1", "https://example.com/a?a=1&b=2"),
    ],
)
def test_canonical_url(raw: str, expected: str) -> None:
    assert canonical_url(raw) == expected


def _item(
    source: str, url: str | None, *, raw_text: str = "", raw: dict | None = None
) -> Item:
    return Item.create(
        source=source, family=Family.INDUSTRY, title="t", url=url, raw_text=raw_text, raw=raw
    )


def test_extract_links_markdown_and_bare_deduplicated() -> None:
    text = (
        "See [the post](https://www.example.com/a/?utm_source=x) and "
        "https://example.com/a. Also https://github.com/Foo/Bar, done."
    )
    assert extract_links(text) == ["https://example.com/a", "https://github.com/Foo/Bar"]


def test_extract_links_capped_at_forty() -> None:
    text = " ".join(f"https://example.com/{i}" for i in range(60))
    assert len(extract_links(text)) == 40


def test_same_story_from_two_sources_shares_a_url_key() -> None:
    a = _item("rss:openai", "https://www.example.com/news/launch/?utm_source=rss")
    b = _item("hn", "https://example.com/news/launch")
    assert set(identity_keys(a)) & set(identity_keys(b)) == {"url:example.com/news/launch"}


def test_hn_item_pointing_at_an_article_has_an_own_url_key_not_a_link_key() -> None:
    hn = _item("hn", "https://example.com/article", raw={"hn_id": "1"})
    keys = identity_keys(hn)
    assert "url:example.com/article" in keys
    assert not any(k.startswith("link:") for k in keys)


def test_lab_post_linking_to_a_model_card_yields_a_link_hf_key() -> None:
    post = _item(
        "rss:lab",
        "https://lab.example/blog/model",
        raw_text="Weights: [model card](https://huggingface.co/Acme/Model-7B/tree/main)",
    )
    assert "link:hf:acme/model-7b" in identity_keys(post)


def test_links_in_full_text_count_too() -> None:
    post = _item("rss:lab", "https://lab.example/p").model_copy(
        update={"full_text": "Code at https://github.com/Acme/Repo."}
    )
    assert "link:gh:acme/repo" in identity_keys(post)


def test_paper_item_yields_arxiv_key_even_from_a_versioned_id() -> None:
    paper = _item("arxiv", "https://arxiv.org/abs/2406.01234v2", raw={"arxiv_id": "2406.01234v2"})
    keys = identity_keys(paper)
    assert "arxiv:2406.01234" in keys
    assert "url:arxiv.org/abs/2406.01234" in keys


def test_hf_papers_and_arxiv_items_share_keys() -> None:
    hf = _item("hf_papers", "https://huggingface.co/papers/2406.01234", raw={"arxiv_id": "2406.01234"})
    ax = _item("arxiv", "https://arxiv.org/pdf/2406.01234v1", raw={"arxiv_id": "2406.01234v1"})
    assert {"arxiv:2406.01234", "url:arxiv.org/abs/2406.01234"} <= set(identity_keys(hf)) & set(identity_keys(ax))


def test_repository_url_yields_gh_key_lowercased() -> None:
    repo = _item("rss:x", "https://github.com/Acme/Repo/releases/tag/v1")
    assert "gh:acme/repo" in identity_keys(repo)


@pytest.mark.parametrize("path", ["papers/2406.01234", "blog/post", "spaces/a/b", "datasets/a/b", "docs/x"])
def test_hf_reserved_paths_yield_no_hf_key(path: str) -> None:
    keys = identity_keys(_item("rss:x", f"https://huggingface.co/{path}"))
    assert not any(k.startswith("hf:") for k in keys)


def test_doi_link_yields_doi_key() -> None:
    keys = identity_keys(_item("rss:x", "https://doi.org/10.1000/ABC.1"))
    assert "doi:10.1000/abc.1" in keys


def test_item_without_url_or_links_has_no_keys() -> None:
    assert identity_keys(_item("rss:x", None)) == []


def test_with_identity_fills_keys_and_links() -> None:
    post = _item("rss:lab", "https://lab.example/p", raw_text="see https://github.com/a/b")
    out = with_identity(post)
    assert out.links == ["https://github.com/a/b"]
    assert "link:gh:a/b" in out.identity_keys


def test_http_and_https_forms_share_a_url_key() -> None:
    a = identity_keys(_item("rss:x", "http://example.com/a"))
    b = identity_keys(_item("hn", "https://www.example.com/a/"))
    assert a == b == ["url:example.com/a"]


def test_query_order_does_not_change_the_key() -> None:
    a = identity_keys(_item("rss:x", "https://example.com/a?x=1&y=2"))
    b = identity_keys(_item("rss:x", "https://example.com/a?y=2&x=1"))
    assert a == b


@pytest.mark.parametrize(
    "path",
    ["collections/acme/best", "organizations/acme", "settings/tokens", "models/x", "join/y",
     "login/z", "acme"],
)
def test_hf_pages_that_are_not_models_yield_no_hf_key(path: str) -> None:
    keys = identity_keys(_item("rss:x", f"https://huggingface.co/{path}"))
    assert not any(k.startswith("hf:") for k in keys)


def test_malformed_url_in_text_is_skipped_not_fatal() -> None:
    assert extract_links("bad https://[redacted/path and good https://example.com/a") == [
        "https://example.com/a"
    ]
    with pytest.raises(ValueError):
        canonical_url("https://[redacted")


def test_malformed_item_url_gives_no_own_key_but_other_keys_survive() -> None:
    item = _item(
        "rss:x", "https://[bad", raw_text="https://github.com/a/b", raw={"arxiv_id": "2406.01234"}
    )
    out = with_identity(item)
    assert out.identity_keys == ["arxiv:2406.01234", "link:url:github.com/a/b", "link:gh:a/b"]


def test_arxiv_id_without_url_and_non_string_id() -> None:
    assert identity_keys(_item("arxiv", None, raw={"arxiv_id": "2406.01234v3"})) == ["arxiv:2406.01234"]
    assert identity_keys(_item("arxiv", None, raw={"arxiv_id": 2406})) == []


@pytest.mark.db
async def test_upsert_unions_keys_and_links_keeping_order(repo: Repo) -> None:
    first = with_identity(_item("rss:x", "https://example.com/p", raw_text="https://github.com/a/b"))
    await repo.upsert_items([first])
    later = first.model_copy(
        update={
            "identity_keys": ["arxiv:2406.01234", first.identity_keys[0]],
            "links": ["https://example.org/new"],
        }
    )
    await repo.upsert_items([later])
    [back] = await repo.get_items_by_ids([first.id])
    assert back.identity_keys == [*first.identity_keys, "arxiv:2406.01234"]
    assert back.links == [*first.links, "https://example.org/new"]


@pytest.mark.db
async def test_keys_links_and_full_text_round_trip(repo: Repo) -> None:
    item = with_identity(
        _item("rss:lab", "https://lab.example/p", raw_text="see https://github.com/a/b")
    ).model_copy(update={"full_text": "the whole article"})
    await repo.upsert_items([item])
    [back] = await repo.get_items_by_ids([item.id])
    assert back.identity_keys == item.identity_keys and back.links == item.links
    assert back.full_text == "the whole article"

    # Re-ingesting the bare feed item must not erase the stored text or its keys.
    bare = with_identity(_item("rss:lab", "https://lab.example/p", raw_text="see https://github.com/a/b"))
    await repo.upsert_items([bare.model_copy(update={"id": item.id})])
    [again] = await repo.get_items_by_ids([item.id])
    assert again.full_text == "the whole article"
    assert again.identity_keys == item.identity_keys

"""GitHub release feeds, with synthetic Atom."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest
from pytest_httpx import HTTPXMock

from aidigest.ingest._health import collecting
from aidigest.ingest.github_releases import GithubReleasesAdapter
from aidigest.models import Family

SINCE = datetime(2026, 12, 1, tzinfo=UTC)
retrying = pytest.mark.httpx_mock(
    assert_all_requests_were_expected=False,
    assert_all_responses_were_requested=False,
    can_send_already_matched_responses=True,
)


def _atom(repo: str, *entries: tuple[str, str, str]) -> str:
    body = "".join(
        f"""<entry><id>tag:github.com,2008:Repository/1/{tag}</id><updated>{updated}</updated>
        <link rel="alternate" type="text/html" href="https://github.com/{repo}/releases/tag/{tag}"/>
        <title>{title}</title><content type="html">&lt;p&gt;Fixes &amp;amp; speedups&lt;/p&gt;</content>
        <author><name>maintainer</name></author></entry>"""
        for tag, title, updated in entries
    )
    return f'<?xml version="1.0"?><feed xmlns="http://www.w3.org/2005/Atom"><title>Releases</title>{body}</feed>'


async def test_maps_releases_and_filters_by_since(httpx_mock: HTTPXMock) -> None:
    httpx_mock.add_response(
        url="https://github.com/acme/tool/releases.atom",
        text=_atom(
            "acme/tool",
            ("v2.0", "Version 2.0", "2026-12-04T10:00:00Z"),
            ("v1.0", "Version 1.0", "2026-06-01T10:00:00Z"),
        ),
    )
    [item] = await GithubReleasesAdapter(name="github:releases", repos=["acme/tool"]).fetch(SINCE)
    assert item.title == "acme/tool v2.0"
    assert item.url == "https://github.com/acme/tool/releases/tag/v2.0"
    assert item.family == Family.INDUSTRY and item.source == "github:releases"
    assert item.author == "maintainer" and "Fixes & speedups" in item.raw_text
    assert item.raw["repo"] == "acme/tool" and item.raw["tag"] == "v2.0"


async def test_several_repositories(httpx_mock: HTTPXMock) -> None:
    for repo in ("a/one", "b/two"):
        httpx_mock.add_response(
            url=f"https://github.com/{repo}/releases.atom",
            text=_atom(repo, ("v1", "One", "2026-12-04T10:00:00Z")),
        )
    items = await GithubReleasesAdapter(name="g", repos=["a/one", "b/two"]).fetch(SINCE)
    assert [i.title for i in items] == ["a/one v1", "b/two v1"]


async def test_html_error_page_gives_nothing_and_notes_an_error(httpx_mock: HTTPXMock) -> None:
    httpx_mock.add_response(
        url="https://github.com/acme/tool/releases.atom",
        text="<!DOCTYPE html><html><body>Rate limited<br></body>",
    )
    with collecting() as seen:
        assert await GithubReleasesAdapter(name="g", repos=["acme/tool"]).fetch(SINCE) == []
    assert seen.count >= 1


@retrying
async def test_one_missing_repository_does_not_stop_the_others(httpx_mock: HTTPXMock) -> None:
    httpx_mock.add_response(url="https://github.com/gone/repo/releases.atom", status_code=404)
    httpx_mock.add_response(
        url="https://github.com/ok/repo/releases.atom",
        text=_atom("ok/repo", ("v1", "One", "2026-12-04T10:00:00Z")),
    )
    with collecting() as seen:
        items = await GithubReleasesAdapter(name="g", repos=["gone/repo", "ok/repo"]).fetch(SINCE)
    assert [i.title for i in items] == ["ok/repo v1"]
    assert seen.http_status == 404

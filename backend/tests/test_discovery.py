"""Discovery feeds: entries become the articles they point at."""

from __future__ import annotations

from datetime import UTC, datetime

from pytest_httpx import HTTPXMock

from aidigest.ingest._health import collecting
from aidigest.ingest.identity import identity_keys
from aidigest.ingest.rss import RSSAdapter
from aidigest.models import Family, Item

SINCE = datetime(2026, 12, 1, tzinfo=UTC)
FEED = "https://www.techmeme.com/feed.xml"


def _entry(
    headline: str,
    publisher: str,
    article: str,
    *,
    image: bool = True,
    permalink: str = "https://www.techmeme.com/261205/p7#a261205p7",
    excerpt: str = "The company said on Friday it is reviewing shipments.",
) -> str:
    img = f'<A HREF="{article}"><IMG VSPACE="4" ALIGN="RIGHT" SRC="http://www.techmeme.com/i7.jpg"></A>\n' if image else ""
    description = (
        f"{img}<P><A HREF=\"{permalink}\" TITLE=\"Techmeme permalink\"><IMG WIDTH=11 SRC=\"http://www.techmeme.com/img/pml.png\"></A> "
        f'<A HREF="https://www.{publisher.lower().replace(" ", "")}.com/">{publisher}</A>:<BR>\n'
        f'<SPAN STYLE="font-size:1.3em;"><B><A HREF="{article}">{headline}</A></B></SPAN>'
        f"&nbsp; &mdash;&nbsp; {excerpt}</P>"
    )
    return (
        f"<item><title>{headline} ({publisher})</title><link>{permalink}</link>"
        f"<description><![CDATA[{description}]]></description>"
        f"<pubDate>Sat, 05 Dec 2026 17:55:00 -0500</pubDate><guid>{permalink}</guid></item>"
    )


def _feed(*entries: str) -> str:
    return f'<?xml version="1.0"?><rss version="2.0"><channel><title>Techmeme</title>{"".join(entries)}</channel></rss>'


def _adapter(*, discovery: bool = True) -> RSSAdapter:
    return RSSAdapter(name="rss:techmeme", url=FEED, family=Family.META, discovery=discovery)


async def test_the_entry_becomes_the_article_it_points_at(httpx_mock: HTTPXMock) -> None:
    article = "https://www.bloomberg.com/news/articles/2026-12-05/nvidia-taiwan?utm_source=tm"
    httpx_mock.add_response(
        url=FEED,
        text=_feed(_entry("Filing: Nvidia is reevaluating some Taiwan product shipments", "Bloomberg", article)),
    )
    [item] = await _adapter().fetch(SINCE)
    assert item.url == "https://bloomberg.com/news/articles/2026-12-05/nvidia-taiwan"
    assert item.title == "Filing: Nvidia is reevaluating some Taiwan product shipments"
    assert item.raw_text.startswith("Filing: Nvidia")  # no "Bloomberg :" prefix
    assert "reviewing shipments" in item.raw_text
    assert item.raw["via"] == "https://www.techmeme.com/261205/p7#a261205p7"
    assert item.raw["publisher"] == "Bloomberg"
    assert item.source == "rss:techmeme" and item.published_at == datetime(2026, 12, 5, 22, 55, tzinfo=UTC)


async def test_without_an_image_the_headline_link_is_still_chosen_over_the_publisher_home(
    httpx_mock: HTTPXMock,
) -> None:
    httpx_mock.add_response(
        url=FEED,
        text=_feed(_entry("Lab publishes its safety framework", "The Information", "https://www.theinformation.com/articles/safety", image=False)),
    )
    [item] = await _adapter().fetch(SINCE)
    assert item.url == "https://theinformation.com/articles/safety"
    assert item.raw["publisher"] == "The Information"


async def test_the_same_article_from_another_source_in_canonical_form_shares_id_and_keys(httpx_mock: HTTPXMock) -> None:
    article = "https://www.example.com/news/story"
    httpx_mock.add_response(url=FEED, text=_feed(_entry("Story", "Example", article)))
    [found] = await _adapter().fetch(SINCE)
    direct = Item.create(source="rss:other", family=Family.INDUSTRY, title="Story",
                         url="https://example.com/news/story", published_at=SINCE)
    assert found.id == direct.id
    assert set(identity_keys(found)) & set(identity_keys(direct)) == {"url:example.com/news/story"}


async def test_an_entry_with_no_external_link_keeps_its_own_permalink_and_is_noted(
    httpx_mock: HTTPXMock,
) -> None:
    only_internal = (
        "<item><title>Odd entry</title><link>https://www.techmeme.com/261205/p9#a261205p9</link>"
        '<description><![CDATA[<P><A HREF="https://www.techmeme.com/261205/p9">permalink</A> text</P>]]></description>'
        "<pubDate>Sat, 05 Dec 2026 17:55:00 -0500</pubDate></item>"
    )
    httpx_mock.add_response(url=FEED, text=_feed(only_internal))
    with collecting() as seen:
        [item] = await _adapter().fetch(SINCE)
    assert item.url == "https://www.techmeme.com/261205/p9#a261205p9"
    assert seen.count == 1 and "no article link" in (seen.error or "")


async def test_an_ordinary_feed_is_left_alone(httpx_mock: HTTPXMock) -> None:
    httpx_mock.add_response(
        url=FEED, text=_feed(_entry("Story", "Example", "https://www.example.com/news/story"))
    )
    [item] = await _adapter(discovery=False).fetch(SINCE)
    assert item.url == "https://www.techmeme.com/261205/p7#a261205p7"
    assert item.raw == {"feed": FEED}


def _entry_with_description(description: str, title: str = "Headline (Pub)") -> str:
    return (
        f"<item><title>{title}</title><link>https://www.techmeme.com/261205/p1#a261205p1</link>"
        f"<description><![CDATA[{description}]]></description>"
        "<pubDate>Sat, 05 Dec 2026 17:55:00 -0500</pubDate></item>"
    )


async def _one(httpx_mock: HTTPXMock, description: str, title: str = "Headline (Pub)") -> Item:
    httpx_mock.add_response(url=FEED, text=_feed(_entry_with_description(description, title)))
    [item] = await _adapter().fetch(SINCE)
    return item


async def test_html_entities_in_a_link_are_decoded_before_the_url_is_read(
    httpx_mock: HTTPXMock,
) -> None:
    item = await _one(
        httpx_mock,
        '<B><A HREF="https://www.bloomberg.com/news/a?id=1&amp;page=2&amp;utm_source=tm">H</A></B>',
    )
    assert item.url == "https://bloomberg.com/news/a?id=1&page=2"


async def test_an_uppercase_scheme_is_accepted(httpx_mock: HTTPXMock) -> None:
    item = await _one(httpx_mock, '<B><A HREF="HTTPS://WWW.Example.com/Story">H</A></B>')
    assert item.url == "https://example.com/Story"


async def test_a_headline_link_to_a_home_page_is_not_the_article(httpx_mock: HTTPXMock) -> None:
    item = await _one(
        httpx_mock,
        '<B><A HREF="https://www.example.com/">H</A></B> <A HREF="https://news.example.com/real/story">more</A>',
    )
    assert item.url == "https://news.example.com/real/story"


async def test_a_social_post_is_not_the_article(httpx_mock: HTTPXMock) -> None:
    item = await _one(
        httpx_mock,
        '<B><A HREF="https://x.com/sama/status/123">tweet</A></B> <A HREF="https://example.com/a/b">article</A>',
    )
    assert item.url == "https://example.com/a/b"


async def test_an_image_or_redirector_is_skipped_in_the_fallback(httpx_mock: HTTPXMock) -> None:
    item = await _one(
        httpx_mock,
        '<A HREF="https://cdn.example.net/pic.jpg">i</A> <A HREF="https://bit.ly/abc">r</A> '
        '<A HREF="https://example.com/news/the-article">a</A>',
    )
    assert item.url == "https://example.com/news/the-article"


async def test_without_a_publisher_link_or_title_suffix_the_text_and_title_stand(
    httpx_mock: HTTPXMock,
) -> None:
    item = await _one(
        httpx_mock,
        '<B><A HREF="https://example.com/news/a">Plain headline</A></B> &mdash; The excerpt &amp; more.',
        title="Plain headline",
    )
    assert item.title == "Plain headline"
    assert item.raw["publisher"] is None
    assert item.raw_text == "Plain headline \u2014 The excerpt & more."


async def test_two_entries_for_one_article_have_one_id(httpx_mock: HTTPXMock) -> None:
    article = "https://example.com/news/a"
    httpx_mock.add_response(
        url=FEED,
        text=_feed(_entry("Story", "Example", article), _entry("Story again", "Example", article)),
    )
    items = await _adapter().fetch(SINCE)
    assert len({i.id for i in items}) == 1

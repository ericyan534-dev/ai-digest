"""Telegram rendering: Markdown and chunked HTML."""

from __future__ import annotations

import html.parser
import re

from aidigest.issue.document import IssueSection, IssueStatus, Point
from aidigest.render import telegram
from tests.test_render_email import doc, full_doc, item, src


class _Balance(html.parser.HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.stack: list[str] = []
        self.ok = True

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        assert tag in {"b", "i", "a"}
        self.stack.append(tag)

    def handle_endtag(self, tag: str) -> None:
        if not self.stack or self.stack.pop() != tag:
            self.ok = False


def balanced(chunk: str) -> bool:
    parser = _Balance()
    parser.feed(chunk)
    return parser.ok and not parser.stack


def test_markdown_has_every_rank_and_links() -> None:
    d = full_doc()
    md = telegram.render_markdown(d, site_url="https://site.example/i/1")
    assert md.startswith("# A Headline")
    for rank in range(1, 8):
        assert f"{rank:02d} " in md
    assert md.count("](https://example.com/a)") == 7
    assert "**Top stories**" in md
    assert "Claim. A claim." in md
    assert "arXiv 2612.1 · efficient inference" in md
    assert "[Read on the web](https://site.example/i/1)" in md
    assert "Built from 40 events across 9 sources." in md


def test_markdown_escapes_and_omits_unsafe_links() -> None:
    d = doc(item(1, "lead", "A *star* [x]", sources=[]), [])
    md = telegram.render_markdown(d, site_url="javascript:x")
    assert r"A \*star\* \[x\]" in md and "](" not in md
    assert "Read on the web" not in md


def test_empty_issue_markdown() -> None:
    assert "Nothing met the bar today." in telegram.render_markdown(doc(None, [], headline=""))


def many_items(count: int, detail: str = "A fairly long supporting sentence here.") -> list:
    return [
        item(n, "top", f"Story {n} & <more>", points=[Point(label="Note", text=detail)])
        for n in range(2, count + 2)
    ]


def test_chunks_are_balanced_within_limit_and_complete_in_order() -> None:
    d = doc(
        item(1, "lead", "Lead", paragraphs=["Para."]),
        [IssueSection(key="top", heading="Top stories", items=many_items(60))],
    )
    chunks = telegram.render_html_chunks(d, limit=800)
    assert len(chunks) > 1
    for chunk in chunks:
        assert balanced(chunk)
        assert telegram.visible_length(chunk) <= 800
    joined = "\n".join(chunks)
    ranks = re.findall(r"<b>(\d\d)</b>", joined)
    assert ranks == [f"{n:02d}" for n in range(1, 62)]
    assert "&lt;more&gt;" in joined and "<more>" not in joined


def test_section_label_does_not_end_a_chunk() -> None:
    d = full_doc()
    for chunk in telegram.render_html_chunks(d, limit=300):
        assert not chunk.rstrip().endswith("</b>")


def test_single_long_item_is_cut_not_dropped() -> None:
    long_text = "First sentence ends here. " + "Another sentence goes on. " * 400
    d = doc(
        None,
        [
            IssueSection(
                key="top",
                heading="Top stories",
                items=[item(1, "top", "Big", points=[Point(label="L", text=long_text)])],
            )
        ],
    )
    chunks = telegram.render_html_chunks(d, limit=500)
    assert all(telegram.visible_length(c) <= 500 for c in chunks)
    body = "\n".join(chunks)
    assert "<b>01</b>" in body and "…</i>" in body
    assert re.search(r"[.!?]…</i>", body)
    assert all(balanced(c) for c in chunks)


def test_visible_length() -> None:
    assert telegram.visible_length(
        '<b>a &amp; b</b> <a href="http://x.y/?a=1&amp;b=2">c</a>'
    ) == len("a & b c")


def test_markdown_block_characters_are_escaped() -> None:
    top = item(
        2,
        "top",
        "Title",
        paragraphs=[
            "# not a heading\n- not a list\n1. not ordered\n2) nor this\n+ nor this\n===\n~~gone~~ a|b"
        ],
    )
    lead = item(
        1, "lead", "Lead", paragraphs=["# Heading?", "- item?", "1. one?"], caveat="# caveat"
    )
    paper = item(3, "paper", "P", meta="- meta", reason="# reason")
    d = doc(
        lead,
        [
            IssueSection(key="top", heading="Top", intro="1. intro", items=[top]),
            IssueSection(key="papers", heading="Papers", items=[paper]),
        ],
    )
    md = telegram.render_markdown(d)
    lines = md.splitlines()
    for line in lines:
        assert not re.match(r"\s*(#|[-+=]|\d+[.)])", line) or line.startswith("# A Headline")
    assert r"\# Heading?" in md and r"\- item?" in md and r"1\. one?" in md
    assert r"2\) nor this" in md and r"\+ nor this" in md and "\n\\===\n" in md
    assert r"\~\~gone\~\~ a\|b" in md
    assert r"1\. intro" in md and r"\- meta" in md and "\u00b7 # reason" in md
    status = telegram.render_markdown(doc(None, [], headline="- dash"))
    assert status.startswith(r"# \- dash")


def test_unsafe_url_is_plain_text_in_html_chunks() -> None:
    d = doc(
        item(1, "lead", "Lead", sources=[src("javascript:alert(1)")]),
        [IssueSection(key="top", heading="Top", items=[item(2, "top", "Two", sources=[])])],
    )
    body = "\n".join(telegram.render_html_chunks(d, site_url="javascript:x"))
    assert "<a " not in body and "javascript" not in body
    assert "Lead" in body and "Two" in body


def test_html_footer_update_and_details() -> None:
    update = item(2, "update", "Followed up")
    paper = item(3, "paper", "P", meta="arXiv 1", reason="why")
    d = doc(
        item(1, "lead", "Lead", caveat="Unverified."),
        [IssueSection(key="u", heading="Updates", items=[update, paper])],
    )
    body = "\n".join(telegram.render_html_chunks(d, site_url="https://s.example/1"))
    assert "Update: Followed up" in body
    assert "arXiv 1 · why" in body
    assert "Not yet verified. Unverified." in body
    assert '<a href="https://s.example/1">Read on the web</a>' in body


def test_oversized_headline_intro_and_status_are_capped() -> None:
    d = doc(
        None,
        [
            IssueSection(
                key="top", heading="Top", intro="Word. " * 2000, items=[item(1, "top", "One")]
            )
        ],
        headline="Long " * 2000,
        status=IssueStatus(sources_failed=["x" * 3000]),
    )
    chunks = telegram.render_html_chunks(d, limit=600)
    assert all(telegram.visible_length(c) <= 600 for c in chunks)
    assert all(balanced(c) for c in chunks)


def test_long_section_heading_is_capped() -> None:
    d = doc(
        None,
        [IssueSection(key="top", heading="Heading " * 1000, items=[item(1, "top", "One")])],
    )
    chunks = telegram.render_html_chunks(d, limit=600)
    assert all(telegram.visible_length(c) <= 600 for c in chunks)
    assert all(balanced(c) for c in chunks)


def test_reason_is_shown_for_lead_top_and_update_items_but_papers_keep_theirs() -> None:
    reason = 'Earlier: "Acme teases Orion", 1 December issue.'
    lead = item(1, "lead", "Lead", reason=reason, paragraphs=["A paragraph that is long enough."])
    top = item(2, "top", "Top", reason=reason, points=[Point(label="Claim", text="A claim.")])
    update = item(3, "update", "Followed up", reason=reason)
    paper = item(4, "paper", "Paper", meta="arXiv 1", reason="why for you")
    d = doc(
        lead,
        [
            IssueSection(key="top", heading="Top stories", items=[top]),
            IssueSection(key="updates", heading="Updates", items=[update, paper]),
        ],
    )
    md = telegram.render_markdown(d)
    assert md.count(reason) == 3 and "arXiv 1 \u00b7 why for you" in md
    html_text = "\n".join(telegram.render_html_chunks(d))
    assert html_text.count("Earlier: &quot;Acme teases Orion&quot;, 1 December issue.") == 3
    assert "arXiv 1 \u00b7 why for you" in html_text

"""The plain-text email."""

from __future__ import annotations

import re

from aidigest.issue.document import IssueSection
from aidigest.render import email, text
from tests.test_render_email import doc, full_doc, item


def test_text_lists_same_ranks_and_titles_in_order() -> None:
    d = full_doc()
    body = text.render_email_text(d)
    pairs = re.findall(r"^(\d\d)  (.+)$", body, flags=re.M)
    assert pairs == [
        ("01", "Lead title"),
        ("02", "Top story one"),
        ("03", "Top story two"),
        ("04", "Brief one"),
        ("05", "Paper one"),
        ("06", "Pulse one"),
        ("07", "Update: Followed up"),
    ]
    html = email.render_email_html(d)
    assert re.findall(r'valign="top"[^>]*>(\d\d)</td>', html) == [p[0] for p in pairs]


def test_text_layout() -> None:
    body = text.render_email_text(full_doc(), site_url="https://site.example/i/1")
    lines = body.splitlines()
    assert lines[0] == "A Headline"
    assert lines[1] == "Friday 4 December 2026  No. 159"
    assert "Top stories\n-----------" in body
    assert "    Claim. A claim." in body
    assert "    https://example.com/a" in body
    assert "Read on the web: https://site.example/i/1" in body
    assert body.rstrip().endswith("Built from 40 events across 9 sources.")


def test_text_drops_the_same_items_as_the_email() -> None:
    briefs = [item(n, "brief", f"Brief {n}") for n in range(2, 122)]
    big = doc(item(1, "lead", "Lead"), [IssueSection(key="other", heading="Also", items=briefs)])
    keep = email.fitted_item_count(big, max_bytes=15_000)
    assert keep < 121
    body = text.render_email_text(big, max_items=keep)
    shown = re.findall(r"^(\d\d+)  ", body, flags=re.M)
    assert len(shown) == keep
    assert f"{121 - keep} more in this issue" in body
    assert text.render_email_text(big, max_items=None).count("more in this issue") == 0


def test_text_empty_and_unsafe() -> None:
    body = text.render_email_text(doc(None, [], headline=""))
    assert body.startswith("AI Digest: quiet day")
    assert "Nothing met the bar today." in body
    bad = doc(item(1, "lead", "T", sources=[]))
    assert "javascript" not in text.render_email_text(bad, site_url="javascript:x")

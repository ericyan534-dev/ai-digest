"""The numbered HTML email."""

from __future__ import annotations

import re
from datetime import date

from aidigest.issue.document import (
    IssueDocument,
    IssueItem,
    IssueSection,
    IssueStatus,
    Point,
    SourceRef,
)
from aidigest.render import common, email, text

ACCENT = "#d4380d"
EMOJI = re.compile("[\U0001f000-\U0001faff☀-➿⬀-⯿️]")


def src(
    url: str = "https://example.com/a",
    domain: str = "example.com",
    role: str = "primary",
    title: str = "",
) -> SourceRef:
    return SourceRef(url=url, domain=domain, role=role, title=title)


def item(rank: int, kind: str, title: str, **kw: object) -> IssueItem:
    kw.setdefault("sources", [src()])
    return IssueItem.model_validate(
        {"rank": rank, "event_id": f"ev-{rank}", "kind": kind, "title": title, **kw}
    )


def doc(
    lead: IssueItem | None = None,
    sections: list[IssueSection] | None = None,
    headline: str = "A Headline",
    **kw: object,
) -> IssueDocument:
    base: dict[str, object] = {
        "schema": "aidigest.issue/2",
        "id": "daily-2026-12-04",
        "kind": "daily",
        "date": date(2026, 12, 4),
        "timezone": "UTC",
        "published_at": None,
        "headline": headline,
        "preheader": "Pre header text",
        "tier": "notable",
        "quiet": False,
        "number": 159,
        "lead": lead,
        "sections": sections or [],
        "status": IssueStatus(events_considered=40, sources_used=9),
    }
    base.update(kw)
    return IssueDocument.model_validate(base)


def full_doc() -> IssueDocument:
    lead = item(
        1,
        "lead",
        "Lead title",
        paragraphs=["First lead paragraph.", "Second lead paragraph."],
        caveat="Only vendor benchmarks exist.",
        sources=[
            src(role="primary"),
            src("https://example.com/card", "huggingface.co", "primary", "Model card"),
            src("https://example.com/d", "news.ycombinator.com", "discussion"),
        ],
        meta="979 points",
    )
    top = [
        item(2, "top", "Top story one", points=[Point(label="Claim", text="A claim.")]),
        item(3, "top", "Top story two", points=[Point(label="Released.", text="Weights.")]),
    ]
    brief = [item(4, "brief", "Brief one", sources=[src(domain="brief.example")])]
    papers = [item(5, "paper", "Paper one", meta="arXiv 2612.1", reason="efficient inference")]
    pulse = [
        item(
            6,
            "pulse",
            "Pulse one",
            meta="583 points",
            points=[Point(label="c", text="Quoted words.")],
        )
    ]
    updates = [item(7, "update", "Followed up")]
    return doc(
        lead,
        [
            IssueSection(key="top", heading="Top stories", items=top),
            IssueSection(key="other", heading="Also", items=brief),
            IssueSection(key="papers", heading="Papers for you", intro="A trend.", items=papers),
            IssueSection(key="community", heading="Community", items=pulse),
            IssueSection(key="updates", heading="Updates", items=updates),
        ],
    )


def number_cells(html: str) -> list[str]:
    return re.findall(r'<td class="n" width="48" valign="top"[^>]*>(\d+)</td>', html)


def test_each_rank_appears_once_in_the_number_column() -> None:
    html = email.render_email_html(full_doc())
    assert number_cells(html) == [f"{n:02d}" for n in range(1, 8)]


def test_only_the_three_sizes_are_declared() -> None:
    html = email.render_email_html(full_doc(), feedback_base="https://f.example/fb")
    sizes = set(re.findall(r"font-size:(\d+)px", html))
    assert sizes == {"26", "16", "13", "23"}
    assert "Helvetica Neue" in html
    assert set(re.findall(r"font-family:([^;\"]+)", html)) == {email.SANS}


def test_accent_only_on_ranks_and_issue_number() -> None:
    html = email.render_email_html(full_doc())
    for match in re.finditer(re.escape(ACCENT), html):
        before = html[: match.start()]
        tag_start = before.rfind("<")
        tag = html[tag_start : html.find(">", match.start()) + 1]
        text_after = html[html.find(">", match.start()) + 1 :][:20]
        in_rank_cell = tag.startswith('<td class="n"')
        in_span = tag.startswith("<span") and (
            re.match(r"\d\d</span>", text_after) or text_after.startswith("No.")
        )
        assert in_rank_cell or in_span, tag


def test_design_values_are_present() -> None:
    html = email.render_email_html(full_doc())
    assert "max-width:600px" in html
    assert "background:#ffffff" in html
    assert "border-top:1px solid #111111" in html
    assert "text-decoration-color:#b5b5b5" in html
    assert ".n{width:38px!important}" in html
    assert "text-transform" not in html and "letter-spacing:0." not in html
    assert "border-radius" not in html and "<img" not in html and "<button" not in html


def test_no_emoji() -> None:
    assert not EMOJI.search(email.render_email_html(full_doc(), site_url="https://x.example"))


def test_strings_are_escaped_and_unsafe_urls_dropped() -> None:
    bad = item(
        1,
        "lead",
        "<script>alert(1)</script>",
        paragraphs=['<b onclick="x">hi</b>'],
        sources=[src("javascript:alert(1)")],
    )
    html = email.render_email_html(doc(bad, headline="<i>H</i>"), site_url="javascript:void(0)")
    assert "<script>" not in html and "&lt;script&gt;" in html
    assert "javascript:" not in html
    assert "<i>" not in html
    headline = email.render_email_html(doc(None, [], headline="<i>H</i>"))
    assert "&lt;i&gt;H&lt;/i&gt;" in headline and "<i>" not in headline
    assert "Read on the web" not in html


def test_quiet_issue_without_lead_has_headline_and_no_lead_block() -> None:
    brief = item(1, "brief", "Small thing")
    html = email.render_email_html(
        doc(
            None,
            [IssueSection(key="other", heading="Also", items=[brief])],
            headline="Quiet day",
            quiet=True,
        )
    )
    assert "Quiet day" in html
    assert 'class="lead"' not in html.split("</style>")[1]
    assert number_cells(html) == ["01"]


def test_empty_issue() -> None:
    html = email.render_email_html(doc(None, [], headline=""))
    assert "Nothing met the bar today." in html
    assert "AI Digest" in html and "Built from 40 events across 9 sources." in html
    assert number_cells(html) == []


def test_oversized_issue_is_trimmed_and_keeps_footer() -> None:
    briefs = [item(n, "brief", f"Brief item number {n}") for n in range(2, 202)]
    big = doc(
        item(1, "lead", "Lead"),
        [IssueSection(key="other", heading="Also", items=briefs)],
    )
    html = email.render_email_html(big, max_bytes=20_000)
    assert len(html.encode()) <= 20_000
    m = re.search(r"(\d+) more in this issue", html)
    assert m
    kept = len(number_cells(html)) - 1
    assert kept + int(m.group(1)) == 200
    assert "Built from 40 events" in html
    assert "Brief item number 2<" in html and "Brief item number 201<" not in html


def test_untrimmed_has_no_more_line() -> None:
    assert "more in this issue" not in email.render_email_html(full_doc())


def test_feedback_and_footer_links() -> None:
    html = email.render_email_html(
        full_doc(),
        site_url="https://site.example/i/1",
        feedback_base="https://f.example/fb",
        unsubscribe_url="https://f.example/u",
    )
    assert "More like this" in html and "Less" in html
    assert "Was this issue useful?" in html
    assert "Read on the web" in html and "Unsubscribe" in html
    bare = email.render_email_html(full_doc())
    assert "More like this" not in bare and "Was this issue useful?" not in bare
    assert "Unsubscribe" not in bare


def test_lead_details() -> None:
    html = email.render_email_html(full_doc())
    assert "<b>Not yet verified.</b> Only vendor benchmarks exist." in html
    for label in ("Announcement", "Model card", "979 points"):
        assert label in html
    assert "Friday 4 December 2026" in html and "No.&nbsp;159" in html
    assert "<b>Update:</b>" in html
    assert "<b>Claim.</b>" in html


def test_deterministic() -> None:
    assert email.render_email_html(full_doc()) == email.render_email_html(full_doc())


def test_common_helpers() -> None:
    assert common.subject(doc(None, [], headline="")) == "AI Digest: quiet day"
    assert common.subject(full_doc()) == "A Headline"
    assert common.rank_label(3) == "03"
    assert common.safe_url("ftp://x.example/a") is None
    assert common.safe_url("https://x.example/a") == "https://x.example/a"
    assert common.safe_url("//x.example") is None
    assert common.contents_line(full_doc()) == [
        ("01", "Lead title"),
        ("02", "Top story one"),
        ("03", "Top story two"),
        ("05", "1 paper for you"),
    ]


def lead_with(*sources: SourceRef, meta: str = "") -> IssueDocument:
    return doc(item(1, "lead", "L", sources=list(sources), meta=meta))


def test_lead_links_are_labelled_by_role_and_url() -> None:
    d = lead_with(
        SourceRef(url="https://openai.com/a", domain="openai.com", role="primary"),
        SourceRef(url="https://openai.com/b", domain="openai.com", role="primary"),
        SourceRef(
            url="https://huggingface.co/acme/model-1", domain="huggingface.co", role="primary"
        ),
        SourceRef(url="https://arxiv.org/abs/1", domain="arxiv.org", role="primary"),
        SourceRef(
            url="https://github.com/o/r/releases/tag/v1", domain="github.com", role="primary"
        ),
        SourceRef(url="https://github.com/o/r", domain="github.com", role="report", title="Code"),
        SourceRef(url="https://blog.example/x", domain="blog.example", role="report"),
        SourceRef(url="https://news.example/d", domain="news.example", role="discussion"),
        SourceRef(url="https://other.example/d", domain="other.example", role="discussion"),
        SourceRef(url="https://r.example/1", domain="r.example", role="reaction"),
        meta="979 points, 240 comments on Hacker News",
    )
    html = email.render_email_html(d)
    labels = re.findall(r'text-underline-offset:2px;">([^<]+)</a>', html)
    assert labels == [
        "Announcement",
        "Model card",
        "Paper",
        "Release notes",
        "Code",
        "blog.example",
        "Discussion, 979 points",
        "Discussion",
        "r.example",
    ]
    body = text.render_email_text(d)
    assert "    Announcement: https://openai.com/a" in body
    assert "    Discussion, 979 points: https://news.example/d" in body
    assert "    Discussion: https://other.example/d" in body
    assert body.count("https://openai.com/b") == 0


def test_hugging_face_non_model_paths_are_announcements() -> None:
    d = lead_with(
        SourceRef(url="https://huggingface.co/blog/x", domain="huggingface.co", role="primary")
    )
    assert ">Announcement</a>" in email.render_email_html(d)


def test_discussion_without_meta_and_unsafe_url() -> None:
    d = lead_with(SourceRef(url="javascript:x", domain="news.example", role="discussion"))
    html = email.render_email_html(d)
    assert (
        "javascript:" not in html
        and "<a href" not in html.split("</style>")[1].split("Built from")[0]
    )
    assert "Discussion" in html


def test_failed_sources_are_named_plainly() -> None:
    d = doc(
        None,
        [],
        status=IssueStatus(
            events_considered=1,
            sources_used=2,
            sources_failed=["rss:venturebeat-ai", "hn", "arxiv", "hf_papers"],
            degraded=["rerank"],
        ),
    )
    html = email.render_email_html(d)
    assert "Unavailable today: venturebeat ai, Hacker News, arXiv, Hugging Face Papers." in html
    assert "rss:" not in html and "Reduced: rerank." in html


def test_feedback_urls_keep_existing_query_and_fragment() -> None:
    d = full_doc()
    html = email.render_email_html(d, feedback_base="https://f.example/fb?token=a%20b#frag")
    assert 'href="https://f.example/fb?token=a%20b&amp;event=ev-2&amp;signal=more#frag"' in html
    assert (
        'href="https://f.example/fb?token=a%20b&amp;issue=daily-2026-12-04&amp;useful=yes#frag"'
        in html
    )
    plain = email.render_email_html(d, feedback_base="https://f.example/fb")
    assert 'href="https://f.example/fb?event=ev-2&amp;signal=less"' in plain
    assert email._feedback_url("ftp://f.example/x", a="b") is None


def test_fixed_content_over_budget_drops_every_brief_without_failing() -> None:
    lead = item(1, "lead", "Lead", paragraphs=["word " * 400])
    briefs = [item(n, "brief", f"Brief {n}") for n in range(2, 12)]
    d = doc(lead, [IssueSection(key="other", heading="Also", items=briefs)])
    html = email.render_email_html(d, max_bytes=1_000)
    assert number_cells(html) == ["01"]
    assert "10 more in this issue" in html and "Built from 40 events" in html
    assert email.fitted_item_count(d, max_bytes=1_000) == 1


def test_trim_keeps_as_many_briefs_as_fit() -> None:
    briefs = [item(n, "brief", f"Brief {n}") for n in range(2, 62)]
    d = doc(item(1, "lead", "Lead"), [IssueSection(key="other", heading="Also", items=briefs)])
    limit = 12_000
    keep = email.fitted_item_count(d, max_bytes=limit)
    assert len(email.render_email_html(d, max_bytes=limit).encode()) <= limit
    one_more = email._render(d, None, None, None, keep + 1)
    assert len(one_more.encode()) > limit


def test_non_lead_caveat_label_matches_in_both_versions() -> None:
    top = item(2, "top", "T", caveat="Vendor numbers only.")
    d = doc(item(1, "lead", "L"), [IssueSection(key="top", heading="Top stories", items=[top])])
    assert "<b>Caveat.</b> Vendor numbers only." in email.render_email_html(d)
    assert "    Caveat. Vendor numbers only." in text.render_email_text(d)


def test_title_link_uses_the_first_source_only() -> None:
    d = doc(
        item(
            1,
            "lead",
            "Lead",
            sources=[src("javascript:x"), src("https://later.example/a", "later.example")],
        )
    )
    assert "later.example" not in email.render_email_html(d)


def test_reason_is_shown_for_lead_top_and_update_items() -> None:
    reason = 'Earlier: "Acme teases Orion", 1 December issue.'
    lead = item(1, "lead", "Lead", reason=reason, paragraphs=["A paragraph."])
    top = item(2, "top", "Top", reason=reason, points=[Point(label="Claim", text="A claim.")])
    update = item(3, "update", "Followed up", reason=reason)
    d = doc(
        lead,
        [
            IssueSection(key="top", heading="Top stories", items=[top]),
            IssueSection(key="updates", heading="Updates", items=[update]),
        ],
    )
    html = email.render_email_html(d)
    assert html.count("Earlier: &quot;Acme teases Orion&quot;, 1 December issue.") == 3
    assert "font-size:13px;line-height:1.5;color:#666666;margin:" in html
    body = text.render_email_text(d)
    assert body.count(reason) == 3

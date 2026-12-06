"""Mapping an issue document to the stored `DailyDigest` shape."""

from __future__ import annotations

from datetime import UTC, datetime

from aidigest.issue import legacy
from aidigest.issue.document import IssueSection, Point
from aidigest.models import DailyDigest, Family, ImportanceTier
from tests.test_render_email import doc, full_doc, item, src

CREATED = datetime(2026, 12, 5, 15, 0, tzinfo=UTC)


def test_a_full_issue_maps_to_sections_of_stories() -> None:
    d = full_doc()
    digest = legacy.to_daily_digest(d, created_at=CREATED)
    assert isinstance(digest, DailyDigest)
    assert digest.id == "daily-2026-12-04" and digest.date == "2026-12-04"
    assert digest.overall_tier is ImportanceTier.NOTABLE and digest.quiet_day is False
    assert [s.heading for s in digest.sections] == [
        "Lead story", "Top stories", "Also", "Papers for you", "Community", "Updates",
    ]  # fmt: skip
    lead = digest.sections[0].summaries[0]
    assert lead.title == "Lead title" and lead.takeaway.startswith("First lead paragraph.")
    assert "Not yet verified. Only vendor benchmarks exist." in lead.takeaway
    assert lead.links == [
        "https://example.com/a",
        "https://example.com/card",
        "https://example.com/d",
    ]
    top = digest.sections[1].summaries[0]
    assert top.tier is ImportanceTier.NOTABLE and top.takeaway == "Claim. A claim."
    assert digest.sections[2].summaries[0].tier is ImportanceTier.MINOR
    paper = digest.sections[3]
    assert paper.family is Family.ACADEMIA and paper.intro == "A trend."
    assert "arXiv 2612.1" in paper.summaries[0].takeaway
    assert digest.sections[4].family is Family.COMMUNITY
    assert digest.story_ids == [f"ev-{n}" for n in range(1, 8)]
    assert digest.tldr == "A Headline. Top story one; Top story two."
    assert digest.created_at == CREATED and digest.model == d.model
    again = DailyDigest.model_validate(digest.model_dump(mode="json"))
    assert again == digest


def test_a_quiet_issue_without_a_lead() -> None:
    brief = item(1, "brief", "Small thing", sources=[src("javascript:x"), src()])
    d = doc(
        None,
        [IssueSection(key="other", heading="Also", items=[brief])],
        headline="Quiet day: Small thing",
        tier="quiet",
        quiet=True,
    )
    digest = legacy.to_daily_digest(d)
    assert digest.quiet_day is True and digest.overall_tier is ImportanceTier.QUIET_DAY
    assert [s.heading for s in digest.sections] == ["Also"]
    assert digest.sections[0].summaries[0].links == ["https://example.com/a"]  # unsafe link dropped
    assert digest.tldr == "Quiet day: Small thing."
    assert digest.story_ids == ["ev-1"]


def test_an_empty_issue() -> None:
    digest = legacy.to_daily_digest(doc(None, [], headline=""))
    assert digest.sections == [] and digest.story_ids == []
    assert digest.tldr == "Quiet day."
    DailyDigest.model_validate(digest.model_dump(mode="json"))


def test_a_breakthrough_lead_is_a_breakthrough_story() -> None:
    d = doc(
        item(1, "lead", "Big", points=[Point(label="Claim", text="Something large happened.")]),
        tier="breakthrough",
    )
    digest = legacy.to_daily_digest(d)
    assert digest.sections[0].summaries[0].tier is ImportanceTier.BREAKTHROUGH
    assert digest.overall_tier is ImportanceTier.BREAKTHROUGH


def test_quiet_day_follows_the_issue_tier_never_failed_stages_or_sources() -> None:
    from aidigest.issue.document import IssueStatus

    rough = IssueStatus(
        events_considered=0,
        sources_used=1,
        sources_failed=["hn", "rss:a", "rss:b"],
        degraded=["rank_list", "checklist", "facts_backlog:900", "papers_degraded"],
    )
    noisy = doc(item(1, "lead", "Lead"), tier="notable", quiet=False, status=rough)
    digest = legacy.to_daily_digest(noisy)
    assert digest.quiet_day is False and digest.overall_tier is ImportanceTier.NOTABLE
    quiet = doc(None, [], tier="quiet", quiet=True, status=IssueStatus())
    assert legacy.to_daily_digest(quiet).quiet_day is True


def test_each_story_links_only_to_its_own_sources() -> None:
    first = item(1, "top", "First", sources=[src("https://one.example/a", "one.example")])
    second = item(2, "top", "Second", sources=[src("https://two.example/b", "two.example")])
    d = doc(None, [IssueSection(key="top", heading="Top stories", items=[first, second])])
    summaries = legacy.to_daily_digest(d).sections[0].summaries
    assert [s.links for s in summaries] == [["https://one.example/a"], ["https://two.example/b"]]

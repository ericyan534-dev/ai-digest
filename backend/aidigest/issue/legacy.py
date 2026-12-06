"""Map an issue document to the stored `DailyDigest` shape the website and the weekly read."""

from __future__ import annotations

from datetime import datetime

from aidigest.issue.document import IssueDocument, IssueItem, all_items
from aidigest.models import (
    DailyDigest,
    DigestSection,
    Family,
    ImportanceTier,
    StorySummary,
)
from aidigest.render import common

TOP_TITLES_IN_TLDR = 3
_TIERS = {
    "breakthrough": ImportanceTier.BREAKTHROUGH,
    "notable": ImportanceTier.NOTABLE,
    "quiet": ImportanceTier.QUIET_DAY,
}
_RESEARCH = {"research"}


def _family(section_key: str, topic: str) -> Family:
    if section_key == "community":
        return Family.COMMUNITY
    if section_key == "papers" or topic in _RESEARCH:
        return Family.ACADEMIA
    return Family.INDUSTRY


def _links(item: IssueItem) -> list[str]:
    urls = (common.safe_url(source.url) for source in item.sources)
    return list(dict.fromkeys(url for url in urls if url))


def _takeaway(item: IssueItem) -> str:
    """The item's text in a few sentences: paragraphs, points, or the paper's reason."""
    parts = list(item.paragraphs)
    for point in item.points:
        label = point.label.strip()
        label = f"{label}." if label and label[-1] not in ".:!?" else label
        parts.append(f"{label} {point.text}".strip())
    if item.caveat:
        parts.append(f"Not yet verified. {item.caveat}" if item.kind == "lead" else item.caveat)
    if item.kind == "paper":
        parts += [part for part in (item.meta, item.reason) if part]
    if item.kind == "pulse" and item.meta:
        parts.append(item.meta)
    return " ".join(parts)


def _summary(item: IssueItem, family: Family, tier: ImportanceTier) -> StorySummary:
    return StorySummary(
        story_id=item.event_id,
        title=item.title,
        family=family,
        tier=tier,
        takeaway=_takeaway(item),
        why_it_matters=item.reason if item.kind in ("lead", "top", "update") else "",
        links=_links(item),
        tags=[item.topic] if item.topic else [],
        score=round(1 / max(item.rank, 1), 4),
    )


def tldr(doc: IssueDocument) -> str:
    """The headline, then the titles of the top stories."""
    headline = doc.headline.strip() or "Quiet day"
    titles = [
        item.title
        for section in doc.sections
        if section.key == "top"
        for item in sorted(section.items, key=lambda i: i.rank)
        if item.kind == "top"
    ][:TOP_TITLES_IN_TLDR]
    return f"{headline}. {'; '.join(titles)}." if titles else f"{headline}."


def to_daily_digest(doc: IssueDocument, *, created_at: datetime | None = None) -> DailyDigest:
    """The issue as a `DailyDigest`: the lead and each section become sections of stories.

    The lead and top stories are notable (the lead breakthrough on a breakthrough day),
    everything else minor. Sections keep the issue's order and headings.
    """
    day_tier = _TIERS[doc.tier]
    sections: list[DigestSection] = []
    if doc.lead is not None:
        lead_tier = (
            ImportanceTier.BREAKTHROUGH
            if day_tier is ImportanceTier.BREAKTHROUGH
            else ImportanceTier.NOTABLE
        )
        family = _family("top", doc.lead.topic)
        sections.append(
            DigestSection(
                family=family,
                heading="Lead story",
                summaries=[_summary(doc.lead, family, lead_tier)],
            )
        )
    for section in doc.sections:
        summaries = [
            _summary(
                item,
                _family(section.key, item.topic),
                ImportanceTier.NOTABLE if item.kind == "top" else ImportanceTier.MINOR,
            )
            for item in sorted(section.items, key=lambda i: i.rank)
        ]
        families = {s.family for s in summaries}
        family = next(iter(families)) if len(families) == 1 else _family(section.key, "")
        sections.append(
            DigestSection(
                family=family, heading=section.heading, intro=section.intro, summaries=summaries
            )
        )
    digest = DailyDigest(
        id=doc.id,
        date=doc.date.isoformat(),
        tldr=tldr(doc),
        overall_tier=day_tier,
        quiet_day=doc.quiet,
        sections=sections,
        story_ids=[item.event_id for item in all_items(doc)],
        model=doc.model,
        cost_usd=doc.cost_usd,
        **({"created_at": created_at} if created_at else {}),
    )
    return DailyDigest.model_validate(digest.model_dump(mode="json"))

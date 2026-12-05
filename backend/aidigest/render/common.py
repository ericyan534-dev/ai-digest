"""Helpers shared by every renderer."""

from __future__ import annotations

from datetime import date as date_type
from urllib.parse import urlsplit

from aidigest.issue.document import (
    IssueDocument,
    IssueItem,
    IssueSection,
    SourceRef,
    all_items,
)

_WEEKDAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")
_MONTHS = (
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
)  # fmt: skip
_SHORT_TITLE_CHARS = 40


def subject(doc: IssueDocument) -> str:
    """The email subject: the headline, or a fixed line for a day with none."""
    return doc.headline.strip() or "AI Digest: quiet day"


def safe_url(url: str) -> str | None:
    """The URL when it is an absolute http(s) link without control characters, else None."""
    candidate = url.strip()
    if not candidate or any(ord(ch) < 32 or ord(ch) == 127 for ch in candidate):
        return None
    try:
        parts = urlsplit(candidate)
    except ValueError:
        return None
    if parts.scheme.lower() not in ("http", "https") or not parts.netloc:
        return None
    return candidate


def rank_label(rank: int) -> str:
    return f"{rank:02d}"


def long_date(day: date_type) -> str:
    """`Friday 4 December 2026`, independent of the process locale."""
    return f"{_WEEKDAYS[day.weekday()]} {day.day} {_MONTHS[day.month - 1]} {day.year}"


def short_title(title: str) -> str:
    text = " ".join(title.split())
    if len(text) <= _SHORT_TITLE_CHARS:
        return text
    cut = text[:_SHORT_TITLE_CHARS].rsplit(" ", 1)[0].rstrip(" ,;:.-")
    return f"{cut}…"


def contents_line(doc: IssueDocument) -> list[tuple[str, str]]:
    """Rank label and short title for the lead and each top story, then the papers entry."""
    entries: list[tuple[str, str]] = []
    if doc.lead is not None:
        entries.append((rank_label(doc.lead.rank), short_title(doc.lead.title)))
    for section in doc.sections:
        for item in section.items:
            if item.kind in ("lead", "top"):
                entries.append((rank_label(item.rank), short_title(item.title)))
    papers = sorted(
        (item for section in doc.sections for item in section.items if item.kind == "paper"),
        key=lambda item: item.rank,
    )
    if papers:
        noun = "paper" if len(papers) == 1 else "papers"
        entries.append((rank_label(papers[0].rank), f"{len(papers)} {noun} for you"))
    return entries


_SOURCE_NAMES = {"hn": "Hacker News", "arxiv": "arXiv", "hf_papers": "Hugging Face Papers"}
_TITLE_LABELS = ("Model card", "Paper", "Code", "Demo")


def plain_source_name(name: str) -> str:
    """A reader-facing source name: no `kind:` prefix, hyphens as spaces, known names spelled out."""
    bare = name.split(":", 1)[1] if ":" in name else name
    if bare in _SOURCE_NAMES:
        return _SOURCE_NAMES[bare]
    return bare.replace("-", " ")


_HF_RESERVED = {
    "papers", "blog", "docs", "spaces", "datasets", "models", "collections", "posts",
    "organizations", "learn", "tasks", "pricing", "enterprise",
}  # fmt: skip


def _is_model_page(domain: str, path: str) -> bool:
    segments = [seg for seg in path.split("/") if seg]
    return (
        domain == "huggingface.co"
        and len(segments) == 2
        and segments[0].lower() not in _HF_RESERVED
    )


def source_label(item: IssueItem, source: SourceRef, *, first_discussion: bool = True) -> str:
    """The link label for one of an item's sources, from its title, role and URL."""
    title = source.title.strip()
    if title in _TITLE_LABELS:
        return title
    if source.role == "discussion":
        lead_in = item.meta.split(",", 1)[0].strip() if first_discussion else ""
        return f"Discussion, {lead_in}" if lead_in else "Discussion"
    if source.role == "primary":
        domain = source.domain.lower().removeprefix("www.")
        path = urlsplit(source.url).path
        if domain == "arxiv.org":
            return "Paper"
        if domain == "github.com" and "/releases" in path:
            return "Release notes"
        if _is_model_page(domain, path):
            return "Model card"
        return "Announcement"
    return source.domain


def source_links(item: IssueItem) -> list[tuple[str, str | None]]:
    """(label, safe URL or None) per source; a repeated label keeps its first link only.

    Only the first discussion source takes the item's `meta` text.
    """
    seen: set[str] = set()
    links: list[tuple[str, str | None]] = []
    discussion_seen = False
    for source in item.sources:
        label = source_label(item, source, first_discussion=not discussion_seen)
        if source.role == "discussion":
            discussion_seen = True
        if label in seen:
            continue
        seen.add(label)
        links.append((label, safe_url(source.url)))
    return links


def status_sentence(doc: IssueDocument) -> str:
    status = doc.status
    parts = [f"Built from {status.events_considered} events across {status.sources_used} sources."]
    if status.sources_failed:
        parts.append(
            f"Unavailable today: {', '.join(plain_source_name(n) for n in status.sources_failed)}."
        )
    if status.degraded:
        parts.append(f"Reduced: {', '.join(status.degraded)}.")
    return " ".join(parts)


def first_domain(item: IssueItem) -> str:
    return item.sources[0].domain if item.sources else ""


def first_link(item: IssueItem) -> str | None:
    """The safe URL of the item's first source, or None (the title then renders as text)."""
    return safe_url(item.sources[0].url) if item.sources else None


def trim_briefs(doc: IssueDocument, keep: int | None) -> tuple[IssueDocument, int]:
    """Keep at most `keep` items by dropping brief items from the end.

    Only briefs are ever dropped, last rank first. Returns the trimmed document and the
    number of items dropped.
    """
    total = len(all_items(doc))
    if keep is None or keep >= total:
        return doc, 0
    briefs = [item for item in all_items(doc) if item.kind == "brief"]
    dropped_ranks = {item.rank for item in briefs[::-1][: total - keep]}
    sections = [
        IssueSection(
            key=s.key,
            heading=s.heading,
            intro=s.intro,
            items=[i for i in s.items if i.rank not in dropped_ranks],
        )
        for s in doc.sections
    ]
    sections = [s for s in sections if s.items]
    return doc.model_copy(update={"sections": sections}), len(dropped_ranks)


def more_line(dropped: int) -> str:
    return f"{dropped} more in this issue"

"""Render an issue document as the plain-text email."""

from __future__ import annotations

from aidigest.issue.document import IssueDocument, IssueItem
from aidigest.render import common


def _urls(item: IssueItem) -> list[str]:
    urls = (common.safe_url(source.url) for source in item.sources)
    return [url for url in urls if url]


def _item(item: IssueItem, *, with_all_urls: bool) -> list[str]:
    title = " ".join(item.title.split())
    if item.kind == "update":
        title = f"Update: {title}"
    lines = [f"{common.rank_label(item.rank)}  {title}"]
    pad = "    "
    for text in item.paragraphs:
        lines.append(f"{pad}{text}")
    for point in item.points:
        label = point.label.strip()
        if label and label[-1] not in ".:!?":
            label += "."
        lines.append(f"{pad}{label} {point.text}")
    if item.caveat:
        label = "Not yet verified." if item.kind == "lead" else "Caveat."
        lines.append(f"{pad}{label} {item.caveat}")
    detail = " | ".join(part for part in (item.meta, item.reason) if part)
    if detail:
        lines.append(f"{pad}{detail}")
    if with_all_urls:
        lines += [f"{pad}{label}: {url}" for label, url in common.source_links(item) if url]
    else:
        lines += [f"{pad}{url}" for url in _urls(item)[:1]]
    return lines


def render_email_text(
    doc: IssueDocument, *, site_url: str | None = None, max_items: int | None = None
) -> str:
    """The issue as plain text; `max_items` keeps that many items by dropping briefs from the end."""
    doc, dropped = common.trim_briefs(doc, max_items)
    out = [common.subject(doc), f"{common.long_date(doc.date)}  No. {doc.number}", ""]
    items = [item for section in doc.sections for item in section.items]
    if doc.lead is None and not items:
        out += ["Nothing met the bar today.", ""]
    if doc.lead is not None:
        out += _item(doc.lead, with_all_urls=True) + [""]
    for section in doc.sections:
        if not section.items:
            continue
        out += [section.heading, "-" * len(section.heading)]
        if section.intro:
            out += [section.intro, ""]
        for item in sorted(section.items, key=lambda i: i.rank):
            out += _item(item, with_all_urls=False)
            out.append("")
    if dropped:
        out += [common.more_line(dropped), ""]
    safe_site = common.safe_url(site_url) if site_url else None
    if safe_site:
        out.append(f"Read on the web: {safe_site}")
    out.append(common.status_sentence(doc))
    return "\n".join(out) + "\n"

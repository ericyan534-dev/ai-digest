"""Render an issue document for Telegram, as standard Markdown or as chunked HTML."""

from __future__ import annotations

import re
from collections.abc import Callable
from html import escape, unescape

from aidigest.issue.document import IssueDocument, IssueItem
from aidigest.render import common

_TAG = re.compile(r"<[^>]*>")
_MD_INLINE = re.compile(r"([\\`*_\[\]<>~|])")
_MD_LINE_START = re.compile(r"^([ \t]*)([#+\-=])", re.MULTILINE)
_MD_ORDERED = re.compile(r"^([ \t]*\d+)([.)])", re.MULTILINE)
_ELLIPSIS = "…"
_EMPTY_LINE = "Nothing met the bar today."


def visible_length(html: str) -> int:
    """Length of the text a reader sees: tags removed, entities decoded."""
    return len(unescape(_TAG.sub("", html)))


def _md(text: str) -> str:
    """Escape text so it stays plain text: inline markers everywhere, block markers at line starts."""
    text = _MD_INLINE.sub(r"\\\1", text)
    text = _MD_LINE_START.sub(r"\1\\\2", text)
    return _MD_ORDERED.sub(r"\1\\\2", text)


def _md_url(url: str) -> str:
    return url.replace(" ", "%20").replace("(", "%28").replace(")", "%29")


def _detail(item: IssueItem) -> str:
    """The one line of supporting text shown under an item's title."""
    if item.kind == "paper":
        return " · ".join(part for part in (item.meta, item.reason) if part)
    if item.kind == "pulse":
        return item.meta
    if item.points:
        point = item.points[0]
        label = point.label.strip()
        if label and label[-1] not in ".:!?":
            label += "."
        return f"{label} {point.text}".strip()
    if item.paragraphs and item.kind in ("lead", "top"):
        return item.paragraphs[0]
    return ""


def _earlier(item: IssueItem) -> str:
    """The earlier-coverage line carried by lead, top and update items (papers fold it into the detail)."""
    return item.reason if item.kind in ("lead", "top", "update") else ""


def _title(item: IssueItem) -> str:
    return f"Update: {item.title}" if item.kind == "update" else item.title


def _lead_body(item: IssueItem) -> list[str]:
    body = list(item.paragraphs)
    if item.caveat:
        body.append(f"Not yet verified. {item.caveat}")
    return body


def render_markdown(doc: IssueDocument, *, site_url: str | None = None) -> str:
    """The issue as standard Markdown for the rich-message method."""
    out = [f"# {_md(common.subject(doc))}", ""]
    items = [item for section in doc.sections for item in section.items]
    if doc.lead is None and not items:
        out += [_EMPTY_LINE, ""]

    def title_link(item: IssueItem) -> str:
        url = common.first_link(item)
        title = _md(_title(item))
        return f"[{title}]({_md_url(url)})" if url else title

    if doc.lead is not None:
        out += [f"{common.rank_label(doc.lead.rank)} {title_link(doc.lead)}", ""]
        out += [f"{_md(text)}\n" for text in _lead_body(doc.lead)]
        if _earlier(doc.lead):
            out += [f"{_md(_earlier(doc.lead))}\n"]
    for section in doc.sections:
        if not section.items:
            continue
        out += [f"**{_md(section.heading)}**", ""]
        if section.intro:
            out += [_md(section.intro), ""]
        for item in sorted(section.items, key=lambda i: i.rank):
            line = f"{common.rank_label(item.rank)} {title_link(item)}"
            lines = [line] + [_md(t) for t in (_detail(item), _earlier(item)) if t]
            out.append("\n".join(lines))
            out.append("")
    out.append(_md(common.status_sentence(doc)))
    safe_site = common.safe_url(site_url) if site_url else None
    if safe_site:
        out += ["", f"[Read on the web]({_md_url(safe_site)})"]
    return "\n".join(out) + "\n"


def _cut(text: str, cap: int) -> str:
    """Shorten `text` to at most `cap` characters at a sentence boundary, ending in an ellipsis."""
    if len(text) <= cap:
        return text
    room = max(cap - 1, 0)
    head = text[:room]
    ends = [m.end() for m in re.finditer(r"[.!?](?=\s|$)", head)]
    if ends:
        head = head[: ends[-1]]
    elif " " in head:
        head = head.rsplit(" ", 1)[0]
    return head.rstrip() + _ELLIPSIS


def _fit(build: Callable[[str, str], str], title: str, detail: str, limit: int) -> str:
    """Build a block whose visible length is within `limit`, shortening detail then title."""
    block = build(title, detail)
    if visible_length(block) <= limit:
        return block
    source = detail
    cap = len(detail)
    while detail and visible_length(block) > limit:
        cap = max(cap - max(visible_length(block) - limit, 1), 0)
        detail = _cut(source, cap) if cap else ""
        block = build(title, detail)
    while visible_length(block) > limit and len(title) > 1:
        excess = visible_length(block) - limit
        title = _cut(title, max(len(title) - max(excess, 1), 1))
        block = build(title, detail)
    return block


def _link(url: str | None, text: str) -> str:
    if url is None:
        return escape(text)
    return f'<a href="{escape(url, quote=True)}">{escape(text)}</a>'


def _item_block(item: IssueItem, limit: int, prefix: str = "") -> str:
    url = common.first_link(item)
    earlier = _cut(_earlier(item), limit // 4)

    def build(title: str, detail: str) -> str:
        head = f"{prefix}<b>{common.rank_label(item.rank)}</b> {_link(url, title)}"
        block = f"{head}\n<i>{escape(detail)}</i>" if detail else head
        return f"{block}\n<i>{escape(earlier)}</i>" if earlier else block

    return _fit(build, _title(item), _detail(item), limit)


def _lead_block(item: IssueItem, limit: int) -> str:
    url = common.first_link(item)
    body = "\n\n".join(_lead_body(item))
    earlier = _cut(_earlier(item), limit // 4)

    def build(title: str, detail: str) -> str:
        head = f"<b>{common.rank_label(item.rank)}</b> {_link(url, title)}"
        block = f"{head}\n\n{escape(detail)}" if detail else head
        return f"{block}\n\n<i>{escape(earlier)}</i>" if earlier else block

    return _fit(build, item.title, body, limit)


def render_html_chunks(
    doc: IssueDocument, *, site_url: str | None = None, limit: int = 4096
) -> list[str]:
    """The issue in Telegram's HTML subset, split on item boundaries into messages of at most `limit` characters."""
    blocks: list[str] = [f"<b>{escape(_cut(common.subject(doc), limit // 4))}</b>"]
    items = [item for section in doc.sections for item in section.items]
    if doc.lead is None and not items:
        blocks.append(_EMPTY_LINE)
    if doc.lead is not None:
        blocks.append(_lead_block(doc.lead, limit))
    for section in doc.sections:
        if not section.items:
            continue
        label = f"<b>{escape(_cut(section.heading, limit // 4))}</b>"
        if section.intro:
            label += f"\n{escape(_cut(section.intro, limit // 2))}"
        ordered = sorted(section.items, key=lambda i: i.rank)
        for index, item in enumerate(ordered):
            # The label travels with the first item so a chunk never ends on a bare heading.
            prefix = f"{label}\n\n" if index == 0 else ""
            blocks.append(_item_block(item, limit, prefix))
    footer = escape(_cut(common.status_sentence(doc), limit // 4))
    safe_site = common.safe_url(site_url) if site_url else None
    if safe_site:
        footer += f"\n{_link(safe_site, 'Read on the web')}"
    blocks.append(footer)

    chunks: list[str] = []
    current = ""
    for block in blocks:
        joined = f"{current}\n\n{block}" if current else block
        if current and visible_length(joined) > limit:
            chunks.append(current)
            current = block
        else:
            current = joined
    if current:
        chunks.append(current)
    return chunks

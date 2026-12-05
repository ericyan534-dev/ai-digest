"""Render an issue document as the numbered HTML email.

Inline styles and `role="presentation"` tables throughout, because mail clients ignore
most stylesheet features. The one `<style>` block holds the narrow-screen rule.
"""

from __future__ import annotations

from html import escape
from urllib.parse import quote, urlencode, urlsplit, urlunsplit

from aidigest.issue.document import IssueDocument, IssueItem, IssueSection, all_items
from aidigest.render import common

SANS = "'Helvetica Neue',Helvetica,Arial,sans-serif"
INK, GREY, ACCENT, UNDERLINE = "#111111", "#666666", "#d4380d", "#b5b5b5"

_FONT = f"font-family:{SANS};"
_LINK = f"color:{INK};text-decoration:underline;text-decoration-color:{UNDERLINE};text-underline-offset:3px;"
_META_LINK = f"color:{GREY};text-decoration:underline;text-decoration-color:{UNDERLINE};text-underline-offset:2px;"
_BODY = f"{_FONT}font-size:16px;line-height:1.55;color:{INK};"
_META = f"{_FONT}font-size:13px;line-height:1.5;color:{GREY};"
_DOT = " &nbsp;&middot;&nbsp; "

_HEAD = (
    '<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">'
    '<meta name="viewport" content="width=device-width,initial-scale=1">'
    '<meta name="color-scheme" content="light">'
    "<style>body{margin:0;background:#ffffff;-webkit-font-smoothing:antialiased;}"
    "@media (max-width:480px){.pad{padding:24px 18px 30px!important}.n{width:38px!important}"
    ".lead{font-size:23px!important}}</style></head><body>"
)


def _e(text: str) -> str:
    return escape(text, quote=True)


def _link(url: str | None, text: str, style: str) -> str:
    if url is None:
        return _e(text)
    return f'<a href="{_e(url)}" style="{style}">{_e(text)}</a>'


def _feedback_url(base: str | None, **params: str) -> str | None:
    if base is None or common.safe_url(base) is None:
        return None
    parts = urlsplit(base)
    added = urlencode(params, quote_via=quote)
    query = f"{parts.query}&{added}" if parts.query else added
    return urlunsplit((parts.scheme, parts.netloc, parts.path, query, parts.fragment))


def _row(rank: int, inner: str, *, big: bool = False, gap: int = 20) -> str:
    size = "26px;line-height:1.15;letter-spacing:-0.02em" if big else "16px;line-height:1.4"
    return (
        f'<table role="presentation" cellpadding="0" cellspacing="0" width="100%" style="margin:0 0 {gap}px;">'
        f'<tr><td class="n" width="48" valign="top" style="{_FONT}font-size:{size};font-weight:700;'
        f'color:{ACCENT};">{common.rank_label(rank)}</td><td valign="top">{inner}</td></tr></table>'
    )


def _rule_table(inner: str, *, margin: str) -> str:
    return (
        f'<table role="presentation" cellpadding="0" cellspacing="0" width="100%" '
        f'style="margin:{margin};border-top:1px solid {INK};"><tr><td class="n" width="48"></td>'
        f"{inner}</tr></table>"
    )


def _label(text: str) -> str:
    return _rule_table(
        f'<td style="{_FONT}font-size:13px;line-height:1.5;font-weight:700;color:{INK};padding-top:9px;">'
        f"{_e(text)}</td>",
        margin="34px 0 16px",
    )


def _indented(text: str, *, style: str, margin: str) -> str:
    return (
        f'<table role="presentation" cellpadding="0" cellspacing="0" width="100%" style="margin:{margin};">'
        f'<tr><td class="n" width="48"></td><td style="{style}">{text}</td></tr></table>'
    )


def _paragraphs(item: IssueItem, margin: str) -> str:
    return "".join(f'<p style="{_BODY}margin:{margin};">{_e(text)}</p>' for text in item.paragraphs)


def _points(item: IssueItem) -> str:
    out = []
    for point in item.points:
        label = point.label.strip()
        if label and label[-1] not in ".:!?":
            label += "."
        out.append(f'<p style="{_BODY}margin:0 0 4px;"><b>{_e(label)}</b> {_e(point.text)}</p>')
    return "".join(out)


def _source_links(item: IssueItem) -> str:
    return _DOT.join(_link(url, label, _META_LINK) for label, url in common.source_links(item))


def _reason(item: IssueItem, margin: str = "6px 0 0") -> str:
    """The earlier-coverage line, in the meta style after the body."""
    return f'<p style="{_META}margin:{margin};">{_e(item.reason)}</p>' if item.reason else ""


def _lead(item: IssueItem) -> str:
    out = [
        f'<p class="lead" style="{_FONT}font-size:26px;line-height:1.15;font-weight:700;letter-spacing:-0.02em;'
        f'color:{INK};margin:0 0 14px;">'
        f'{_link(common.first_link(item), item.title, f"color:{INK};text-decoration:none;")}</p>',
        _paragraphs(item, "0 0 12px"),
    ]
    if item.caveat:
        out.append(
            f'<p style="{_BODY}margin:0 0 12px;"><b>Not yet verified.</b> {_e(item.caveat)}</p>'
        )
    out.append(_reason(item, "0 0 6px"))
    links = _source_links(item)
    if links:
        out.append(f'<p style="{_META}margin:0;">{links}</p>')
    return _row(item.rank, "".join(out), big=True, gap=0)


def _top(item: IssueItem, feedback_base: str | None) -> str:
    parts = [
        f'<p style="{_BODY}line-height:1.4;font-weight:700;margin:0 0 6px;">'
        f"{_link(common.first_link(item), item.title, _LINK)}</p>",
        _paragraphs(item, "0 0 4px"),
        _points(item),
    ]
    if item.caveat:
        parts.append(f'<p style="{_BODY}margin:0 0 4px;"><b>Caveat.</b> {_e(item.caveat)}</p>')
    parts.append(_reason(item))
    meta = [_e(common.first_domain(item))] if item.sources else []
    more = _feedback_url(feedback_base, event=item.event_id, signal="more")
    less = _feedback_url(feedback_base, event=item.event_id, signal="less")
    if more and less:
        meta += [_link(more, "More like this", _META_LINK), _link(less, "Less", _META_LINK)]
    if meta:
        parts.append(f'<p style="{_META}margin:6px 0 0;">{_DOT.join(meta)}</p>')
    return _row(item.rank, "".join(parts))


def _one_line(item: IssueItem, *, prefix: str = "") -> str:
    domain = common.first_domain(item)
    tail = f' <span style="{_META}white-space:nowrap;">{_e(domain)}</span>' if domain else ""
    return (
        f'<p style="{_BODY}line-height:1.4;margin:0;">{prefix}'
        f"{_link(common.first_link(item), item.title, _LINK)}{tail}</p>"
    )


def _titled(item: IssueItem, meta: list[str], extra: str = "") -> str:
    inner = f'<p style="{_BODY}line-height:1.4;margin:0;">{_link(common.first_link(item), item.title, _LINK)}</p>'
    line = _DOT.join(_e(m) for m in meta if m)
    if line:
        inner += f'<p style="{_META}margin:2px 0 0;">{line}</p>'
    return _row(item.rank, inner + extra, gap=12)


def _community(item: IssueItem) -> str:
    quote_html = ""
    if item.points:
        quote_html = f'<p style="{_BODY}margin:6px 0 0;">“{_e(item.points[0].text)}”</p>'
    return _titled(item, [item.meta], quote_html)


def _item(item: IssueItem, feedback_base: str | None) -> str:
    if item.kind == "brief":
        return _row(item.rank, _one_line(item), gap=10)
    if item.kind == "update":
        body = _one_line(item, prefix="<b>Update:</b> ") + _reason(item, "2px 0 0")
        return _row(item.rank, body, gap=10)
    if item.kind == "paper":
        return _titled(item, [item.meta, item.reason])
    if item.kind == "pulse":
        return _community(item)
    return _top(item, feedback_base)


def _section(section: IssueSection, feedback_base: str | None) -> str:
    out = [_label(section.heading)]
    if section.intro:
        out.append(_indented(_e(section.intro), style=_BODY, margin="0 0 16px"))
    out.extend(_item(item, feedback_base) for item in sorted(section.items, key=lambda i: i.rank))
    return "".join(out)


def _masthead(doc: IssueDocument) -> str:
    return (
        '<table role="presentation" cellpadding="0" cellspacing="0" width="100%"><tr>'
        f'<td valign="baseline" style="{_FONT}font-size:16px;line-height:1.3;font-weight:700;color:{INK};">'
        "AI Digest</td>"
        f'<td valign="baseline" align="right" style="{_META}">{_e(common.long_date(doc.date))} &nbsp;'
        f'<span style="color:{ACCENT};font-weight:700;">No.&nbsp;{doc.number}</span></td></tr></table>'
    )


def _contents(doc: IssueDocument) -> str:
    entries = common.contents_line(doc)
    if not entries:
        return ""
    cells = [
        f'<span style="white-space:nowrap;"><span style="color:{ACCENT};font-weight:700;">{_e(num)}</span>'
        f"&nbsp;{_e(title)}</span>"
        for num, title in entries
    ]
    return (
        f'<p style="{_META}margin:12px 0 30px;padding-top:10px;border-top:1px solid {INK};">'
        + " &nbsp;&nbsp; ".join(cells)
        + "</p>"
    )


def _footer(
    doc: IssueDocument, site_url: str | None, feedback_base: str | None, unsubscribe_url: str | None
) -> str:
    lines = []
    yes = _feedback_url(feedback_base, issue=doc.id, useful="yes")
    no = _feedback_url(feedback_base, issue=doc.id, useful="no")
    if yes and no:
        lines.append(
            f"Was this issue useful? {_link(yes, 'Yes', _META_LINK)}{_DOT}{_link(no, 'No', _META_LINK)}"
        )
    links = []
    if site_url and common.safe_url(site_url):
        links.append(_link(common.safe_url(site_url), "Read on the web", _META_LINK))
    if unsubscribe_url and common.safe_url(unsubscribe_url):
        links.append(_link(common.safe_url(unsubscribe_url), "Unsubscribe", _META_LINK))
    if links:
        lines.append(_DOT.join(links))
    text = "<br>".join(lines)
    status = _e(common.status_sentence(doc))
    text = f"{text}<br><br>{status}" if text else status
    return _rule_table(f'<td style="{_META}padding-top:10px;">{text}</td>', margin="34px 0 0")


def _render(
    doc: IssueDocument,
    site_url: str | None,
    feedback_base: str | None,
    unsubscribe_url: str | None,
    keep: int | None,
) -> str:
    doc, dropped = common.trim_briefs(doc, keep)
    out = [
        _HEAD,
        f'<div style="display:none;max-height:0;overflow:hidden;">{_e(doc.preheader)}</div>',
        '<div class="pad" style="max-width:600px;margin:0 auto;padding:34px 28px 38px;background:#ffffff;">',
        _masthead(doc),
        _contents(doc),
    ]
    has_items = bool(all_items(doc))
    if doc.lead is not None:
        out.append(_lead(doc.lead))
    elif doc.headline.strip():
        out.append(
            f'<p style="{_FONT}font-size:26px;line-height:1.15;font-weight:700;letter-spacing:-0.02em;'
            f'color:{INK};margin:0 0 14px;">{_e(doc.headline)}</p>'
        )
    if not has_items:
        out.append(f'<p style="{_BODY}margin:0 0 12px;">Nothing met the bar today.</p>')
    out.extend(_section(s, feedback_base) for s in doc.sections if s.items)
    if dropped:
        out.append(_indented(_e(common.more_line(dropped)), style=_META, margin="0 0 20px"))
    out.append(_footer(doc, site_url, feedback_base, unsubscribe_url))
    out.append("</div></body></html>")
    return "".join(out)


def fitted_item_count(
    doc: IssueDocument,
    *,
    site_url: str | None = None,
    feedback_base: str | None = None,
    unsubscribe_url: str | None = None,
    max_bytes: int = 80_000,
) -> int:
    """How many items the email keeps once brief items are dropped to fit `max_bytes`.

    Briefs are dropped from the end, never other items. When the rest of the issue alone is
    over `max_bytes`, every brief is dropped and the result may still exceed the limit.
    """
    total = len(all_items(doc))
    briefs = sum(1 for item in all_items(doc) if item.kind == "brief")

    def fits(dropped: int) -> bool:
        html = _render(doc, site_url, feedback_base, unsubscribe_url, total - dropped)
        return len(html.encode("utf-8")) <= max_bytes

    low, high = 0, briefs
    while low < high:
        mid = (low + high) // 2
        if fits(mid):
            high = mid
        else:
            low = mid + 1
    return total - low


def render_email_html(
    doc: IssueDocument,
    *,
    site_url: str | None = None,
    feedback_base: str | None = None,
    unsubscribe_url: str | None = None,
    max_bytes: int = 80_000,
) -> str:
    """The issue as an HTML email, trimmed from the end of the briefs to fit `max_bytes`."""
    keep = fitted_item_count(
        doc,
        site_url=site_url,
        feedback_base=feedback_base,
        unsubscribe_url=unsubscribe_url,
        max_bytes=max_bytes,
    )
    return _render(doc, site_url, feedback_base, unsubscribe_url, keep)

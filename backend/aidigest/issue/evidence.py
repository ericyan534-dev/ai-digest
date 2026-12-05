"""Evidence packs: the numbered source sentences an event's write-up may cite.

Everything a source says is data. `render_pack` flattens each sentence onto one line and
defuses anything that could pass for a sentence id, so source text cannot forge evidence.
"""

from __future__ import annotations

import re
import unicodedata
from datetime import date, datetime, timedelta
from typing import TYPE_CHECKING, Any, Literal
from urllib.parse import urlsplit

from pydantic import BaseModel, Field, field_validator, model_validator

from aidigest.events import store
from aidigest.events.models import Event
from aidigest.ingest.config import SourceSpec, source_by_name
from aidigest.ingest.enrich_store import get_discussions
from aidigest.issue.document import SourceRef
from aidigest.models import Item
from aidigest.ranking import select

if TYPE_CHECKING:
    from aidigest.db.repo import Repo

SentenceKind = Literal["primary", "report", "discussion", "comment"]

PRIMARY_SENTENCES = 60
MEMBER_SENTENCES = 12
MEMBER_TEXT_CHARS = 1_500
COMMENTS_PER_ITEM = 5
MIN_SENTENCE_CHARS = 25
MAX_SENTENCE_CHARS = 600
THIN_BELOW = 6
_DEFAULT_QUOTE_CHARS: int = SourceSpec.model_fields["max_quote_chars"].default
_ELLIPSIS = "…"


_SPACE = re.compile(r"\s+")
_INVISIBLE = re.compile(r"[\u200b\u2060\ufeff\u200e\u200f\u202a-\u202e\u2066-\u2069]")
_CONTROL = re.compile(r"[\x00-\x1f\x7f\u2028\u2029]+")


def _tidy(text: str) -> str:
    """Zero-width characters and left-to-right and right-to-left marks removed, white space collapsed.

    Applied once, when a sentence is built, so the stored text, the text shown to the model
    and the text a check compares against are one string.
    """
    return _SPACE.sub(" ", _CONTROL.sub(" ", _INVISIBLE.sub("", text))).strip()


class Sentence(BaseModel):
    id: str
    text: str
    item_id: str
    kind: SentenceKind

    @field_validator("text")
    @classmethod
    def _tidy_text(cls, value: str) -> str:
        return _tidy(value)


class Pack(BaseModel):
    event_id: str
    title_hint: str
    sentences: list[Sentence]
    sources: list[SourceRef]
    meta: str = ""
    prior: str = ""
    thin: bool = False
    # The member item behind each entry of `sources`, in the same order.
    source_item_ids: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _ids_parallel_sources(self) -> Pack:
        if self.source_item_ids and len(self.source_item_ids) != len(self.sources):
            raise ValueError("source_item_ids must be empty or parallel to sources")
        return self


# --------------------------------------------------------------- splitting
_MD_IMAGE_OR_LINK = re.compile(r"!?\[([^\]]*)\]\((?:[^()\s]|\([^()\s]*\))*(?:\s+\"[^\"]*\")?\)")
_BLOCK_START = re.compile(r"^\s*(?:#{1,6}\s|[-*+]\s|\d{1,3}[.)]\s|>\s?)")
_BLOCK_MARKER = re.compile(r"^\s*(?:#{1,6}\s+|[-*+]\s+|\d{1,3}[.)]\s+|>\s?)")
# A stop followed by white space (Latin text) or a full-width stop (no white space needed).
_STOP = re.compile(
    r"""[.!?]["'\u201d\u2019)\]]*\s+|[\u3002\uff01\uff1f][\u300d\u300f\u201d\u2019)\]]*"""
)
_OPENING_QUOTES = "\"'\u201c\u2018(["
_CJK = re.compile(r"[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]")
_ABBREVIATIONS = {
    "mr", "mrs", "ms", "dr", "prof", "sr", "jr", "st", "inc", "ltd", "co", "corp", "vs", "etc",
    "approx", "no", "nos", "fig", "figs", "eq", "al", "e.g", "i.e", "cf", "ca", "est", "dept",
    "u.s", "vol", "vols", "pp", "p", "ch", "sec", "jan", "feb", "mar", "apr", "jun", "jul",
    "aug", "sep", "sept", "oct", "nov", "dec",
}  # fmt: skip


def _blocks(text: str) -> list[str]:
    """Paragraph-like runs: blank lines and list or heading markers start a new run."""
    blocks: list[list[str]] = []
    current: list[str] = []
    for line in text.splitlines():
        if not line.strip():
            if current:
                blocks.append(current)
            current = []
            continue
        if _BLOCK_START.match(line) and current:
            blocks.append(current)
            current = []
        current.append(_BLOCK_MARKER.sub("", line, count=1))
    if current:
        blocks.append(current)
    return [" ".join(lines) for lines in blocks]


def _ends_sentence(block: str, start: int, match: re.Match[str]) -> bool:
    """Whether the stop is a real sentence end and not an abbreviation or an initial."""
    stop = block[match.start()]
    if stop in "\u3002\uff01\uff1f":
        return match.end() < len(block)
    rest = block[match.end() :].lstrip(_OPENING_QUOTES)
    if not rest or not (rest[0].isupper() or rest[0].isdigit()):
        return False
    if stop != ".":
        return True
    word = re.split(r"\s", block[start : match.start()])[-1].lstrip(_OPENING_QUOTES)
    if len(word) == 1 and word.isupper():
        return False  # an initial, as in "Andrew Y. Ng"
    return word.lower() not in _ABBREVIATIONS


def _split_block(block: str) -> list[str]:
    parts: list[str] = []
    start = 0
    for match in _STOP.finditer(block):
        if _ends_sentence(block, start, match):
            parts.append(block[start : match.end()])
            start = match.end()
    parts.append(block[start:])
    return parts


def split_sentences(text: str) -> list[str]:
    """Sentences of `text`: link text kept and URLs dropped, whitespace collapsed, short ones dropped.

    Full-width stops end sentences in Chinese and Japanese text; a sentence over the length
    cap is cut at a word boundary.
    """
    text = _MD_IMAGE_OR_LINK.sub(r"\1", text)
    out: list[str] = []
    for block in _blocks(text):
        for part in _split_block(block):
            sentence = _SPACE.sub(" ", part).strip()
            floor = 10 if _CJK.search(sentence) else MIN_SENTENCE_CHARS
            if len(sentence) >= floor:
                out.append(_shorten(sentence, MAX_SENTENCE_CHARS))
    return out


def _shorten(text: str, cap: int) -> str:
    """At most `cap` characters, cut at a word boundary where there is one, ending in an ellipsis."""
    if len(text) <= cap:
        return text
    head = text[: cap - 1]
    cut = head.rfind(" ")
    if cut >= cap // 2:  # a hard cut when the last space is far back (text without spaces)
        head = head[:cut]
    return head.rstrip() + _ELLIPSIS


def _whole_sentences(body: str, cap: int) -> list[str]:
    """Sentences of the first `cap` characters of `body`, without a trailing cut-off one."""
    window = body[:cap]
    sentences = split_sentences(window)
    if (
        len(body) > cap
        and sentences
        and not re.search(r"[.!?\u3002\uff01\uff1f][\"'\u201d\u2019)\]]*\s*$", window)
    ):
        sentences = sentences[:-1]
    return sentences


# ---------------------------------------------------------------- building
def _domain(item: Item) -> str:
    host = urlsplit(item.url).netloc.lower() if item.url else ""
    return host.removeprefix("www.") or item.source


def _source_ref(item: Item, role: str) -> SourceRef:
    return SourceRef(url=item.url or "", domain=_domain(item), role=role, title=item.title)


def _body(item: Item) -> str:
    return item.full_text or item.raw_text


_SOURCE_NAMES = {
    "hn": "Hacker News",
    "reddit": "Reddit",
    "lobsters": "Lobsters",
    "hf_papers": "Hugging Face Papers",
    "arxiv": "arXiv",
}


def _community_name(source: str) -> str:
    kind = source.split(":", 1)[0]
    if kind in _SOURCE_NAMES:
        return _SOURCE_NAMES[kind]
    return (source.split(":", 1)[1] if ":" in source else source).replace("-", " ")


def _meta(primary: Item | None, members: list[Item]) -> str:
    """The arXiv id for a paper, then engagement: `arXiv 2612.1 \u00b7 412 points, 96 comments on Hacker News`."""
    parts: list[str] = []
    if primary is not None and primary.raw.get("arxiv_id"):
        parts.append(f"arXiv {primary.raw['arxiv_id']}")
    best: tuple[int, Item] | None = None
    for item in members:
        upvotes = int(item.metrics.get("upvotes") or 0)
        if upvotes and (best is None or upvotes > best[0]):
            best = (upvotes, item)
    if best is not None:
        upvotes, item = best
        comments = int(item.metrics.get("comments") or 0)
        noun = "points" if item.source == "hn" else "upvotes"
        counts = [f"{upvotes} {noun}"] + ([f"{comments} comments"] if comments else [])
        parts.append(f"{', '.join(counts)} on {_community_name(item.source)}")
    return " \u00b7 ".join(parts)


def _quote_limit(item: Item) -> int:
    spec = source_by_name(item.source)
    return spec.max_quote_chars if spec else _DEFAULT_QUOTE_CHARS


def _comment_sentences(item: Item, comments: list[dict[str, Any]]) -> list[str]:
    limit = _quote_limit(item)
    out: list[str] = []
    for comment in comments:
        text = _tidy(str(comment.get("text") or ""))
        if len(text) >= MIN_SENTENCE_CHARS:
            out.append(_shorten(text, limit))
        if len(out) == COMMENTS_PER_ITEM:
            break
    return out


_MONTHS = (
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
)  # fmt: skip


def _day_month(day: date) -> str:
    return f"{day.day} {_MONTHS[day.month - 1]}"


def _issue_label(issue_id: str) -> str:
    """`5 December` for `daily-2026-12-05`, `30 November to 6 December` for `weekly-2026-W49`."""
    daily = re.search(r"(\d{4})-(\d{2})-(\d{2})", issue_id)
    if daily is not None:
        try:
            return _day_month(date(int(daily.group(1)), int(daily.group(2)), int(daily.group(3))))
        except ValueError:
            return issue_id
    weekly = re.fullmatch(r"weekly-(\d{4})-W(\d{2})", issue_id)
    if weekly is not None:
        try:
            first = date.fromisocalendar(int(weekly.group(1)), int(weekly.group(2)), 1)
        except ValueError:
            return issue_id
        return f"{_day_month(first)} to {_day_month(first + timedelta(days=6))}"
    return issue_id


async def _carried_before(
    repo: Repo, event_ids: list[str], exclude_issue: str | None, *, written_only: bool = True
) -> dict[str, tuple[str, str, datetime]]:
    """For each event id, (issue id, placement, window end) of its latest carry before an issue.

    The issue being written is already stored when its evidence is gathered; it, and any issue
    dated after it, must not count as the earlier coverage of its own events. Without
    `exclude_issue` every carry counts.
    """
    async with repo.connection() as conn:
        cur = await conn.execute(
            """
            SELECT DISTINCT ON (ie.event_id) ie.event_id, ie.issue_id, ie.placement, i.window_end
            FROM issue_events ie JOIN issues i ON i.id = ie.issue_id
            WHERE ie.event_id = ANY(%s) AND (
                %s::text IS NULL OR (
                    ie.issue_id <> %s AND i.window_end <
                        COALESCE((SELECT window_end FROM issues WHERE id = %s), 'infinity'::timestamptz)
                )
            )
            AND (NOT %s OR i.document IS NOT NULL)
            ORDER BY ie.event_id, i.window_end DESC, i.id DESC
            """,
            (event_ids, exclude_issue, exclude_issue, exclude_issue, written_only),
        )
        return {r[0]: (r[1], r[2], r[3]) for r in await cur.fetchall()}


async def _printed_title(repo: Repo, issue_id: str, event_id: str) -> str | None:
    """The title an issue printed for an event, from its stored document, when it has one."""
    async with repo.connection() as conn:
        cur = await conn.execute("SELECT document FROM issues WHERE id = %s", (issue_id,))
        row = await cur.fetchone()
    document = row[0] if row and isinstance(row[0], dict) else {}
    sections = document.get("sections")
    items: list[Any] = [document.get("lead")]
    for section in sections if isinstance(sections, list) else []:
        entries = section.get("items") if isinstance(section, dict) else None
        items += entries if isinstance(entries, list) else []
    for entry in items:
        if isinstance(entry, dict) and entry.get("event_id") == event_id:
            title = entry.get("title")
            return title if isinstance(title, str) and title else None
    return None


async def _prior(
    repo: Repo, event: Event, exclude_issue: str | None, *, written_only: bool = True
) -> str:
    """The earlier-coverage line for the event or, failing that, its parent.

    An issue may have carried the event under an id it has since been merged away from, so
    every id an event has had is looked at, and the latest carry among them counts.
    """
    roots = [event.id] + ([event.parent_event_id] if event.parent_event_id else [])
    names = await select.aliases(repo, roots)
    carried = await _carried_before(repo, list(names), exclude_issue, written_only=written_only)
    for root in roots:
        # Within one event the issue whose window ended last wins.
        found = [(carried[a][2], carried[a][0], a) for a in carried if names.get(a) == root]
        if not found:
            continue
        _, issue_id, carrier = max(found)
        title = await _printed_title(repo, issue_id, carrier)
        if title is None:
            earlier = event if root == event.id else await store.get_event(repo, root)
            title = earlier.title if earlier else ""
        return f'Earlier: "{title}", {_issue_label(issue_id)} issue.'
    return ""


async def build_pack(
    repo: Repo,
    event: Event,
    *,
    max_sentences: int = 120,
    issue_id: str | None = None,
    written_only: bool = True,
    window_end: datetime | None = None,
) -> Pack:
    """Gather an event's numbered evidence sentences, sources and context.

    `issue_id` names the issue being written, which does not count as earlier coverage; with
    `written_only` (the default) neither does an issue whose document was never written.
    With `window_end`, only items published before it are used, as the ranking saw them.
    """
    members = await store.event_items(repo, event.id)
    fetched = await repo.get_items_by_ids([m[0] for m in members])
    by_id = {it.id: it for it in fetched if window_end is None or it.published_at < window_end}
    roles = {item_id: role for item_id, role in members}
    ordered = [item_id for item_id, _ in members if item_id in by_id]
    primary_id = event.primary_item_id if event.primary_item_id in by_id else None
    if primary_id is None:
        primary_id = next((i for i in ordered if roles[i] == "primary"), None)
    if primary_id is None and ordered:
        primary_id = ordered[0]
    if primary_id is not None:
        ordered = [primary_id] + [i for i in ordered if i != primary_id]
    stored = await get_discussions(repo, [i for i in ordered if roles[i] != "recap"])
    # The one discussion with the most comments supplies the pack's comments.
    discussed = max(
        stored,
        key=lambda i: (stored[i][0], len(stored[i][1]), -ordered.index(i)),
        default=None,
    )

    raw: list[tuple[str, SentenceKind, str]] = []  # (item_id, kind, text)
    sources: list[SourceRef] = []
    for item_id in ordered:
        item, role = by_id[item_id], roles[item_id]
        sources.append(_source_ref(item, role))
        if role == "recap":
            continue
        kind: SentenceKind = "discussion" if role == "discussion" else "report"
        if item_id == primary_id:
            kind = "primary"
            texts = split_sentences(_body(item))[:PRIMARY_SENTENCES]
        else:
            texts = _whole_sentences(_body(item), MEMBER_TEXT_CHARS)[:MEMBER_SENTENCES]
        raw += [(item_id, kind, t) for t in texts]
        if item_id == discussed:
            raw += [(item_id, "comment", t) for t in _comment_sentences(item, stored[item_id][1])]

    sentences = [
        Sentence(id=f"S{n}", text=text, item_id=item_id, kind=kind)
        for n, (item_id, kind, text) in enumerate(raw[:max_sentences], start=1)
    ]
    evidence = sum(1 for s in sentences if s.kind in ("primary", "report"))
    return Pack(
        event_id=event.id,
        title_hint=event.title,
        sentences=sentences,
        sources=sources,
        meta=_meta(by_id.get(primary_id) if primary_id else None, [by_id[i] for i in ordered]),
        prior=await _prior(repo, event, issue_id, written_only=written_only),
        thin=evidence < THIN_BELOW,
        source_item_ids=ordered,
    )


# --------------------------------------------------------------- rendering
_FORGED_ID = re.compile(r"\[\s*(S\s*\d+)\s*\]", re.IGNORECASE)


def _defuse(text: str) -> str:
    """The text with anything that reads as a sentence id, such as `[S7]` or a full-width look-alike,
    turned into `(S7)`. The rest of the text is returned exactly as it is.

    Look-alikes are found on a compatibility-normalised copy and replaced in the original by position.
    """
    chars: list[str] = []
    origin: list[int] = []
    for position, char in enumerate(text):
        for folded in unicodedata.normalize("NFKC", char):
            chars.append(folded)
            origin.append(position)
    out: list[str] = []
    last = 0
    for match in _FORGED_ID.finditer("".join(chars)):
        start, end = origin[match.start()], origin[match.end() - 1] + 1
        out += [text[last:start], f"({match.group(1)})"]
        last = end
    out.append(text[last:])
    return "".join(out)


def _clean(text: str) -> str:
    """One line of text in which no `[S<number>]` marker survives."""
    return _defuse(_tidy(text))


def render_pack(pack: Pack) -> str:
    """The pack as the model sees it: a header, then `[S12] text` lines grouped by source."""
    lines = [f"EVENT {_clean(pack.event_id)}: {_clean(pack.title_hint)}"]
    if pack.meta:
        lines.append(f"Engagement: {_clean(pack.meta)}")
    if pack.prior:
        lines.append(_clean(pack.prior))
    if pack.thin:
        lines.append(f"Coverage: thin (fewer than {THIN_BELOW} primary or report sentences)")
    sources = dict(zip(pack.source_item_ids, pack.sources, strict=False))
    shown: str | None = None
    for sentence in pack.sentences:
        if sentence.item_id != shown:
            shown = sentence.item_id
            ref = sources.get(sentence.item_id)
            label = (
                f"{_clean(ref.domain)} ({_clean(ref.role)}) {_clean(ref.title)}"
                if ref
                else "unknown source"
            )
            lines += ["", f"== Source: {label} =="]
        lines.append(f"[{sentence.id}] {_clean(sentence.text)}")
    return "\n".join(lines) + "\n"

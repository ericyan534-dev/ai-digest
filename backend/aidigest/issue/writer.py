"""Write issue items from evidence packs and verify every unit of text before it is kept.

Each reply is parsed defensively: missing keys, wrong types and extra items are ignored,
and bounds are enforced here rather than in the response schemas. Text that fails the
code checks, the support check or the style list is sent back once with the reasons; what
still fails is dropped.
"""

from __future__ import annotations

import asyncio
import copy
import json
import re
from collections import Counter
from collections.abc import Awaitable, Callable, Iterable
from typing import Any

import httpx

from aidigest.issue import style, verify
from aidigest.issue.document import IssueItem, Point
from aidigest.issue.evidence import Pack
from aidigest.issue.prompts import (
    BRIEF_WRITE,
    LEAD_JUDGE,
    LEAD_WRITE,
    STORY_WRITE,
    load_prompt,
)
from aidigest.issue.verify import Failure, SupportCheckUnavailable, Unit, json_block
from aidigest.llm.base import LLMClient
from aidigest.llm.errors import is_transient

STAGE_TOP = "story_write"
STAGE_LEAD = "lead_candidates"
STAGE_JUDGE = "judge"
STAGE_BRIEF = "brief_write"

MAX_POINTS = 4
MIN_POINTS = 2
MAX_PARAGRAPHS = 3
MIN_PARAGRAPHS = 2
LABEL_CHARS = 24
POINT_CHARS = 320
PARAGRAPH_CHARS = 900
TITLE_CHARS = 160
HEADLINE_WORDS = 10
BRIEF_CHARS = 110
LEAD_WORDS_MIN = 100
LEAD_WORDS_MAX = 230
# Labels a point may carry as written; any other label must pass the same checks as the text.
LABELS = (
    "Claim", "Numbers", "Independent eval", "Benchmarks", "Price", "Availability", "Funding",
    "Context", "Reaction", "Discussion", "Caveat",
)  # fmt: skip
FALLBACK_LABEL = "Details"
BRIEFS_PER_CALL = 12
BRIEF_SENTENCES_SHOWN = 10
MAX_CITES = 8
_ELLIPSIS = "…"

DEGRADED_VERIFY = "verify_unavailable"

_TOP_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "title": {"type": "string"},
        "points": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "label": {"type": "string"},
                    "text": {"type": "string"},
                    "cites": {"type": "array", "items": {"type": "integer"}},
                },
                "required": ["label", "text", "cites"],
            },
        },
    },
    "required": ["title", "points"],
}
_CITED_TEXT: dict[str, Any] = {
    "type": "object",
    "properties": {
        "text": {"type": "string"},
        "cites": {"type": "array", "items": {"type": "integer"}},
    },
    "required": ["text", "cites"],
}
_LEAD_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "headline": {"type": "string"},
        "title": {"type": "string"},
        "paragraphs": {"type": "array", "items": _CITED_TEXT},
        "caveat": {**_CITED_TEXT, "nullable": True},
    },
    "required": ["headline", "title", "paragraphs"],
}
_BRIEF_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "items": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "n": {"type": "integer"},
                    "title": {"type": "string"},
                    "cites": {"type": "array", "items": {"type": "integer"}},
                },
                "required": ["n", "title", "cites"],
            },
        }
    },
    "required": ["items"],
}
_FIX_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "fixes": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "key": {"type": "string"},
                    "label": {"type": "string"},
                    "text": {"type": "string"},
                    "cites": {"type": "array", "items": {"type": "integer"}},
                },
                "required": ["key", "text"],
            },
        }
    },
    "required": ["fixes"],
}
_RETRY_INSTRUCTIONS = (
    "REJECTED lists the units of PREVIOUS DRAFT that failed, with the reasons. Units are named "
    '"title", "headline", "p1" to "p4" (the points, in order), "para1" to "para3" (the '
    'paragraphs, in order) and "caveat". Units that are not listed passed and are kept as they '
    'are. Reply with JSON only: {"fixes": [{"key": string, "label": string, "text": string, '
    '"cites": [integer]}]} with one entry for each rejected key and nothing else. The label is '
    "for points only; for the title and headline give just the key and the text."
)
_JUDGE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {"best": {"type": "integer"}},
    "required": ["best"],
}


# ------------------------------------------------------------ small parsing
def _note(notes: list[str] | None, step: str) -> None:
    if notes is not None and step not in notes:
        notes.append(step)


def cut(text: str, cap: int) -> str:
    """One line of at most `cap` characters, shortened at a word boundary with an ellipsis."""
    flat = " ".join(text.split())
    if len(flat) <= cap:
        return flat
    head = flat[: cap - 1].rsplit(" ", 1)[0] if " " in flat[: cap - 1] else flat[: cap - 1]
    return head.rstrip(" ,;:.-") + _ELLIPSIS


def _list(value: Any) -> list[Any]:
    return value if isinstance(value, list) else []


def _text(value: Any, cap: int) -> str:
    return cut(value, cap) if isinstance(value, str) else ""


def _cite_numbers(value: Any) -> list[int]:
    if not isinstance(value, list):
        return []
    found: list[int] = []
    for n in value:
        if isinstance(n, int) and not isinstance(n, bool) and n > 0 and n not in found:
            found.append(n)
    return found[:MAX_CITES]


def _ids(numbers: list[int]) -> list[str]:
    return [f"S{n}" for n in numbers]


async def _ask(llm: LLMClient, prompt: str, stage: str, schema: dict[str, Any]) -> Any | None:
    """The parsed JSON reply, or None for a transient failure or a reply that is not JSON.

    Budget and configuration errors, and requests the service rejects, propagate.
    """
    try:
        result = await llm.generate_detailed(prompt, stage=stage, json_schema=schema)
    except (httpx.HTTPError, json.JSONDecodeError) as exc:
        if not is_transient(exc):
            raise
        return None
    try:
        return json.loads(result.text)
    except (json.JSONDecodeError, TypeError):
        return None


def _pack_data(pack: Pack) -> dict[str, Any]:
    domains = dict(zip(pack.source_item_ids, (s.domain for s in pack.sources), strict=False))
    return {
        "event": pack.title_hint,
        "engagement": pack.meta,
        "earlier_coverage": pack.prior,
        "thin": pack.thin,
        "sources": [{"domain": s.domain, "role": s.role, "title": s.title} for s in pack.sources],
        "sentences": [
            {
                "n": int(s.id[1:]),
                "text": s.text,
                "kind": s.kind,
                "source": domains.get(s.item_id, ""),
            }
            for s in pack.sentences
        ],
    }


def _prompt(template: str, data: Any) -> str:
    return f"{load_prompt(template)}\n\nDATA\n{json_block(data)}\n"


def _retry_prompt(prompt: str, draft: Any, problems: dict[str, list[str]]) -> str:
    return (
        f"{prompt}\nPREVIOUS DRAFT\n{json_block(draft)}\n\n"
        f"REJECTED\n{json_block(problems)}\n\n{_RETRY_INSTRUCTIONS}\n"
    )


async def gather[T](coros: Iterable[Awaitable[T]]) -> list[T]:
    """`asyncio.gather` that cancels the rest when one fails, so a budget error stops the spending."""
    tasks = [asyncio.ensure_future(c) for c in coros]
    try:
        return list(await asyncio.gather(*tasks))
    except BaseException:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        raise


# ------------------------------------------------------------- verification
def _describe(failure: Failure) -> str:
    if failure.reason == "no_citation":
        return "cites no sentence"
    if failure.reason == "unknown_citation":
        return f"cites sentence(s) that do not exist: {failure.detail}"
    if failure.reason == "number":
        return f"number(s) {failure.detail} do not occur in the cited sentences"
    if failure.reason == "name":
        return f"name(s) {failure.detail} do not occur in the cited sentences"
    return "is not supported by the cited sentences"


async def problems_of(
    units: list[Unit], pack: Pack, llm: LLMClient, notes: list[str] | None
) -> dict[str, list[str]]:
    """Reasons each failing unit fails, by unit key; empty when everything passes."""
    found: dict[str, list[str]] = {}
    for failure in verify.check_units(units, pack):
        found.setdefault(failure.key, []).append(_describe(failure))
    try:
        support = await verify.check_support(units, pack, llm=llm)
    except SupportCheckUnavailable:
        _note(notes, DEGRADED_VERIFY)
        support = []
    for failure in support:
        found.setdefault(failure.key, []).append(_describe(failure))
    for unit in units:
        for phrase in style.violations(unit.text):
            found.setdefault(unit.key, []).append(f"do not use the phrase {phrase!r}")
    return found


async def _verified_draft(
    llm: LLMClient,
    pack: Pack,
    *,
    stage: str,
    prompt: str,
    schema: dict[str, Any],
    parse: Callable[[Any], dict[str, Any] | None],
    units_of: Callable[[dict[str, Any]], list[Unit]],
    apply_fix: Callable[[dict[str, Any], str, dict[str, Any]], bool],
    notes: list[str] | None,
) -> tuple[dict[str, Any], dict[str, list[str]]] | None:
    """Ask, verify, and ask once more for replacements of only the units that failed.

    Units that passed are kept as they were. Returns the final draft with the problems that
    remain, or None when no usable draft could be had.
    """
    raw = await _ask(llm, prompt, stage, schema)
    draft = parse(raw) if raw is not None else None
    if draft is None:
        return None
    found = await problems_of(units_of(draft), pack, llm, notes)
    if not found:
        return draft, {}
    again = await _ask(llm, _retry_prompt(prompt, draft, found), stage, _FIX_SCHEMA)
    entries = _list(again.get("fixes") if isinstance(again, dict) else None)
    revised = copy.deepcopy(draft)
    replaced: set[str] = set()
    for entry in entries:
        key = entry.get("key") if isinstance(entry, dict) else None
        if isinstance(key, str) and key in found and key not in replaced:
            if apply_fix(revised, key, entry):
                replaced.add(key)
    if not replaced:
        return draft, found
    recheck = await problems_of(
        [u for u in units_of(revised) if u.key in replaced], pack, llm, notes
    )
    remaining = {k: v for k, v in found.items() if k not in replaced}
    remaining.update(recheck)
    return revised, remaining


def _clean_label(label: str, cites: list[int], pack: Pack) -> str:
    """The label as written when it is on the list or passes the checks the text does, else "Details"."""
    plain = label.strip().rstrip(".:")
    for known in LABELS:
        if plain.lower() == known.lower():
            return known
    unit = Unit(key="label", text=plain, cites=_ids(cites))
    cited_only = pack.model_copy(
        update={"title_hint": ""}
    )  # a label is checked against the cites alone
    if plain and not verify.check_units([unit], cited_only) and not style.violations(plain):
        return plain
    return FALLBACK_LABEL


# --------------------------------------------------------------- top story
def _parse_top(raw: Any) -> dict[str, Any] | None:
    if not isinstance(raw, dict):
        return None
    title = _text(raw.get("title"), TITLE_CHARS)
    if not title:
        return None
    points: list[dict[str, Any]] = []
    for entry in _list(raw.get("points")):
        if not isinstance(entry, dict):
            continue
        label, text = _text(entry.get("label"), LABEL_CHARS), _text(entry.get("text"), POINT_CHARS)
        if label and text:
            points.append(
                {"label": label, "text": text, "cites": _cite_numbers(entry.get("cites"))}
            )
        if len(points) == MAX_POINTS:
            break
    return {"title": title, "points": points}


def _fix_top(draft: dict[str, Any], key: str, entry: dict[str, Any]) -> bool:
    if key == "title":
        text = _text(entry.get("text"), TITLE_CHARS)
        if text:
            draft["title"] = text
        return bool(text)
    match = re.fullmatch(r"p(\d+)", key)
    index = int(match.group(1)) - 1 if match else -1
    text = _text(entry.get("text"), POINT_CHARS)
    if not text or not 0 <= index < len(draft["points"]):
        return False
    label = _text(entry.get("label"), LABEL_CHARS) or draft["points"][index]["label"]
    draft["points"][index] = {
        "label": label,
        "text": text,
        "cites": _cite_numbers(entry.get("cites")),
    }
    return True


def _top_units(draft: dict[str, Any]) -> list[Unit]:
    units = [Unit(key="title", text=draft["title"], is_title=True)]
    units += [
        Unit(key=f"p{i}", text=p["text"], cites=_ids(p["cites"]))
        for i, p in enumerate(draft["points"], start=1)
    ]
    return units


async def write_top(
    pack: Pack, *, llm: LLMClient, notes: list[str] | None = None
) -> IssueItem | None:
    """A top story with two to four verified points, or a one-line brief when fewer survive.

    None when no usable draft or title could be had.
    """
    result = await _verified_draft(
        llm,
        pack,
        stage=STAGE_TOP,
        prompt=_prompt(STORY_WRITE, _pack_data(pack)),
        schema=_TOP_SCHEMA,
        parse=_parse_top,
        units_of=_top_units,
        apply_fix=_fix_top,
        notes=notes,
    )
    if result is None:
        return None
    draft, problems = result
    if "title" in problems:
        return None
    kept = [p for i, p in enumerate(draft["points"], start=1) if f"p{i}" not in problems]
    if len(kept) < MIN_POINTS:
        return IssueItem(
            rank=0,
            event_id=pack.event_id,
            kind="brief",
            title=cut(draft["title"], BRIEF_CHARS),
            sources=pack.sources,
            meta=pack.meta,
        )
    cites = list(dict.fromkeys(c for p in kept for c in _ids(p["cites"])))
    return IssueItem(
        rank=0,
        event_id=pack.event_id,
        kind="top",
        title=draft["title"],
        points=[
            Point(
                label=_clean_label(p["label"], p["cites"], pack),
                text=p["text"],
                cites=_ids(p["cites"]),
            )
            for p in kept
        ],
        sources=pack.sources,
        meta=pack.meta,
        cites=cites,
    )


# -------------------------------------------------------------------- lead
def _parse_cited(entry: Any, cap: int) -> dict[str, Any] | None:
    if not isinstance(entry, dict):
        return None
    text = _text(entry.get("text"), cap)
    return {"text": text, "cites": _cite_numbers(entry.get("cites"))} if text else None


def _parse_lead(raw: Any, *, check_length: bool = True) -> dict[str, Any] | None:
    if not isinstance(raw, dict):
        return None
    title = _text(raw.get("title"), TITLE_CHARS)
    headline = " ".join(_text(raw.get("headline"), TITLE_CHARS).split()[:HEADLINE_WORDS])
    entries = _list(raw.get("paragraphs"))
    paragraphs = [p for e in entries if (p := _parse_cited(e, PARAGRAPH_CHARS))][:MAX_PARAGRAPHS]
    words = sum(len(p["text"].split()) for p in paragraphs)
    in_bounds = not check_length or LEAD_WORDS_MIN <= words <= LEAD_WORDS_MAX
    if not title or not headline or not in_bounds:
        return None
    return {
        "headline": headline,
        "title": title,
        "paragraphs": paragraphs,
        "caveat": _parse_cited(raw.get("caveat"), PARAGRAPH_CHARS),
    }


def _fix_lead(draft: dict[str, Any], key: str, entry: dict[str, Any]) -> bool:
    if key in ("headline", "title"):
        text = _text(entry.get("text"), TITLE_CHARS)
        if key == "headline":
            text = " ".join(text.split()[:HEADLINE_WORDS])
        if text:
            draft[key] = text
        return bool(text)
    cited = _parse_cited(entry, PARAGRAPH_CHARS)
    if cited is None:
        return False
    if key == "caveat":
        draft["caveat"] = cited
        return True
    match = re.fullmatch(r"para(\d+)", key)
    index = int(match.group(1)) - 1 if match else -1
    if not 0 <= index < len(draft["paragraphs"]):
        return False
    draft["paragraphs"][index] = cited
    return True


def _lead_units(draft: dict[str, Any]) -> list[Unit]:
    units = [
        Unit(key="headline", text=draft["headline"], is_title=True),
        Unit(key="title", text=draft["title"], is_title=True),
    ]
    units += [
        Unit(key=f"para{i}", text=p["text"], cites=_ids(p["cites"]))
        for i, p in enumerate(draft["paragraphs"], start=1)
    ]
    if draft["caveat"]:
        units.append(
            Unit(key="caveat", text=draft["caveat"]["text"], cites=_ids(draft["caveat"]["cites"]))
        )
    return units


async def _lead_candidate(
    pack: Pack,
    llm: LLMClient,
    notes: list[str] | None,
    reasons: Counter[str] | None = None,
) -> dict[str, Any] | None:
    """One verified lead draft, or None; `reasons` counts why a draft was lost.

    Reasons: `length` (outside the word bound as written), `verification` (the title, or all
    but one paragraph, failed the checks) and `unusable` (no reply, or a reply that could not
    be read).
    """
    why: list[str] = []

    def parse(raw: Any) -> dict[str, Any] | None:
        draft = _parse_lead(raw, check_length=False)
        if draft is None:
            return None
        words = sum(len(p["text"].split()) for p in draft["paragraphs"])
        if not LEAD_WORDS_MIN <= words <= LEAD_WORDS_MAX:
            why.append("length")
            return None
        return draft

    def lost(reason: str) -> None:
        if reasons is not None:
            reasons[reason] += 1

    result = await _verified_draft(
        llm,
        pack,
        stage=STAGE_LEAD,
        prompt=_prompt(LEAD_WRITE, _pack_data(pack)),
        schema=_LEAD_SCHEMA,
        parse=parse,
        units_of=_lead_units,
        apply_fix=_fix_lead,
        notes=notes,
    )
    if result is None:
        lost(why[0] if why else "unusable")
        return None
    draft, problems = result
    if "title" in problems:
        lost("verification")
        return None
    if "headline" in problems:
        draft = {**draft, "headline": draft["title"]}
    paragraphs = [
        p for i, p in enumerate(draft["paragraphs"], start=1) if f"para{i}" not in problems
    ]
    if len(paragraphs) < MIN_PARAGRAPHS:
        lost("verification")
        return None
    caveat = None if "caveat" in problems else draft["caveat"]
    return {**draft, "paragraphs": paragraphs, "caveat": caveat}


async def _judge(
    pack: Pack, survivors: list[dict[str, Any]], llm: LLMClient, notes: list[str] | None
) -> int:
    data = {
        "sentences": _pack_data(pack)["sentences"],
        "drafts": [
            {
                "n": n,
                "headline": d["headline"],
                "title": d["title"],
                "paragraphs": [p["text"] for p in d["paragraphs"]],
            }
            for n, d in enumerate(survivors, start=1)
        ],
    }
    raw = await _ask(llm, _prompt(LEAD_JUDGE, data), STAGE_JUDGE, _JUDGE_SCHEMA)
    best = raw.get("best") if isinstance(raw, dict) else None
    if isinstance(best, int) and not isinstance(best, bool) and 1 <= best <= len(survivors):
        return best - 1
    _note(notes, "judge_unavailable")
    return 0


async def write_lead(
    pack: Pack,
    *,
    llm: LLMClient,
    candidates: int = 3,
    notes: list[str] | None = None,
    reasons: Counter[str] | None = None,
) -> tuple[IssueItem, str] | None:
    """The lead item and the issue headline, or None when no candidate survives verification.

    `reasons` collects, per lost candidate, why it was lost (`length`, `verification`,
    `unusable`).

    Candidates are written concurrently and verified one by one; two or more survivors go to
    the judge.
    """
    drafts = await gather(_lead_candidate(pack, llm, notes, reasons) for _ in range(candidates))
    survivors = [d for d in drafts if d is not None]
    if not survivors:
        return None
    chosen = (
        survivors[0]
        if len(survivors) == 1
        else survivors[await _judge(pack, survivors, llm, notes)]
    )
    cites = [c for p in chosen["paragraphs"] for c in _ids(p["cites"])]
    caveat = chosen["caveat"]
    if caveat:
        cites += _ids(caveat["cites"])
    item = IssueItem(
        rank=0,
        event_id=pack.event_id,
        kind="lead",
        title=chosen["title"],
        paragraphs=[p["text"] for p in chosen["paragraphs"]],
        caveat=caveat["text"] if caveat else "",
        reason=pack.prior,
        sources=pack.sources,
        meta=pack.meta,
        cites=list(dict.fromkeys(cites)),
    )
    return item, chosen["headline"]


# ------------------------------------------------------------------ briefs
def _brief_rows(
    packs: list[Pack], numbers: list[int], fixes: dict[int, list[str]]
) -> list[dict[str, Any]]:
    rows = []
    for n in numbers:
        pack = packs[n - 1]
        row: dict[str, Any] = {
            "n": n,
            "event": pack.title_hint,
            "sentences": [
                {"n": int(s.id[1:]), "text": s.text} for s in pack.sentences[:BRIEF_SENTENCES_SHOWN]
            ],
        }
        if n in fixes:
            row["fix"] = fixes[n]
        rows.append(row)
    return rows


def _parse_briefs(raw: Any, allowed: list[int]) -> dict[int, dict[str, Any]]:
    found: dict[int, dict[str, Any]] = {}
    for entry in _list(raw.get("items") if isinstance(raw, dict) else None):
        if not isinstance(entry, dict):
            continue
        n = entry.get("n")
        title = _text(entry.get("title"), BRIEF_CHARS)
        if (
            isinstance(n, int)
            and not isinstance(n, bool)
            and n in allowed
            and n not in found
            and title
        ):
            found[n] = {"title": title, "cites": _cite_numbers(entry.get("cites"))}
    return found


def _brief_item(pack: Pack, title: str, cites: list[int]) -> IssueItem:
    return IssueItem(
        rank=0,
        event_id=pack.event_id,
        kind="brief",
        title=title,
        sources=pack.sources,
        meta=pack.meta,
        cites=_ids(cites),
    )


async def _write_brief_chunk(
    packs: list[Pack], llm: LLMClient, notes: list[str] | None
) -> dict[str, IssueItem]:
    out: dict[str, IssueItem] = {}
    numbers: list[int] = []
    for n, pack in enumerate(packs, start=1):
        if pack.sentences:
            numbers.append(n)
        elif not style.violations(pack.title_hint) and pack.title_hint.strip():
            # Nothing to cite: the event's own title is all there is to say.
            out[pack.event_id] = _brief_item(pack, cut(pack.title_hint, BRIEF_CHARS), [])
    if not numbers:
        return out

    async def attempt(
        ask: list[int], fixes: dict[int, list[str]]
    ) -> tuple[dict[int, dict[str, Any]], dict[int, list[str]]]:
        prompt = _prompt(BRIEF_WRITE, _brief_rows(packs, ask, fixes))
        raw = await _ask(llm, prompt, STAGE_BRIEF, _BRIEF_SCHEMA)
        drafts = _parse_briefs(raw, ask) if raw is not None else {}
        checked = await gather(
            (
                problems_of(
                    [Unit(key="brief", text=d["title"], cites=_ids(d["cites"]))],
                    packs[n - 1],
                    llm,
                    notes,
                )
                for n, d in drafts.items()
            )
        )
        failed = {n: p["brief"] for n, p in zip(drafts, checked, strict=True) if p}
        return drafts, failed

    drafts, failed = await attempt(numbers, {})
    good = {n: d for n, d in drafts.items() if n not in failed}
    redo = [n for n in numbers if n not in good]
    if redo:
        again, failed_again = await attempt(redo, failed)
        good.update({n: d for n, d in again.items() if n not in failed_again})
    for n, draft in good.items():
        out[packs[n - 1].event_id] = _brief_item(packs[n - 1], draft["title"], draft["cites"])
    return out


async def write_briefs(
    packs: list[Pack], *, llm: LLMClient, notes: list[str] | None = None
) -> dict[str, IssueItem]:
    """One-line briefs by event id, twelve events to a call; events that cannot be written are absent."""
    out: dict[str, IssueItem] = {}
    for start in range(0, len(packs), BRIEFS_PER_CALL):
        out.update(await _write_brief_chunk(packs[start : start + BRIEFS_PER_CALL], llm, notes))
    return out

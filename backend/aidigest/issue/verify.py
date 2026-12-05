"""Check written text against the source sentences it cites.

`check_units` is code only: every unit must cite sentences that exist, and every number
and name it uses must occur in them. `check_support` asks the model whether what is left
is actually supported by the cited sentences.
"""

from __future__ import annotations

import json
import re
from decimal import Decimal, InvalidOperation
from typing import Any, Literal

import httpx
from pydantic import BaseModel, Field

from aidigest.issue.evidence import Pack, Sentence
from aidigest.issue.prompts import CLAIM_VERIFY, load_prompt
from aidigest.llm.base import LLMClient
from aidigest.llm.errors import is_transient

STAGE = "claim_verify"

FailureReason = Literal["no_citation", "unknown_citation", "number", "name", "unsupported"]


class Unit(BaseModel):
    """One sentence, point, title or reason to check.

    A title carries no citations: set `is_title` and it is checked against every primary
    and report sentence in the pack instead. `lenient_start` skips a plain capitalised first
    word when checking names.
    """

    key: str
    text: str
    cites: list[str] = Field(default_factory=list)
    is_title: bool = False
    # Free-form text (a reason, say) may open with an ordinary capitalised word such as a
    # verb; do not take the first word for a name.
    lenient_start: bool = False


class Failure(BaseModel):
    key: str
    reason: FailureReason
    detail: str = ""


class SupportCheckUnavailable(RuntimeError):
    """The model's support check gave no usable answer (unusable reply or HTTP failure).

    The units it covered are neither confirmed nor refuted; the caller treats the step as
    degraded and carries on with the code-checked failures only. Budget and configuration
    errors are not wrapped: they propagate unchanged.
    """


# ------------------------------------------------------------ text helpers
_CURRENCY = "$€£¥₹₩₽₺₪฿₫₴₦"
_DASHES = "‐‑‒–—−"
_CURRENCY_CODES = frozenset("usd eur gbp jpy cny inr cad aud chf krw rub".split())
_UNICODE_SPACES = re.compile(r"[    ]")
_TOKEN = re.compile(r"[^\W_]+(?:[-.][^\W_]+)*")
_QUANTITY_TOKEN = re.compile(
    r"\d+(?:\.\d+)?(?:billion|million|trillion|thousand|percent|bn|mn|[bmtk])?", re.IGNORECASE
)
_ORDINAL = re.compile(r"\d(?:st|nd|rd|th)", re.IGNORECASE)
_DOTTED_VERSION = re.compile(r"\d+(?:\.\d+){2,}")


def _flatten(text: str) -> str:
    """Typographic dashes and spaces replaced by plain ones."""
    for dash in _DASHES:
        text = text.replace(dash, "-")
    return _UNICODE_SPACES.sub(" ", text)


_SUPERSCRIPTS = "\u2070\u00b9\u00b2\u00b3\u2074\u2075\u2076\u2077\u2078\u2079"
_EXPONENT_SIGNS = "\u207b\u207a-+\u2212"
_EXP_DIGITS = str.maketrans(_SUPERSCRIPTS, "0123456789")
_POWER = rf"(?:\^\s*(?P<e1>[-+\u2212]?\d+)|(?P<e2>[{_SUPERSCRIPTS}\u207b\u207a]+))"
_TIMES_TEN = re.compile(
    rf"(?<![\w.])(?P<m>\d[\d,]*(?:\.\d+)?)\s*[\u00d7x*]\s*10\s*{_POWER}", re.IGNORECASE
)
_POWER_OF_TEN = re.compile(rf"(?<![\w.^])10\s*{_POWER}")
_SCIENTIFIC = re.compile(r"(?<![\w.])(?P<m>\d+(?:\.\d+)?)[eE](?P<e1>[-+]?\d{1,3})(?![\w])")
_MAX_EXPONENT = 60


def _exponent(match: re.Match[str]) -> int | None:
    raw = match.group("e1") or match.group("e2").translate(_EXP_DIGITS)
    raw = raw.replace("\u207b", "-").replace("\u207a", "+").replace("\u2212", "-")
    try:
        return int(raw)
    except ValueError:
        return None


def _expand_exponents(text: str) -> str:
    """`10\u00b2\u2075`, `10^25`, `1e25`, `3\u00d710^8` and `3 \u00d7 10\u2078` written out as plain digits."""

    def expand(match: re.Match[str]) -> str:
        exponent = _exponent(match)
        mantissa = match.groupdict().get("m")
        if exponent is None or abs(exponent) > _MAX_EXPONENT:
            return match.group(0)
        value = Decimal((mantissa or "1").replace(",", "")) * Decimal(10) ** exponent
        return format(value.normalize(), "f")

    for pattern in (_TIMES_TEN, _POWER_OF_TEN, _SCIENTIFIC):
        text = pattern.sub(expand, text)
    return text


def _has_letter_and_digit(part: str) -> bool:
    return any(c.isalpha() for c in part) and any(c.isdigit() for c in part)


def _name_kind(token: str) -> bool:
    """Whether a token (words, digits, `-` and `.`) is a name rather than a plain figure or word.

    Model-style tokens (`Qwen4-35B-A3B`, `GPT-6.2`, `R2`, `v4.1`) and dotted versions with two
    or more dots are names, taken whole. Plain quantities (`35B`, `3.5`), one-digit ordinals and
    compounds of quantities and lowercase words (`12B-parameter`) are not.
    """
    if _DOTTED_VERSION.fullmatch(token):
        return True
    if any(c.isdigit() and not c.isdecimal() for c in token):
        return True  # a superscript or subscript digit: `n\u00b2`, `H\u2082O`
    if not any(c.isdigit() for c in token):
        return False
    if _QUANTITY_TOKEN.fullmatch(token) or _ORDINAL.fullmatch(token):
        return False
    parts = token.split("-")
    if any(p.isalpha() and any(c.isupper() for c in p) for p in parts):
        return True
    return any(
        _has_letter_and_digit(p) and not _QUANTITY_TOKEN.fullmatch(p) and not _ORDINAL.fullmatch(p)
        for p in parts
    )


# ----------------------------------------------------------------- numbers
_MAGNITUDE_WORDS = r"billion|million|trillion|thousand|percent|bn|mn"
_NUMBER = re.compile(
    rf"""(?<![\w.])(?:(?P<cur>[{_CURRENCY}])\s?)?(?P<num>\d[\d,]*(?:\.\d+)?)
        (?:(?P<gap>\s?)(?P<suffix>{_MAGNITUDE_WORDS}|[BMTKbmtk]|%)(?![^\W_]))?""",
    re.IGNORECASE | re.VERBOSE,
)
_RANGE = re.compile(
    rf"""(?P<a>\d[\d,]*(?:\.\d+)?)(?P<sep>\s?(?:-|to)\s?)(?P<cur>[{_CURRENCY}]?)
        (?P<b>\d[\d,]*(?:\.\d+)?)(?P<suffix>\s?(?:{_MAGNITUDE_WORDS}|[BMTKk](?![^\W_])|%))""",
    re.IGNORECASE | re.VERBOSE,
)
_EXPONENTS = {
    "billion": 9, "bn": 9, "b": 9, "million": 6, "mn": 6, "m": 6,
    "trillion": 12, "t": 12, "thousand": 3, "k": 3,
}  # fmt: skip


def _prepare_for_numbers(text: str) -> str:
    """Text in which names are blanked and ranges and compounds are opened up."""
    text = _expand_exponents(_flatten(text)).replace("/", " ")

    def open_range(match: re.Match[str]) -> str:
        suffix = match.group("suffix")
        letter = len(suffix.strip()) == 1 and suffix.strip().isalpha()
        before = text[match.start() - 1] if match.start() else ""
        spaced = match.group("sep") != "-"
        word = re.search(r"([^\W\d_]+)\s*$", text[: match.start()])
        named = (
            bool(word)
            and word is not None
            and _plain_word(word.group(1))
            and (word.group(1).lower() not in _SENTENCE_OPENERS)
        )
        # `Llama 3-70B` is a name; `$3-5B`, `3 to 5B` and `2-3B models` are ranges.
        if letter and named and not (before in _CURRENCY or spaced):
            return match.group(0)
        return f"{match.group('a')}{suffix}{match.group('sep')}{match.group('cur')}{match.group('b')}{suffix}"

    text = _RANGE.sub(open_range, text)

    def swap(match: re.Match[str]) -> str:
        token = match.group(0)
        if _name_kind(token) or _ORDINAL.fullmatch(token):
            return " "
        return token.replace("-", " ")

    return _TOKEN.sub(swap, text)


def _canonical(num: str, suffix: str | None, *, has_currency: bool, attached: bool) -> str | None:
    try:
        value = Decimal(num.replace(",", "").rstrip(","))
    except InvalidOperation:
        return None
    tag = ""
    if suffix:
        low = suffix.lower()
        if low in ("%", "percent"):
            tag = "pct"
        elif len(suffix) == 1 and not (
            suffix in "BMTKk" or has_currency or (attached and suffix in "bt")
        ):
            pass  # `5m` and `5 b` are not magnitudes; `7b` and `12k` are, and `$5m` is
        elif low in _EXPONENTS:
            value *= Decimal(10) ** _EXPONENTS[low]
    digits = format(value.normalize(), "f")
    if "." in digits:
        digits = digits.rstrip("0").rstrip(".")
    return f"{digits}{tag}"


def numbers(text: str) -> set[str]:
    """Figures in `text` as canonical strings of their full value, `pct` marking a percentage.

    `$3B`, `$3 billion` and `$3,000,000,000` agree; so do `100K` and `100,000`, `$300m` and
    `$300 million`, `95%` and `95 percent`. Currency signs do not take part. A range gives both
    ends, a percentage sign after the second end applying to the first. Years from 1990 to 2100,
    one-digit ordinals, dotted versions and figures inside model-style tokens are not figures;
    names() checks those whole.
    """
    found: set[str] = set()
    for match in _NUMBER.finditer(_prepare_for_numbers(text)):
        suffix, raw = match.group("suffix"), match.group("num")
        if not suffix and not match.group("cur") and re.fullmatch(r"\d{4}", raw):
            if 1990 <= int(raw) <= 2100:
                continue
        canonical = _canonical(
            raw, suffix, has_currency=bool(match.group("cur")), attached=not match.group("gap")
        )
        if canonical is not None:
            found.add(canonical)
    return found


# ------------------------------------------------------------------- names
_SENTENCE_OPENERS = frozenset(
    """
    the a an this that these those it its in on at for with after before while when where why
    how what which who whom whose as by from to of and but or so yet if then there here they
    them their he she his her we our you your i me my one ones both either neither each every
    any some many most several few all another other such no not none more less much
    also today yesterday tomorrow tonight however meanwhile still even only now since because
    although though unlike like during over under between across among amid against along
    around behind beside beyond despite except inside outside near onto into out up down off
    again further once per via within without about above below toward towards until upon
    according following ahead elsewhere whether rather instead than too very just
    first second third fourth fifth last next previous latest new recent early earlier late
    later soon often sometimes usually typically generally always never already ever
    two three four five six seven eight nine ten
    are is was were be been being has have had do does did can could may might must shall
    will would should
    separately notably overall additionally furthermore moreover similarly likewise finally
    thus therefore consequently importantly interestingly reportedly apparently previously
    recently currently initially ultimately eventually specifically crucially historically
    officially publicly privately essentially basically otherwise indeed
    surprisingly unfortunately fortunately hopefully ideally mostly largely partly partially
    developers users researchers critics analysts benchmarks benchmark pricing engineers
    customers companies firms investors experts scientists observers reviewers testers people
    others teams community readers owners buyers sellers authors vendors providers analysis
    results details reports sources competitors rivals regulators lawmakers
    independent open-source commercial public private local global
    """.split()
)
_SENTENCE_END = re.compile(r"[.!?][\"'”’)\]]*\s+$")


def _plain_word(token: str) -> bool:
    return (
        not any(c.isdigit() for c in token)
        and token[0].isupper()
        and not any(c.isupper() for c in token[1:])
    )


def names(text: str, *, skip_first: bool = False) -> set[str]:
    """Capitalised or mixed-case words and model-style tokens, taken whole.

    Months and weekdays count. A plain capitalised word at the start of a sentence does not
    when its lower-case form is in a short list of sentence openers and generic nouns. Plain
    figures (`35B`), one-digit ordinals, currency codes and short plain words do not count;
    letter-and-digit tokens of two characters or more (`R2`, `o3`) and dotted versions do. With
    `skip_first`, a plain capitalised first word is not taken for a name.
    """
    text = _expand_exponents(_flatten(text))
    found: set[str] = set()
    for match in _TOKEN.finditer(text):
        token = match.group(0)
        lowered = token.lower()
        if lowered in _CURRENCY_CODES:
            continue
        if any(c.isdigit() for c in token):
            if _name_kind(token) and len(token) >= 2:
                found.add(token)
            continue
        if "." in token:
            parts = token.split(".")
            # `U.S` and `e.g` are abbreviations; `X.AI`, `Character.AI` and `Node.js` are names.
            if all(len(part) == 1 for part in parts) or not any(
                part[0].isupper() or any(c.isupper() for c in part[1:]) for part in parts
            ):
                continue
            found.add(token)
            continue
        if len(token) < 3:
            continue
        if not (token[0].isupper() or any(c.isupper() for c in token[1:])):
            continue
        if _plain_word(token):
            if skip_first and match.start() == 0:
                continue
            at_start = match.start() == 0 or bool(_SENTENCE_END.search(text[: match.start()]))
            if at_start and lowered in _SENTENCE_OPENERS:
                continue
        found.add(token)
    return found


def _fold(text: str) -> str:
    """Lower case, with hyphens and runs of white space alike."""
    return " ".join(_flatten(text).lower().replace("-", " ").split())


def _occurs(name: str, haystack: str) -> bool:
    return bool(re.search(rf"(?<!\w){re.escape(_fold(name))}(?!\w)", _fold(haystack)))


# ------------------------------------------------------------- code checks
def check_units(units: list[Unit], pack: Pack) -> list[Failure]:
    """Failures found by code alone, in unit order, one per failing reason."""
    by_id = {s.id: s for s in pack.sentences}
    evidence_text = " ".join(s.text for s in pack.sentences if s.kind in ("primary", "report"))
    failures: list[Failure] = []
    for unit in units:
        if unit.is_title:
            cited = evidence_text
            hint = ""
        else:
            if not unit.cites:
                failures.append(Failure(key=unit.key, reason="no_citation"))
                continue
            unknown = [c for c in unit.cites if c not in by_id]
            if unknown:
                failures.append(
                    Failure(key=unit.key, reason="unknown_citation", detail=", ".join(unknown))
                )
                continue
            cited = " ".join(by_id[c].text for c in unit.cites)
            hint = pack.title_hint
        have_numbers = numbers(cited)
        missing_numbers = sorted(numbers(unit.text) - have_numbers)
        if missing_numbers:
            failures.append(
                Failure(key=unit.key, reason="number", detail=", ".join(missing_numbers))
            )
        haystack = f"{cited} {hint}"
        missing_names = sorted(
            n for n in names(unit.text, skip_first=unit.lenient_start) if not _occurs(n, haystack)
        )
        if missing_names:
            failures.append(Failure(key=unit.key, reason="name", detail=", ".join(missing_names)))
    return failures


# ----------------------------------------------------------- model check
_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {"unsupported": {"type": "array", "items": {"type": "integer"}}},
    "required": ["unsupported"],
}


def json_block(payload: Any) -> str:
    """JSON for the prompt in which `<`, `>` and `&` are escaped, so text cannot close a block."""
    text = json.dumps(payload, ensure_ascii=True, separators=(",", ":"))
    return text.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")


def _prompt(sent: list[tuple[Unit, list[Sentence]]]) -> str:
    rows = [
        {
            "n": n,
            "claim": unit.text,
            "evidence": [{"id": s.id, "kind": s.kind, "text": s.text} for s in cited],
        }
        for n, (unit, cited) in enumerate(sent, start=1)
    ]
    return f"{load_prompt(CLAIM_VERIFY)}\n\nDATA\n{json_block(rows)}\n"


async def check_support(units: list[Unit], pack: Pack, *, llm: LLMClient) -> list[Failure]:
    """Units the model judges not supported by their cited sentences.

    Only units that pass `check_units` and carry citations are sent. The reply lists claim
    numbers (1-based, in the order sent); anything out of range or not an integer is ignored.

    Raises `SupportCheckUnavailable` when the reply is unusable or the call fails over HTTP.
    `BudgetExceeded`, a missing stage and other configuration errors propagate.
    """
    failed = {f.key for f in check_units(units, pack)}
    by_id = {s.id: s for s in pack.sentences}
    sent = [
        (unit, [by_id[c] for c in unit.cites])
        for unit in units
        if not unit.is_title and unit.cites and unit.key not in failed
    ]
    if not sent:
        return []
    try:
        result = await llm.generate_detailed(_prompt(sent), stage=STAGE, json_schema=_SCHEMA)
    except (httpx.HTTPError, json.JSONDecodeError) as exc:
        if not is_transient(exc):
            raise  # a rejected request or a bad key stops the run
        if isinstance(exc, json.JSONDecodeError):
            # The client could not read the HTTP body as JSON.
            raise SupportCheckUnavailable("support check response body is not JSON") from None
        raise SupportCheckUnavailable(f"support check failed: {type(exc).__name__}") from None
    try:
        payload = json.loads(result.text)
    except (json.JSONDecodeError, TypeError):
        raise SupportCheckUnavailable("support check reply is not JSON") from None
    flagged = payload.get("unsupported") if isinstance(payload, dict) else None
    if not isinstance(flagged, list):
        raise SupportCheckUnavailable("support check reply has no 'unsupported' list")
    out: list[Failure] = []
    seen: set[int] = set()
    for n in flagged:
        if isinstance(n, bool) or not isinstance(n, int) or not 1 <= n <= len(sent) or n in seen:
            continue
        seen.add(n)
        out.append(Failure(key=sent[n - 1][0].key, reason="unsupported"))
    return out

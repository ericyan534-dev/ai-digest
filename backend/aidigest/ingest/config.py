"""The source registry file: which sources exist and the policy attached to each.

`sources.yaml` is the single place sources are declared. Each entry names an
adapter `kind`, its family, and the policy the rest of the pipeline reads
(critical for health alerts, aggregator for pool exclusion, public and
max_quote_chars for what may be reproduced in a published digest).
"""

from __future__ import annotations

import os
import re
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, ValidationError, field_validator, model_validator

from aidigest.models import Family

DEFAULT_PATH = Path(__file__).resolve().parents[2] / "sources.yaml"

Kind = Literal[
    "hn",
    "arxiv",
    "hf_papers",
    "openreview",
    "rss",
    "sitemap",
    "github_releases",
    "hf_trending",
    "lobsters",
    "arctic_shift",
]

# Params an entry of this kind cannot work without.
REQUIRED_PARAMS: dict[str, tuple[str, ...]] = {
    "rss": ("url",),
    "sitemap": ("url", "include"),
    "github_releases": ("repos",),
    "lobsters": ("tags",),
    "arctic_shift": ("subreddits",),
}


class SourceConfigError(ValueError):
    """The sources file is malformed; the message names the offending entry."""


class SourceSpec(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str
    kind: Kind
    family: Family
    enabled: bool = True
    critical: bool = False
    authority: float = 0.5
    aggregator: bool = False
    # A curated headline feed whose entries point at the articles they are about:
    # each entry becomes that article, and counts as pickup for its event.
    discovery: bool = False
    public: bool = True
    max_quote_chars: int = 280
    terms: str = ""
    params: dict[str, Any] = {}
    # A regular expression (matched case-insensitively at the start of the title)
    # marking the round-up posts of a source that also publishes other writing.
    recap_title: str | None = None

    @field_validator("recap_title")
    @classmethod
    def _valid_pattern(cls, value: str | None) -> str | None:
        if value is not None:
            try:
                _compiled(value)
            except re.error as exc:
                raise ValueError(f"not a valid regular expression: {exc}") from exc
        return value

    @model_validator(mode="after")
    def _not_both(self) -> SourceSpec:
        if self.aggregator and self.discovery:
            raise ValueError("a source cannot be both aggregator and discovery")
        return self

    def is_recap_title(self, title: str) -> bool:
        """True when ``title`` is one of this source's round-up posts."""
        return self.recap_title is not None and bool(_compiled(self.recap_title).match(title))


@lru_cache(maxsize=64)
def _compiled(pattern: str) -> re.Pattern[str]:
    return re.compile(pattern, re.IGNORECASE)


def _parse(raw: object, path: Path) -> list[SourceSpec]:
    entries = raw.get("sources") if isinstance(raw, dict) else None
    if not isinstance(entries, list):
        raise SourceConfigError(f"{path}: expected a top-level 'sources' list")
    specs: list[SourceSpec] = []
    seen: set[str] = set()
    for index, entry in enumerate(entries):
        label = entry.get("name") if isinstance(entry, dict) else None
        label = label if isinstance(label, str) and label else f"#{index}"
        try:
            spec = SourceSpec.model_validate(entry)
        except ValidationError as exc:
            problems = "; ".join(
                f"{'.'.join(str(p) for p in e['loc'])}: {e['msg']}" for e in exc.errors()
            )
            raise SourceConfigError(f"source {label!r}: {problems}") from exc
        if spec.name in seen:
            raise SourceConfigError(f"source {spec.name!r}: duplicate name")
        seen.add(spec.name)
        missing = [p for p in REQUIRED_PARAMS.get(spec.kind, ()) if not spec.params.get(p)]
        if missing:
            raise SourceConfigError(
                f"source {spec.name!r}: kind {spec.kind!r} needs param(s) {', '.join(missing)}"
            )
        specs.append(spec)
    return specs


@lru_cache(maxsize=8)
def _load(path: str) -> tuple[SourceSpec, ...]:
    file = Path(path)
    try:
        raw = yaml.safe_load(file.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise SourceConfigError(f"{file}: cannot read sources: {exc}") from exc
    return tuple(_parse(raw, file))


def load_sources(path: str | None = None) -> list[SourceSpec]:
    """Every source in the file (enabled or not), in file order."""
    return list(_load(path or os.environ.get("AIDIGEST_SOURCES") or str(DEFAULT_PATH)))


def source_by_name(name: str) -> SourceSpec | None:
    return next((s for s in load_sources() if s.name == name), None)


def critical_sources() -> frozenset[str]:
    return frozenset(s.name for s in load_sources() if s.critical)


# Health rows written by ingest itself for its enrichment stages; not in the sources file.
FULLTEXT_SOURCE = "fulltext"
DISCUSSION_SOURCE = "discussion"
METRICS_SOURCE = "metrics"
INTERNAL_SOURCES = frozenset({FULLTEXT_SOURCE, DISCUSSION_SOURCE, METRICS_SOURCE})


def monitored_sources() -> frozenset[str]:
    """Names health reporting covers: the sources enabled now, plus the internal rows.

    A source that was disabled or removed keeps its old run history, which must
    neither be listed nor raise alerts.
    """
    return frozenset(s.name for s in load_sources() if s.enabled) | INTERNAL_SOURCES


__all__ = [
    "DISCUSSION_SOURCE",
    "FULLTEXT_SOURCE",
    "INTERNAL_SOURCES",
    "METRICS_SOURCE",
    "SourceConfigError",
    "SourceSpec",
    "critical_sources",
    "load_sources",
    "monitored_sources",
    "source_by_name",
]

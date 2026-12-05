"""The issue document: JSON round trip, rank validation, published schema."""

from __future__ import annotations

import json
from datetime import UTC, date, datetime
from pathlib import Path

import pytest
from pydantic import ValidationError

from aidigest.issue import document
from aidigest.issue.document import (
    IssueDocument,
    IssueItem,
    IssueSection,
    IssueStatus,
    SourceRef,
)

SCHEMA_FILE = Path(document.__file__).parent / "schema" / "issue.v2.json"


def _item(rank: int, kind: str = "top", title: str = "A title") -> IssueItem:
    return IssueItem.model_validate(
        {
            "rank": rank,
            "event_id": f"ev-{rank}",
            "kind": kind,
            "title": title,
            "sources": [SourceRef(url="https://example.com/a", domain="example.com", role="primary")],
        }
    )


def _doc(items_per_section: list[list[IssueItem]], lead: IssueItem | None = None) -> IssueDocument:
    sections = [
        IssueSection(key=key, heading=key.title(), items=items)
        for key, items in zip(["top", "models", "other"][: len(items_per_section)], items_per_section, strict=True)
    ]
    return IssueDocument(
        schema_="aidigest.issue/2",
        id="daily-2026-12-05",
        kind="daily",
        date=date(2026, 12, 5),
        timezone="America/New_York",
        published_at=datetime(2026, 12, 5, 12, 0, tzinfo=UTC),
        headline="A headline",
        tier="notable",
        quiet=False,
        number=7,
        lead=lead,
        sections=sections,
        status=IssueStatus(events_considered=12, sources_used=5),
    )


def test_round_trips_through_json_with_schema_alias() -> None:
    doc = _doc([[_item(2)], [_item(3, "brief")]], lead=_item(1, "lead"))
    data = json.loads(doc.model_dump_json(by_alias=True))
    assert data["schema"] == "aidigest.issue/2"
    assert "schema_" not in data
    again = IssueDocument.model_validate(data)
    assert again == doc
    assert IssueDocument.model_validate(doc.model_dump(by_alias=True)) == doc


def test_validate_ranks_accepts_one_to_n() -> None:
    doc = _doc([[_item(2), _item(3)], [_item(4)]], lead=_item(1, "lead"))
    document.validate_ranks(doc)


def test_validate_ranks_rejects_gap_and_duplicate() -> None:
    gap = _doc([[_item(1), _item(3)]])
    with pytest.raises(ValueError):
        document.validate_ranks(gap)
    dup = _doc([[_item(1), _item(1)]])
    with pytest.raises(ValueError):
        document.validate_ranks(dup)


def test_all_items_lead_first_then_sections_in_rank_order() -> None:
    doc = _doc([[_item(3), _item(2)], [_item(4)]], lead=_item(1, "lead"))
    assert [i.rank for i in document.all_items(doc)] == [1, 2, 3, 4]


def test_committed_schema_matches_model() -> None:
    assert json.loads(SCHEMA_FILE.read_text()) == document.json_schema()
    assert document.json_schema()["properties"]["schema"]["const"] == "aidigest.issue/2"


def test_schema_is_required_in_the_published_schema() -> None:
    schema = document.json_schema()
    assert "schema" in schema["required"]
    assert "schema_" not in schema["properties"]
    with pytest.raises(ValidationError):
        IssueDocument.model_validate({k: v for k, v in _doc([]).to_dict().items() if k != "schema"})


def test_helpers_never_emit_the_attribute_name() -> None:
    doc = _doc([[_item(2)]], lead=_item(1, "lead"))
    assert "schema" in doc.to_dict() and "schema_" not in doc.to_dict()
    assert '"schema_"' not in doc.to_json() and '"schema": "aidigest.issue/2"' in doc.to_json()
    assert IssueDocument.model_validate_json(doc.to_json()) == doc


@pytest.mark.parametrize(
    "good", ["daily-2026-12-05", "weekly-2026-W49"]
)
def test_accepts_good_ids(good: str) -> None:
    IssueDocument.model_validate({**_doc([]).to_dict(), "id": good})


@pytest.mark.parametrize("bad", ["2026-12-05", "daily-2026-12", "weekly-2026-49", "daily-2026-12-05x", ""])
def test_rejects_bad_ids(bad: str) -> None:
    with pytest.raises(ValidationError):
        IssueDocument.model_validate({**_doc([]).to_dict(), "id": bad})


def test_lead_must_be_rank_one() -> None:
    doc = _doc([[_item(1)]], lead=_item(2, "lead"))
    with pytest.raises(ValueError):
        document.validate_ranks(doc)


def test_document_without_a_lead() -> None:
    doc = _doc([[_item(1), _item(2)]], lead=None)
    document.validate_ranks(doc)
    assert doc.to_dict()["lead"] is None
    assert [i.rank for i in document.all_items(doc)] == [1, 2]
    assert IssueDocument.model_validate(doc.to_dict()) == doc


def test_bad_literal_values_are_rejected() -> None:
    data = _doc([]).to_dict()
    for field, value in [("kind", "monthly"), ("tier", "huge"), ("schema", "aidigest.issue/1")]:
        with pytest.raises(ValidationError):
            IssueDocument.model_validate({**data, field: value})
    with pytest.raises(ValidationError):
        _item(1, kind="story")


def test_export_script_output_equals_committed_file() -> None:
    from scripts import export_issue_schema

    assert export_issue_schema.schema_text() == SCHEMA_FILE.read_text()

"""JSON export of an issue document."""

from __future__ import annotations

import json
from pathlib import Path

import jsonschema

from aidigest.issue import document
from aidigest.issue.document import IssueDocument
from aidigest.render import export
from tests.test_render_email import doc, full_doc


def test_export_round_trips_and_validates() -> None:
    d = full_doc()
    text = export.issue_json(d)
    data = json.loads(text)
    jsonschema.validate(data, document.json_schema())
    committed = json.loads(
        Path(document.__file__).parent.joinpath("schema", "issue.v2.json").read_text(encoding="utf-8")
    )
    jsonschema.validate(data, committed)
    assert data["schema"] == "aidigest.issue/2"
    assert IssueDocument.model_validate(data) == d
    assert text.endswith("\n") and '\n  "' in text


def test_export_is_stable_and_utf8() -> None:
    d = doc(None, [], headline="Café")
    assert export.issue_json(d) == export.issue_json(d)
    assert "Café" in export.issue_json(d)
    keys = list(json.loads(export.issue_json(d)))
    assert keys == sorted(keys)


def test_write_issue_writes_both_files(tmp_path: Path) -> None:
    d = full_doc()
    path = export.write_issue(d, tmp_path / "out")
    assert path == tmp_path / "out" / f"{d.id}.json"
    assert path.read_text(encoding="utf-8") == (tmp_path / "out" / "latest.json").read_text(
        encoding="utf-8"
    )
    assert IssueDocument.model_validate_json(path.read_text(encoding="utf-8")) == d

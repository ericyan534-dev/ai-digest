"""Export an issue document as JSON."""

from __future__ import annotations

from pathlib import Path

from aidigest.issue.document import IssueDocument


def issue_json(doc: IssueDocument) -> str:
    """The document as JSON: published field names, sorted keys, two-space indent, UTF-8 text."""
    return doc.to_json()


def write_issue(doc: IssueDocument, out_dir: Path) -> Path:
    """Write `<id>.json` and `latest.json` into `out_dir`; returns the path of `<id>.json`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    body = issue_json(doc)
    path = out_dir / f"{doc.id}.json"
    path.write_text(body, encoding="utf-8")
    (out_dir / "latest.json").write_text(body, encoding="utf-8")
    return path

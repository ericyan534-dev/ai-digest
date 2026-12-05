"""Rewrite the committed issue JSON schema from the model.

Run from `backend/`: `python -m scripts.export_issue_schema`.
"""

from __future__ import annotations

import json
from pathlib import Path

from aidigest.issue import document

SCHEMA_FILE = Path(document.__file__).parent / "schema" / "issue.v2.json"


def schema_text() -> str:
    return json.dumps(document.json_schema(), indent=2, sort_keys=True) + "\n"


def main() -> None:
    SCHEMA_FILE.write_text(schema_text())
    print(f"wrote {SCHEMA_FILE}")


if __name__ == "__main__":
    main()

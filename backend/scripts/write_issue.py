"""Write and store the issue for a ranked day, and save a copy of its JSON.

    python -m scripts.write_issue --date 2026-12-05

Reads the ranked day stored for `daily-<date>`, writes the issue, stores the document on
its issue row and writes `out/issues/daily-<date>.json`. Uses the configured database,
which must be local unless AIDIGEST_ALLOW_REMOTE_DB=1, and calls the model.
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

from aidigest.db.repo import get_repo
from aidigest.devdb import require_local_db
from aidigest.issue import assemble
from aidigest.issue.document import IssueDocument
from aidigest.llm.factory import get_llm
from scripts._common import setup_logging, use_database_ledger

OUT_DIR = Path("out") / "issues"


def summary(doc: IssueDocument) -> str:
    """The headline, the item titles by section and the degraded steps, as text."""
    lines = [f"headline: {doc.headline}"]
    if doc.lead is not None:
        lines.append(f"lead: {doc.lead.rank:02d} {doc.lead.title}")
    for section in doc.sections:
        lines.append(f"{section.heading}:")
        lines += [f"  {item.rank:02d} {item.title}" for item in section.items]
    lines.append(f"degraded: {', '.join(doc.status.degraded) or 'none'}")
    lines.append(f"cost_usd: {doc.cost_usd:.4f}")
    return "\n".join(lines)


async def _main(day: str) -> int:
    require_local_db()
    issue_id = f"daily-{day}"
    repo = await get_repo()
    try:
        doc = await assemble.build_issue(repo, llm=get_llm(), issue_id=issue_id)
        await assemble.save_document(repo, doc)
    finally:
        await repo.close()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / f"{issue_id}.json"
    path.write_text(doc.to_json(), encoding="utf-8")
    print(summary(doc))
    print(f"wrote {path}")
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description="Write the issue for a ranked day.")
    parser.add_argument("--date", required=True, help="issue date, YYYY-MM-DD")
    args = parser.parse_args()
    setup_logging()
    use_database_ledger()
    sys.exit(asyncio.run(_main(args.date)))


if __name__ == "__main__":
    main()

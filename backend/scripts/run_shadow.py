"""Run the new pipeline for one day and write its outputs as files.

    python -m scripts.run_shadow --date 2026-12-05
    python -m scripts.run_shadow --date 2026-12-05 --skip facts,assign,consolidate,rank
    python -m scripts.run_shadow --date 2026-12-05 --out out/shadow --send-telegram

Runs facts, assign, consolidate, rank, write and render against the configured database,
which must be local unless AIDIGEST_ALLOW_REMOTE_DB=1, and calls the model. Files go to
`<out>/daily-<date>/`. No email is ever sent; Telegram is sent only with --send-telegram.
Exits 1 when any stage failed.
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from datetime import date
from pathlib import Path

from aidigest.db.repo import get_repo
from aidigest.deliver.telegram_issue import send_issue
from aidigest.devdb import require_local_db
from aidigest.flows import shadow
from aidigest.issue.document import all_items
from aidigest.llm.factory import get_llm
from scripts._common import setup_logging, use_database_ledger

DEFAULT_OUT = Path("out") / "shadow"


def parse_skip(value: str) -> frozenset[str]:
    """Stage names from a comma-separated list, among those that may be skipped."""
    names = frozenset(part.strip() for part in value.split(",") if part.strip())
    unknown = names - set(shadow.SKIPPABLE)
    if unknown:
        raise SystemExit(
            f"cannot skip {', '.join(sorted(unknown))}; choose from {', '.join(shadow.SKIPPABLE)}"
        )
    return names


def format_result(result: shadow.ShadowResult) -> list[str]:
    """One line per stage, the output folder and the total spend."""
    lines = []
    for s in result.stages:
        state = "ok" if s.ok else "FAILED"
        note = s.detail.get("error") or s.detail.get("skipped") or ""
        if not note and s.detail.get("counts"):
            note = ", ".join(f"{k}={v}" for k, v in s.detail["counts"].items())
        lines.append(
            f"{s.name:<12} {state:<6} {s.seconds:>7.1f}s ${s.cost_usd:.4f}  {note}".rstrip()
        )
    skipped = [s.name for s in result.stages if s.ok and s.detail.get("skipped")]
    if skipped:
        lines.append(f"skipped: {', '.join(skipped)}")
    if result.summary_error:
        lines.append(f"summary.json not written: {result.summary_error}")
    lines.append(f"output: {result.out_dir}")
    lines.append(f"total spend: ${sum(s.cost_usd for s in result.stages):.4f}")
    return lines


def unsent_reason(result: shadow.ShadowResult) -> str | None:
    """Why the issue must not go to Telegram, or None when it may."""
    failed = [s.name for s in result.stages if not s.ok]
    if failed:
        return f"{', '.join(failed)} failed"
    if result.document is None or not all_items(result.document):
        return "the issue has no items"
    return None


def exit_code(result: shadow.ShadowResult) -> int:
    return 0 if all(s.ok for s in result.stages) and not result.summary_error else 1


async def _main(day: date, out: Path, skip: frozenset[str], send: bool) -> int:
    require_local_db()
    repo = await get_repo()
    try:
        result = await shadow.run_shadow(repo, llm=get_llm(), day=day, out_root=out, skip=skip)
    finally:
        await repo.close()
    if send:
        reason = unsent_reason(result)
        if reason:
            print(f"telegram: not sent, {reason}")
        elif result.document is not None:
            print(f"telegram: {'sent' if await send_issue(result.document) else 'not sent'}")
    for line in format_result(result):
        print(line)
    return exit_code(result)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the new pipeline for a day in shadow.")
    parser.add_argument("--date", required=True, type=date.fromisoformat, help="YYYY-MM-DD")
    parser.add_argument(
        "--skip", default="", help="comma-separated stages: facts, assign, consolidate, rank"
    )
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="output folder")
    parser.add_argument("--send-telegram", action="store_true")
    args = parser.parse_args()
    skip = parse_skip(args.skip)
    setup_logging()
    use_database_ledger()
    sys.exit(asyncio.run(_main(args.date, args.out, skip, args.send_telegram)))


if __name__ == "__main__":
    main()

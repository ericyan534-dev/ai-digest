"""The scheduled workflow applies migrations before any step that uses the database."""

from __future__ import annotations

from pathlib import Path

import yaml

WORKFLOWS = Path(__file__).resolve().parents[2] / ".github" / "workflows"
DATABASE_STEPS = (
    "scripts.ingest",
    "scripts.run_daily",
    "scripts.run_weekly",
    "scripts.run_nightly",
)


def test_migrations_run_before_the_first_database_step() -> None:
    workflow = yaml.safe_load((WORKFLOWS / "digest.yml").read_text(encoding="utf-8"))
    steps = workflow["jobs"]["pipeline"]["steps"]
    commands = [str(step.get("run", "")) for step in steps]
    migrate = next(i for i, c in enumerate(commands) if "scripts.migrate" in c)
    first = next(i for i, c in enumerate(commands) if any(m in c for m in DATABASE_STEPS))
    assert migrate < first
    assert "if" not in steps[migrate]  # every scheduled job needs the schema


def test_the_migration_script_has_no_local_database_guard() -> None:
    source = (Path(__file__).resolve().parents[1] / "scripts" / "migrate.py").read_text(
        encoding="utf-8"
    )
    assert "require_local_db" not in source


def test_runs_that_migrate_do_so_one_at_a_time() -> None:
    workflow = yaml.safe_load((WORKFLOWS / "digest.yml").read_text(encoding="utf-8"))
    concurrency = workflow["jobs"]["pipeline"]["concurrency"]
    assert concurrency["group"] and concurrency["cancel-in-progress"] is False

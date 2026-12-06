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


def test_migrations_are_serialised_by_the_database() -> None:
    source = (Path(__file__).resolve().parents[1] / "aidigest" / "db" / "repo.py").read_text(
        encoding="utf-8"
    )
    assert "pg_advisory_lock" in source and "lock_timeout" in source


def test_only_the_pipeline_switch_is_job_wide() -> None:
    workflow = yaml.safe_load((WORKFLOWS / "digest.yml").read_text(encoding="utf-8"))
    job = workflow["jobs"]["pipeline"]
    env = job["env"]
    assert env["AIDIGEST_DAILY_PIPELINE"] == "events"
    # The weekly, the nightly and the fallback keep the model, ledger and budget they had.
    for name in ("GEMINI_MODEL", "AIDIGEST_LLM_LEDGER", "AIDIGEST_DAILY_BUDGET_USD"):
        assert name not in env, name
    assert env["DATABASE_URL"] == "${{ secrets.DATABASE_URL }}"  # secrets stay secret references
    assert job["timeout-minutes"] == 60
    for step in job["steps"]:
        assert not {"GEMINI_MODEL", "AIDIGEST_LLM_LEDGER"} & set(step.get("env", {}))


def test_each_kind_of_job_has_its_own_concurrency_group() -> None:
    workflow = yaml.safe_load((WORKFLOWS / "digest.yml").read_text(encoding="utf-8"))
    concurrency = workflow["jobs"]["pipeline"]["concurrency"]
    group = " ".join(str(concurrency["group"]).split())
    assert concurrency["cancel-in-progress"] is False
    for kind in ("'ingest'", "'daily'", "'weekly'", "'nightly'"):
        assert kind in group
    # every scheduled trigger and every manual job choice appears in a group condition
    for trigger in (
        "0 */3 * * *",
        "0 14 * * *",
        "0 17 * * *",
        "0 20 * * *",
        "0 15 * * 0",
        "0 18 * * 0",
    ):
        assert f"'{trigger}'" in group
    for choice in ("ingest", "daily", "daily-catchup", "weekly", "weekly-catchup"):
        assert f"inputs.job == '{choice}'" in group


def test_ingest_is_followed_by_reading_and_grouping_new_items() -> None:
    workflow = yaml.safe_load((WORKFLOWS / "digest.yml").read_text(encoding="utf-8"))
    steps = workflow["jobs"]["pipeline"]["steps"]
    names = [str(s.get("run", "")) for s in steps]
    ingest = next(i for i, c in enumerate(names) if "scripts.ingest" in c)
    process = next(i for i, c in enumerate(names) if "scripts.process_new" in c)
    assert process == ingest + 1
    assert steps[ingest]["timeout-minutes"] == 30 and steps[process]["timeout-minutes"] == 30
    condition = " ".join(str(steps[process]["if"]).split())
    assert condition.startswith(
        "env.AIDIGEST_DAILY_PIPELINE == 'events' &&"
    )  # one-setting rollback
    assert str(steps[ingest]["if"]) in condition
    # the source health step still runs when processing fails
    health = next(s for s in steps if "source_health" in str(s.get("run", "")))
    assert "always()" in health["if"]


def test_the_daily_steps_are_unchanged() -> None:
    workflow = yaml.safe_load((WORKFLOWS / "digest.yml").read_text(encoding="utf-8"))
    commands = [str(s.get("run", "")) for s in workflow["jobs"]["pipeline"]["steps"]]
    assert "python -m scripts.run_daily --deliver --if-missing" in commands
    assert "python -m scripts.run_daily --deliver" in commands
    assert "python -m scripts.run_weekly --deliver --if-missing" in commands

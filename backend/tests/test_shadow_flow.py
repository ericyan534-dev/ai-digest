"""The shadow run: every stage in order, files written, failures contained."""

from __future__ import annotations

import json
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from aidigest.db.repo import Repo
from aidigest.flows import shadow
from aidigest.ingest._health import note_error
from aidigest.llm.ledger import BudgetExceeded, LLMCall, get_ledger
from tests.events_fakes import FakeLLM
from tests.test_issue_assemble import ISSUE, ledger, save_day, scripts, seed  # noqa: F401

DAY = date(2026, 12, 5)
END = datetime(2026, 12, 5, 15, 0, tzinfo=UTC)


class Calls:
    """Fakes for the stage functions that record what they were called with."""

    def __init__(self, repo: Repo) -> None:
        self.repo = repo
        self.order: list[str] = []
        self.args: dict[str, dict[str, Any]] = {}
        self.cost = {"facts": 0.01, "assign": 0.02, "consolidate": 0.03, "rank": 0.04}
        self.fail: dict[str, Exception] = {}
        self.noisy: set[str] = set()
        self.slots: list[tuple[Any, str]] = []

    async def _record(self, name: str, **kwargs: Any) -> None:
        self.order.append(name)
        self.args[name] = kwargs
        await get_ledger().record(
            LLMCall(at=datetime.now(UTC), model="fake", stage=name, cost_usd=self.cost[name])
        )
        if name in self.noisy:
            note_error("source went away")
        if name in self.fail:
            raise self.fail[name]

    async def facts(self, repo: Repo, *, llm: Any, since: datetime, **_: Any) -> dict[str, int]:
        await self._record("facts", since=since)
        return {"rule": 2, "llm": 5, "failed": 1}

    async def assign(self, repo: Repo, *, llm: Any, since: datetime, **_: Any) -> dict[str, int]:
        await self._record("assign", since=since)
        return {"attach": 4, "new": 3}

    async def consolidate(self, repo: Repo, *, llm: Any, since: datetime) -> dict[str, int]:
        await self._record("consolidate", since=since)
        return {"checked": 6, "merged": 1}

    async def rank(
        self, repo: Repo, *, llm: Any, issue_id: str, window_end: datetime, **_: Any
    ) -> Any:
        await self._record("rank", issue_id=issue_id, window_end=window_end)
        await save_day(repo, self.slots, tier="notable", issue_id=issue_id, end=window_end)
        from aidigest.ranking import memory

        day = await memory.get_ranked_day(repo, issue_id)
        assert day is not None
        return day


@pytest.fixture
def calls(repo: Repo, monkeypatch: pytest.MonkeyPatch) -> Calls:
    fakes = Calls(repo)
    monkeypatch.setattr(shadow, "extract_pending", fakes.facts)
    monkeypatch.setattr(shadow, "assign_pending", fakes.assign)
    monkeypatch.setattr(shadow, "consolidate", fakes.consolidate)
    monkeypatch.setattr(shadow, "rank_and_save", fakes.rank)
    return fakes


def stage(result: shadow.ShadowResult, name: str) -> shadow.StageResult:
    return next(s for s in result.stages if s.name == name)


@pytest.mark.db
async def test_all_stages_run_in_order_and_the_files_are_written(
    repo: Repo, calls: Calls, tmp_path: Path
) -> None:
    lead = await seed(repo, "Acme", "Orion")
    top = await seed(repo, "Zento", "Kite")
    calls.slots = [(lead, "lead"), (top, "top")]
    result = await shadow.run_shadow(repo, llm=FakeLLM(scripts()), day=DAY, out_root=tmp_path)
    assert calls.order == ["facts", "assign", "consolidate", "rank"]
    assert [s.name for s in result.stages] == [
        "facts", "assign", "consolidate", "rank", "write", "render",
    ]  # fmt: skip
    assert all(s.ok for s in result.stages), [(s.name, s.detail) for s in result.stages]
    assert result.issue_id == ISSUE and result.out_dir == tmp_path / ISSUE
    assert result.document is not None and result.document.lead is not None
    for name in ("email.html", "email.txt", "telegram.md", "issue.json", "summary.json"):
        assert (tmp_path / ISSUE / name).is_file(), name
    html = (tmp_path / ISSUE / "email.html").read_text(encoding="utf-8")
    assert "Acme releases Orion" in html and "Zento releases Kite" in html
    assert "Acme releases Orion" in (tmp_path / ISSUE / "telegram.md").read_text(encoding="utf-8")
    assert json.loads((tmp_path / ISSUE / "issue.json").read_text(encoding="utf-8"))["id"] == ISSUE

    since = END - timedelta(days=3)
    assert calls.args["facts"]["since"] == since and calls.args["assign"]["since"] == since
    assert calls.args["rank"] == {"issue_id": ISSUE, "window_end": END}
    # a document saved on its issue row
    async with repo.connection() as conn:
        cur = await conn.execute("SELECT document IS NOT NULL FROM issues WHERE id = %s", (ISSUE,))
        assert await cur.fetchone() == (True,)


@pytest.mark.db
async def test_stage_details_cover_counts_seconds_and_spend(
    repo: Repo, calls: Calls, tmp_path: Path
) -> None:
    lead = await seed(repo, "Acme", "Orion")
    calls.slots = [(lead, "lead")]
    result = await shadow.run_shadow(repo, llm=FakeLLM(scripts()), day=DAY, out_root=tmp_path)
    assert stage(result, "facts").detail["counts"] == {"rule": 2, "llm": 5, "failed": 1}
    assert stage(result, "assign").detail["counts"] == {"attach": 4, "new": 3}
    assert stage(result, "consolidate").detail["counts"] == {"checked": 6, "merged": 1}
    rank = stage(result, "rank").detail
    assert rank["tier"] == "notable" and rank["slots"] == {"lead": 1} and rank["degraded"] == []
    write = stage(result, "write").detail
    assert write["items"] == 1 and write["dropped"] == 0 and write["degraded"] == []
    for name, cost in calls.cost.items():
        assert stage(result, name).cost_usd == pytest.approx(cost), name
    assert all(s.seconds >= 0 for s in result.stages)
    summary = json.loads((tmp_path / ISSUE / "summary.json").read_text(encoding="utf-8"))
    assert [s["name"] for s in summary["stages"]][:2] == ["facts", "assign"]
    assert summary["total_cost_usd"] == pytest.approx(sum(s.cost_usd for s in result.stages))


@pytest.mark.db
async def test_a_failing_stage_skips_what_depends_on_it(
    repo: Repo, calls: Calls, tmp_path: Path
) -> None:
    calls.fail["assign"] = RuntimeError("assignment broke")
    result = await shadow.run_shadow(repo, llm=FakeLLM(scripts()), day=DAY, out_root=tmp_path)
    assert calls.order == ["facts", "assign", "consolidate"]
    assert not stage(result, "assign").ok
    assert "assignment broke" in stage(result, "assign").detail["error"]
    assert not stage(result, "rank").ok and "assign" in stage(result, "rank").detail["skipped"]
    assert "rank" in stage(result, "write").detail["skipped"]
    assert "write" in stage(result, "render").detail["skipped"]
    assert stage(result, "consolidate").ok and result.document is None
    summary = json.loads((tmp_path / ISSUE / "summary.json").read_text(encoding="utf-8"))
    failed = [s["name"] for s in summary["stages"] if not s["ok"]]
    assert failed == ["assign", "rank", "write", "render"]
    assert not (tmp_path / ISSUE / "email.html").exists()


@pytest.mark.db
async def test_a_day_with_nothing_ranked_says_nothing_met_the_bar(
    repo: Repo, calls: Calls, tmp_path: Path
) -> None:
    result = await shadow.run_shadow(repo, llm=FakeLLM(scripts()), day=DAY, out_root=tmp_path)
    assert all(s.ok for s in result.stages)
    html = (tmp_path / ISSUE / "email.html").read_text(encoding="utf-8")
    text = (tmp_path / ISSUE / "email.txt").read_text(encoding="utf-8")
    assert "Nothing met the bar today." in html and "Nothing met the bar today." in text


@pytest.mark.db
async def test_email_footer_is_clean_without_links(
    repo: Repo, calls: Calls, tmp_path: Path
) -> None:
    lead = await seed(repo, "Acme", "Orion")
    calls.slots = [(lead, "lead")]
    await shadow.run_shadow(repo, llm=FakeLLM(scripts()), day=DAY, out_root=tmp_path)
    html = (tmp_path / ISSUE / "email.html").read_text(encoding="utf-8")
    for absent in ("Unsubscribe", "Read on the web", "Was this issue useful", "More like this"):
        assert absent not in html
    assert "Built from" in html and "None" not in html


@pytest.mark.db
async def test_skipped_stages_are_not_called_and_are_marked(
    repo: Repo, calls: Calls, tmp_path: Path
) -> None:
    result = await shadow.run_shadow(
        repo,
        llm=FakeLLM(scripts()),
        day=DAY,
        out_root=tmp_path,
        skip=frozenset({"facts", "assign", "consolidate"}),
    )
    assert calls.order == ["rank"]
    for name in ("facts", "assign", "consolidate"):
        assert stage(result, name).ok and "stored results" in stage(result, name).detail["skipped"]
    assert stage(result, "render").ok


@pytest.mark.db
async def test_budget_exhaustion_stops_the_model_stages_and_never_raises(
    repo: Repo, calls: Calls, tmp_path: Path
) -> None:
    calls.fail["assign"] = BudgetExceeded("daily LLM budget of $5.00 is used up")
    result = await shadow.run_shadow(repo, llm=FakeLLM(scripts()), day=DAY, out_root=tmp_path)
    assert calls.order == ["facts", "assign"]
    assert "budget" in stage(result, "assign").detail["error"].lower()
    assert stage(result, "assign").detail["budget_exceeded"] is True
    for name in ("consolidate", "rank", "write"):
        assert not stage(result, name).ok and "budget" in stage(result, name).detail["skipped"]
    assert not stage(result, "render").ok


@pytest.mark.db
async def test_errors_noted_by_a_stage_are_counted_in_its_detail(
    repo: Repo, calls: Calls, tmp_path: Path
) -> None:
    calls.noisy.add("facts")
    result = await shadow.run_shadow(repo, llm=FakeLLM(scripts()), day=DAY, out_root=tmp_path)
    facts = stage(result, "facts")
    assert facts.ok and facts.detail["errors"] == {"count": 1, "first": ["source went away"]}
    assert "errors" not in stage(result, "assign").detail


@pytest.mark.db
async def test_a_stage_that_raises_never_escapes(repo: Repo, calls: Calls, tmp_path: Path) -> None:
    calls.fail["rank"] = ValueError("bad window")
    result = await shadow.run_shadow(repo, llm=FakeLLM(scripts()), day=DAY, out_root=tmp_path)
    assert "ValueError: bad window" in stage(result, "rank").detail["error"]
    assert not stage(result, "write").ok and not stage(result, "render").ok
    assert (tmp_path / ISSUE / "summary.json").is_file()


def test_the_script_summary_lists_stages_and_spend() -> None:
    from scripts import run_shadow

    result = shadow.ShadowResult(
        issue_id=ISSUE,
        stages=[
            shadow.StageResult(
                name="facts", ok=True, detail={"counts": {"llm": 3}}, seconds=1.5, cost_usd=0.02
            ),
            shadow.StageResult(
                name="rank", ok=False, detail={"error": "boom"}, seconds=0.2, cost_usd=0.0
            ),
        ],
        out_dir=Path("out/shadow") / ISSUE,
        document=None,
    )
    lines = run_shadow.format_result(result)
    assert lines[0].startswith("facts") and "ok" in lines[0] and "$0.0200" in lines[0]
    assert "FAILED" in lines[1] and "boom" in lines[1]
    assert any("out/shadow/daily-2026-12-05" in line for line in lines)
    assert lines[-1] == "total spend: $0.0200"
    assert run_shadow.exit_code(result) == 1
    assert run_shadow.parse_skip("facts, assign") == frozenset({"facts", "assign"})
    assert run_shadow.parse_skip("rank") == frozenset({"rank"})
    with pytest.raises(SystemExit):
        run_shadow.parse_skip("write")


@pytest.mark.db
async def test_a_failed_write_still_reports_what_it_spent(
    repo: Repo, calls: Calls, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def spends_then_fails(repo: Repo, *, llm: Any, issue_id: str) -> Any:
        await get_ledger().record(
            LLMCall(at=datetime.now(UTC), model="fake", stage="story_write", cost_usd=0.07)
        )
        raise BudgetExceeded("daily LLM budget of $5.00 is used up")

    monkeypatch.setattr(shadow.assemble, "build_issue", spends_then_fails)
    result = await shadow.run_shadow(repo, llm=FakeLLM(scripts()), day=DAY, out_root=tmp_path)
    write = stage(result, "write")
    assert not write.ok and write.cost_usd == pytest.approx(0.07)
    summary = json.loads((tmp_path / ISSUE / "summary.json").read_text(encoding="utf-8"))
    assert summary["total_cost_usd"] == pytest.approx(0.01 + 0.02 + 0.03 + 0.04 + 0.07)


@pytest.mark.db
async def test_write_spend_on_success_is_read_like_any_other_stage(
    repo: Repo, calls: Calls, tmp_path: Path
) -> None:
    from tests.test_issue_assemble import CostLLM

    lead = await seed(repo, "Acme", "Orion")
    calls.slots = [(lead, "lead")]
    llm = CostLLM(scripts())
    result = await shadow.run_shadow(repo, llm=llm, day=DAY, out_root=tmp_path)
    assert result.document is not None
    assert stage(result, "write").cost_usd == pytest.approx(0.01 * sum(llm.calls.values()))
    assert result.document.cost_usd == pytest.approx(stage(result, "write").cost_usd)


@pytest.mark.db
async def test_a_ledger_failure_does_not_escape(
    repo: Repo, calls: Calls, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ledger_now = get_ledger()

    async def broken(run_id: str) -> float:
        raise ConnectionError("database went away")

    monkeypatch.setattr(ledger_now, "spent_in_run", broken)
    result = await shadow.run_shadow(repo, llm=FakeLLM(scripts()), day=DAY, out_root=tmp_path)
    facts = stage(result, "facts")
    assert facts.ok and facts.cost_usd == 0.0
    assert "database went away" in facts.detail["cost_unavailable"]
    assert (tmp_path / ISSUE / "summary.json").is_file()


@pytest.mark.db
async def test_a_summary_that_cannot_be_written_is_reported_not_raised(
    repo: Repo, calls: Calls, tmp_path: Path
) -> None:
    blocker = tmp_path / "not-a-folder"
    blocker.write_text("in the way", encoding="utf-8")
    result = await shadow.run_shadow(repo, llm=FakeLLM(scripts()), day=DAY, out_root=blocker)
    assert result.summary_error is not None
    assert not stage(result, "render").ok  # render could not write its files either
    from scripts import run_shadow

    assert run_shadow.exit_code(result) == 1
    assert any("summary.json not written" in line for line in run_shadow.format_result(result))


@pytest.mark.db
async def test_rank_detail_has_the_pool_size(repo: Repo, calls: Calls, tmp_path: Path) -> None:
    result = await shadow.run_shadow(repo, llm=FakeLLM(scripts()), day=DAY, out_root=tmp_path)
    assert "events_considered" in stage(result, "rank").detail


def test_telegram_is_sent_only_for_a_complete_issue_with_items() -> None:
    from aidigest.issue.document import IssueItem
    from scripts import run_shadow
    from tests.test_render_email import doc as make_doc
    from tests.test_render_email import item

    ok = shadow.StageResult(name="facts", ok=True)
    bad = shadow.StageResult(name="render", ok=False, detail={"error": "x"})
    full = make_doc(item(1, "lead", "Lead"))
    empty = make_doc(None, [])

    def result(stages: list[shadow.StageResult], document: Any) -> shadow.ShadowResult:
        return shadow.ShadowResult(issue_id=ISSUE, stages=stages, document=document)

    assert run_shadow.unsent_reason(result([ok], full)) is None
    assert "render failed" in (run_shadow.unsent_reason(result([ok, bad], full)) or "")
    assert "no items" in (run_shadow.unsent_reason(result([ok], empty)) or "")
    assert "no items" in (run_shadow.unsent_reason(result([ok], None)) or "")
    assert isinstance(item(1, "lead", "x"), IssueItem)


@pytest.mark.db
async def test_a_window_ending_in_the_future_is_cut_back_to_now(
    repo: Repo, calls: Calls, tmp_path: Path
) -> None:
    now = datetime(2026, 12, 5, 9, 30, tzinfo=UTC)  # before the 15:00 UTC cutoff of the day
    result = await shadow.run_shadow(
        repo, llm=FakeLLM(scripts()), day=DAY, out_root=tmp_path, now=now
    )
    assert calls.args["rank"]["window_end"] == now
    assert calls.args["facts"]["since"] == now - timedelta(days=3)
    assert stage(result, "rank").detail["window_end_clamped"] is True
    assert stage(result, "rank").detail["window_end"] == now.isoformat()


@pytest.mark.db
async def test_a_finished_day_keeps_its_window(repo: Repo, calls: Calls, tmp_path: Path) -> None:
    now = datetime(2026, 12, 6, 8, 0, tzinfo=UTC)
    result = await shadow.run_shadow(
        repo, llm=FakeLLM(scripts()), day=DAY, out_root=tmp_path, now=now
    )
    assert calls.args["rank"]["window_end"] == END
    assert stage(result, "rank").detail["window_end_clamped"] is False


@pytest.mark.db
async def test_rank_can_be_skipped_and_the_stored_day_is_written(
    repo: Repo, calls: Calls, tmp_path: Path
) -> None:
    lead = await seed(repo, "Acme", "Orion")
    await save_day(repo, [(lead, "lead")], issue_id=ISSUE, end=END)
    result = await shadow.run_shadow(
        repo,
        llm=FakeLLM(scripts()),
        day=DAY,
        out_root=tmp_path,
        skip=frozenset({"facts", "assign", "consolidate", "rank"}),
    )
    assert calls.order == []
    assert (
        stage(result, "rank").ok and "stored ranked day" in stage(result, "rank").detail["skipped"]
    )
    assert stage(result, "write").ok and result.document is not None
    assert result.document.lead is not None and result.document.lead.title == "Acme releases Orion"


@pytest.mark.db
async def test_skipping_rank_with_no_stored_day_fails_the_write_stage_clearly(
    repo: Repo, calls: Calls, tmp_path: Path
) -> None:
    result = await shadow.run_shadow(
        repo, llm=FakeLLM(scripts()), day=DAY, out_root=tmp_path, skip=frozenset({"rank"})
    )
    assert "none is stored" in stage(result, "rank").detail["skipped"]
    write = stage(result, "write")
    assert not write.ok and "no ranked day stored for daily-2026-12-05" in write.detail["error"]
    assert not stage(result, "render").ok

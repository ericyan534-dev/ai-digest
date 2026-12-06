"""Pipeline orchestration tests (MOCK LLM, in-memory repo fake, zero network).

Covers gate item (c): `run_ingest`→`run_process`→`run_daily`/`run_weekly`
produce Pydantic-valid digests with no outbound HTTP, and ids are idempotent.
The real psycopg Repo is replaced by an in-memory fake; `ingest_with_report` is patched
to return a fixed item set (no adapters fire, no network).
"""

from __future__ import annotations

import logging
from datetime import UTC, datetime, timedelta

import pytest

import aidigest.flows.pipeline as pipeline
from aidigest.ingest._health import SourceRun
from aidigest.models import (
    DailyDigest,
    DigestKind,
    Family,
    Feedback,
    Item,
    Story,
    WeeklyDigest,
)

# Recent (relative to real now) so items pass the family-aware freshness window in
# run_process; the FakeRepo ignores `since`, so date realism lives on the items.
NOW = datetime.now(UTC) - timedelta(hours=1)


def _items() -> list[Item]:
    return [
        Item.create(
            source="arxiv",
            family=Family.ACADEMIA,
            title="Efficient long-context attention for scalable NLP",
            url="https://arxiv.org/abs/2606.00001",
            raw_text="A linear attention variant matching softmax at 1M context. NeurIPS.",
            published_at=NOW,
            metrics={"citations": 9},
        ),
        Item.create(
            source="hn",
            family=Family.COMMUNITY,
            title="DeepSeek V4 released with new RL recipe",
            url="https://news.ycombinator.com/item?id=1",
            raw_text="DeepSeek V4 open weights, multi-agent self-play, RL post-training.",
            published_at=NOW,
            metrics={"upvotes": 900, "comments": 350},
        ),
    ]


class FakeRepo:
    """In-memory stand-in covering the full surface the pipeline touches."""

    def __init__(self) -> None:
        self.items: dict[str, Item] = {}
        self.stories: dict[str, Story] = {}
        self.dailies: dict[str, DailyDigest] = {}
        self.weeklies: dict[str, WeeklyDigest] = {}
        self.feedback: list[Feedback] = []
        self.evals: list[dict] = []
        self.state: dict[str, dict] = {}
        self.upsert_stories_calls: list[list[Story]] = []

    async def init_schema(self) -> None:  # pragma: no cover - unused here
        return None

    async def upsert_items(self, items: list[Item]) -> int:
        for it in items:
            self.items[it.id] = it
        return len(items)

    async def get_items_without_embedding(self, limit: int = 500) -> list[Item]:
        return [it for it in self.items.values() if it.embedding is None][:limit]

    async def set_item_embedding(self, item_id: str, embedding: list[float]) -> None:
        self.items[item_id] = self.items[item_id].with_embedding(embedding)

    async def get_items_since(self, since: datetime, *, family: Family | None = None) -> list[Item]:
        return list(self.items.values())

    async def get_items_by_ids(self, ids: list[str]) -> list[Item]:
        return [self.items[i] for i in ids if i in self.items]

    async def upsert_stories(self, stories: list[Story]) -> int:
        self.upsert_stories_calls.append(list(stories))
        for st in stories:
            self.stories[st.id] = st
        return len(stories)

    async def get_stories_for_date(self, date: str) -> list[Story]:
        return list(self.stories.values())

    async def delete_stories_for_date(self, date: str) -> int:
        n = len(self.stories)
        self.stories.clear()
        return n

    async def get_feedback(
        self, *, signal: object | None = None, since: datetime | None = None
    ) -> list[Feedback]:
        return list(self.feedback)

    async def save_daily(self, digest: DailyDigest) -> None:
        self.dailies[digest.id] = digest

    async def save_weekly(self, digest: WeeklyDigest) -> None:
        self.weeklies[digest.id] = digest

    async def get_digest(self, digest_id: str) -> DailyDigest | WeeklyDigest | None:
        return self.dailies.get(digest_id) or self.weeklies.get(digest_id)

    async def list_digests(self, *, kind: object | None = None, limit: int = 30) -> list[dict]:
        rows = [
            {"id": d.id, "kind": "daily", "date": d.date, "tier": d.overall_tier.value,
             "quiet": d.quiet_day, "title": d.tldr, "created_at": d.created_at.isoformat()}
            for d in self.dailies.values()
        ]
        return rows[:limit]

    async def save_eval_run(
        self, *, digest_id: str, judge_model: str, scores: dict, notes: str | None = None
    ) -> None:
        self.evals.append({"digest_id": digest_id, "scores": scores, "notes": notes})

    async def save_app_state(self, key: str, value: dict) -> None:
        self.state[key] = dict(value)

    async def get_app_state(self, key: str) -> dict | None:
        return self.state.get(key)

    async def save_interest_vector(self, vector: list[float]) -> None:
        self.state["interest_vector"] = {"vector": list(vector), "dim": len(vector)}

    async def get_interest_vector(self) -> list[float] | None:
        st = self.state.get("interest_vector")
        return list(st["vector"]) if st and "vector" in st else None

    async def save_profile_override(self, profile: dict) -> None:
        self.state["profile_override"] = dict(profile)

    async def get_profile_override(self) -> dict | None:
        return self.state.get("profile_override")

    # --- delivery / claim bookkeeping (catch-up) ---
    async def record_delivery(
        self, kind: DigestKind, date: str, *, email: bool, telegram: bool, delivered: bool
    ) -> None:
        await self.save_app_state(
            f"delivery_{kind.value}",
            {
                "date": date,
                "at": datetime.now(UTC).isoformat(),
                "email": email,
                "telegram": telegram,
                "delivered": delivered,
            },
        )

    async def get_delivery(self, kind: DigestKind) -> dict | None:
        return await self.get_app_state(f"delivery_{kind.value}")

    async def claim_digest_run(self, kind: DigestKind, date: str) -> None:
        await self.save_app_state(
            f"claim_{kind.value}", {"date": date, "at": datetime.now(UTC).isoformat()}
        )

    async def get_claim(self, kind: DigestKind) -> dict | None:
        return await self.get_app_state(f"claim_{kind.value}")

    async def try_claim_digest_run(self, kind: DigestKind, date: str, *, ttl: timedelta) -> bool:
        """In-memory stand-in for Repo.try_claim_digest_run's atomic CAS.

        This fake is single-threaded (no concurrent coroutines actually race on
        it), so it models the SQL's outcome rather than its atomicity: return
        False iff a FRESH (younger than ttl) claim for the SAME date already
        exists; otherwise take the claim (no row / different date / stale all
        win) and return True.
        """
        existing = await self.get_claim(kind)
        if existing is not None and existing.get("date") == date:
            at_raw = existing.get("at")
            at = datetime.fromisoformat(at_raw) if isinstance(at_raw, str) else None
            if at is not None and datetime.now(UTC) - at < ttl:
                return False
        await self.claim_digest_run(kind, date)
        return True


@pytest.fixture
def wired(monkeypatch: pytest.MonkeyPatch) -> FakeRepo:
    """Patch the pipeline's repo + ingestion so it runs fully offline."""
    repo = FakeRepo()

    async def _get_repo() -> FakeRepo:
        return repo

    async def _ingest_with_report(
        since: datetime, *, adapters: object = None
    ) -> tuple[list[Item], list[SourceRun]]:
        return _items(), []

    async def _no_known_ids(repo: object, ids: list[str]) -> set[str]:
        return set()

    async def _skip_recording(repo: object, run_id: str, runs: list[SourceRun]) -> None:
        return None

    async def _no_metrics(repo: object, items: list[Item], *, observed_at: datetime) -> int:
        return 0

    async def _no_enrichment(repo: object, new_items: list[Item], **kwargs: object) -> dict[str, int]:
        return {}

    monkeypatch.setattr(pipeline, "get_repo", _get_repo)
    # run_ingest also records source runs through repo.connection(), which the
    # in-memory FakeRepo does not have; that path is covered against real Postgres
    # in tests/test_ingest_health_reporting.py.
    monkeypatch.setattr("aidigest.ingest.registry.ingest_with_report", _ingest_with_report)
    monkeypatch.setattr("aidigest.obs.health_store.existing_item_ids", _no_known_ids)
    monkeypatch.setattr("aidigest.obs.health_store.record_source_runs", _skip_recording)
    monkeypatch.setattr("aidigest.ingest.enrich_store.record_metrics", _no_metrics)
    monkeypatch.setattr(pipeline, "enrich_new_items", _no_enrichment)
    return repo


def test_balanced_pool_caps_per_source() -> None:
    # A high-volume source must not crowd out others; each source is capped to N
    # most-recent, bounding the O(n^3) clustering pool.
    from datetime import timedelta

    base = datetime.now(UTC)
    items = [
        Item.create(source="arxiv", family=Family.ACADEMIA, title=f"p{i}",
                    url=f"https://arxiv.org/abs/{i}", published_at=base - timedelta(minutes=i))
        for i in range(50)
    ] + [
        Item.create(source="hn", family=Family.COMMUNITY, title="hot",
                    url="https://news.ycombinator.com/item?id=1", published_at=base),
    ]
    pooled = pipeline.balanced_pool(items, per_source=20)
    assert sum(it.source == "arxiv" for it in pooled) == 20  # capped
    assert sum(it.source == "hn" for it in pooled) == 1  # under cap -> kept
    # the kept arxiv items are the most RECENT (smallest minute offset)
    kept_titles = {it.title for it in pooled if it.source == "arxiv"}
    assert "p0" in kept_titles and "p49" not in kept_titles


def _hn_item(*, points: int, hours_ago: float, n: int = 0) -> Item:
    return Item.create(
        source="hn",
        family=Family.COMMUNITY,
        title=f"hn post {points}/{hours_ago}/{n}",
        url=f"https://news.ycombinator.com/item?id={points}{hours_ago}{n}",
        published_at=datetime.now(UTC) - timedelta(hours=hours_ago),
        metrics={"upvotes": points},
    )


def test_balanced_pool_keeps_the_high_scoring_older_post() -> None:
    old_hit = _hn_item(points=1000, hours_ago=30)
    fresh = [_hn_item(points=21, hours_ago=h, n=h) for h in range(1, 26)]
    kept = pipeline.balanced_pool([old_hit, *fresh], per_source=20)
    assert old_hit in kept and len(kept) == 20


def test_balanced_pool_falls_back_to_recency_without_engagement() -> None:
    base = datetime.now(UTC)
    items = [
        Item.create(source="rss:x", family=Family.INDUSTRY, title=f"p{i}",
                    url=f"https://x.example/{i}", published_at=base - timedelta(minutes=i))
        for i in range(30)
    ]
    kept = {it.title for it in pipeline.balanced_pool(items, per_source=20)}
    assert "p0" in kept and "p19" in kept and "p20" not in kept


@pytest.mark.asyncio
async def test_run_ingest_writes_items(wired: FakeRepo) -> None:
    n = await pipeline.run_ingest()
    assert n == 2
    assert len(wired.items) == 2


@pytest.mark.asyncio
async def test_run_process_builds_stories(wired: FakeRepo) -> None:
    await pipeline.run_ingest()
    count = await pipeline.run_process()
    assert count >= 1
    assert wired.stories
    # all items got embeddings during processing
    assert all(it.embedding is not None for it in wired.items.values())


@pytest.mark.asyncio
async def test_run_daily_produces_valid_digest(wired: FakeRepo) -> None:
    await pipeline.run_ingest()
    digest = await pipeline.run_daily(date="2026-06-21")
    assert isinstance(digest, DailyDigest)
    DailyDigest.model_validate(digest.model_dump(mode="json"))
    assert digest.id == "daily-2026-06-21"
    assert digest.kind == DigestKind.DAILY
    assert digest.tldr.strip()
    assert digest.id in wired.dailies


@pytest.mark.asyncio
async def test_run_daily_is_idempotent(wired: FakeRepo) -> None:
    await pipeline.run_ingest()
    d1 = await pipeline.run_daily(date="2026-06-21")
    d2 = await pipeline.run_daily(date="2026-06-21")
    assert d1.id == d2.id


@pytest.mark.asyncio
async def test_run_weekly_produces_valid_digest(wired: FakeRepo) -> None:
    await pipeline.run_ingest()
    await pipeline.run_process()
    digest = await pipeline.run_weekly(week_of="2026-06-21")
    assert isinstance(digest, WeeklyDigest)
    WeeklyDigest.model_validate(digest.model_dump(mode="json"))
    assert digest.id.startswith("weekly-2026-W")
    assert digest.id in wired.weeklies


@pytest.mark.asyncio
async def test_run_weekly_step_logs_body_chars_shortlist_radar(
    wired: FakeRepo, caplog: pytest.LogCaptureFixture
) -> None:
    """The `generate_weekly` step's completion log line carries body_chars,
    shortlist, and radar counts. This is what makes a blank/near-blank editorial
    visible in the run log (GitHub Actions) instead of only in the delivered
    email — the gap that let the 2026-07-26 blank digest (run 30209443924) ship
    unnoticed.
    """
    await pipeline.run_ingest()
    await pipeline.run_process()
    with caplog.at_level(logging.INFO, logger="aidigest.flows"):
        digest = await pipeline.run_weekly(week_of="2026-06-21")
    ok_lines = [
        r.message
        for r in caplog.records
        if r.message.startswith("step=generate_weekly status=ok")
    ]
    assert ok_lines, "no completion log line for the generate_weekly step"
    line = ok_lines[-1]
    assert f"body_chars={len(digest.body_markdown)}" in line
    assert f"shortlist={len(digest.shortlist)}" in line
    assert f"radar={len(digest.on_my_radar)}" in line


@pytest.mark.asyncio
async def test_run_nightly_grades_latest_daily(wired: FakeRepo) -> None:
    await pipeline.run_ingest()
    await pipeline.run_daily(date="2026-06-21")
    await pipeline.run_nightly()
    assert wired.evals  # an eval run was saved for the latest daily


def test_week_of_iso_is_monday() -> None:
    # 2026-06-21 is a Sunday -> week starts Monday 2026-06-15
    assert pipeline._week_of_iso("2026-06-21") == "2026-06-15"


def test_weekly_id_format() -> None:
    assert pipeline._weekly_id("2026-06-15") == "weekly-2026-W25"


# --------------------------------------------------------------------------- #
# Delivery parity — the email text= part must be the FULL rendered digest, not
# just body_markdown (which drops the shortlist/radar for text-only clients).
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_deliver_weekly_sends_full_rendered_markdown_as_email_text(
    monkeypatch: pytest.MonkeyPatch, sample_weekly: WeeklyDigest
) -> None:
    captured: dict[str, object] = {}

    async def _fake_send_email(
        *, subject: str, html: str, text: str | None = None
    ) -> bool:
        captured["subject"] = subject
        captured["html"] = html
        captured["text"] = text
        return True

    # Disable wiki export for this call only (irrelevant to what's under test)
    # without touching the process-wide cached settings other tests rely on.
    from aidigest.config import get_settings as _real_get_settings

    hermetic_settings = _real_get_settings().model_copy(update={"wiki_dir": ""})
    monkeypatch.setattr(pipeline, "send_email", _fake_send_email)
    monkeypatch.setattr(pipeline, "get_settings", lambda: hermetic_settings)

    await pipeline._deliver_weekly(sample_weekly, repo=FakeRepo())  # type: ignore[arg-type]

    text = captured.get("text")
    assert isinstance(text, str) and text
    assert text == pipeline.render_weekly_md(sample_weekly)
    assert "What I'd actually read this week" in text
    assert sample_weekly.shortlist[0].title in text


# --------------------------------------------------------------------------- #
# Fix A — aggregator exclusion
# --------------------------------------------------------------------------- #


def test_is_aggregator_item_smolai_source() -> None:
    """Items from smol.ai (the aggregator source) must be flagged."""
    from aidigest.process._signals import is_aggregator_item

    item = Item.create(
        source="smol.ai",
        family=Family.META,
        title="AINews: big week for AI",
        url="https://smol.ai/news/2026-06-21",
        published_at=NOW,
    )
    assert is_aggregator_item(item) is True


def test_is_aggregator_item_ainews_url() -> None:
    """Items whose URL is a Latent Space AINews mirror are flagged."""
    from aidigest.process._signals import is_aggregator_item

    item = Item.create(
        source="hn",
        family=Family.COMMUNITY,
        title="AINews: everything that happened this week",
        url="https://www.latent.space/p/ainews-june2026",
        published_at=NOW,
    )
    assert is_aggregator_item(item) is True


def test_is_aggregator_item_ainews_url_case_insensitive() -> None:
    """AINews mirror URL match is case-insensitive."""
    from aidigest.process._signals import is_aggregator_item

    item = Item.create(
        source="rss:latent.space",
        family=Family.META,
        title="AINews: week in review",
        url="https://www.latent.space/p/AINews-2026-06-21",
        published_at=NOW,
    )
    assert is_aggregator_item(item) is True


def test_is_aggregator_item_normal_latent_space_post() -> None:
    """A normal Latent Space interview/essay is NOT flagged as an aggregator."""
    from aidigest.process._signals import is_aggregator_item

    item = Item.create(
        source="rss:latent.space",
        family=Family.COMMUNITY,
        title="The state of AI inference",
        url="https://www.latent.space/p/the-ai-timeline-problem",
        published_at=NOW,
    )
    assert is_aggregator_item(item) is False


def test_is_aggregator_item_techcrunch() -> None:
    """A normal TechCrunch item is not an aggregator."""
    from aidigest.process._signals import is_aggregator_item

    item = Item.create(
        source="rss:techcrunch",
        family=Family.INDUSTRY,
        title="OpenAI raises $10B",
        url="https://techcrunch.com/2026/06/21/openai-raises",
        published_at=NOW,
    )
    assert is_aggregator_item(item) is False


def test_balanced_pool_excludes_aggregator_items() -> None:
    """balanced_pool must silently drop smol.ai and AINews-URL items before capping."""
    base = datetime.now(UTC)

    smol = Item.create(
        source="smol.ai",
        family=Family.META,
        title="AINews daily",
        url="https://smol.ai/news/today",
        published_at=base,
    )
    ainews = Item.create(
        source="rss:latent.space",
        family=Family.META,
        title="AINews: Latent Space edition",
        url="https://latent.space/p/ainews-june21",
        published_at=base,
    )
    normal = Item.create(
        source="arxiv",
        family=Family.ACADEMIA,
        title="Efficient long-context transformers",
        url="https://arxiv.org/abs/2606.00999",
        published_at=base,
    )

    pooled = pipeline.balanced_pool([smol, ainews, normal], per_source=20)
    ids = {it.id for it in pooled}
    assert smol.id not in ids, "smol.ai item must be excluded from pool"
    assert ainews.id not in ids, "AINews mirror item must be excluded from pool"
    assert normal.id in ids, "normal arxiv item must remain in pool"


# --------------------------------------------------------------------------- #
# Scope addition — persist classified tiers
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_run_daily_persists_classified_tiers(wired: FakeRepo) -> None:
    """run_daily must upsert stories a second time after classify_day so that
    post-classification tiers (not the default MINOR) are canonical in the DB.
    When the day is notable, at least one persisted story must have a non-MINOR tier.
    """
    from aidigest.models import ImportanceTier

    await pipeline.run_ingest()

    wired.upsert_stories_calls.clear()  # ignore any calls made by run_process

    await pipeline.run_daily(date="2026-06-21")

    # There must be at least two upsert_stories calls after run_process:
    # one from run_process (stories built), one from run_daily post-classify_day.
    assert len(wired.upsert_stories_calls) >= 2, (
        "run_daily must call upsert_stories at least once after classify_day "
        "(in addition to the run_process upsert)"
    )

    # The last upsert_stories call must contain at least one story whose tier
    # is not the default MINOR — i.e. classification was actually persisted.
    last_call_stories = wired.upsert_stories_calls[-1]
    tiers = {st.tier for st in last_call_stories}
    assert tiers - {ImportanceTier.MINOR}, (
        "The post-classify_day upsert must include at least one non-MINOR tier; "
        f"got tiers={tiers!r}"
    )


def test_a_discovery_feed_item_is_an_ordinary_item_in_the_legacy_pool() -> None:
    from aidigest.process._signals import authority, engagement_score, is_aggregator_item

    item = Item.create(
        source="rss:techmeme",
        family=Family.META,
        title="Lab publishes a safety framework",
        url="https://www.example.com/news/framework",
        raw={"via": "https://www.techmeme.com/261205/p1#a261205p1", "publisher": "Example"},
    )
    assert not is_aggregator_item(item)
    assert 0.0 <= authority(item) <= 1.0 and engagement_score(item) == 0.0
    assert [it.id for it in pipeline.balanced_pool([item], per_source=20)] == [item.id]

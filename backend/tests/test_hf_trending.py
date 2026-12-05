"""Hugging Face trending models, with synthetic payloads."""

from __future__ import annotations

from datetime import UTC, datetime

from pytest_httpx import HTTPXMock

from aidigest.ingest._health import collecting
from aidigest.ingest.hf_trending import HfTrendingAdapter
from aidigest.models import Family

SINCE = datetime(2026, 12, 1, tzinfo=UTC)
URL = "https://huggingface.co/api/models?sort=trendingScore&limit=30"


def _model(model_id: str, created: str, **extra: object) -> dict:
    return {
        "id": model_id, "likes": 120, "downloads": 5000, "trendingScore": 99, "createdAt": created,
        "pipeline_tag": "text-generation", "library_name": "transformers", "tags": ["moe"], **extra,
    }


async def test_maps_models_with_rank_metrics_and_filters_old_ones(httpx_mock: HTTPXMock) -> None:
    httpx_mock.add_response(
        url=URL,
        json=[
            _model("Acme/Old-1B", "2026-05-01T00:00:00.000Z"),
            _model("Acme/New-7B", "2026-12-03T02:45:46.000Z"),
        ],
    )
    [item] = await HfTrendingAdapter(name="hf:trending-models").fetch(SINCE)
    assert item.title == "Acme/New-7B"
    assert item.url == "https://huggingface.co/Acme/New-7B"
    assert item.metrics == {"hf_likes": 120, "hf_downloads": 5000, "hf_trending": 2}
    assert item.published_at == datetime(2026, 12, 3, 2, 45, 46, tzinfo=UTC)
    assert item.family == Family.INDUSTRY and item.author == "Acme"
    assert "text-generation" in item.raw_text


async def test_id_follows_the_model_not_its_rank(httpx_mock: HTTPXMock) -> None:
    adapter = HfTrendingAdapter(name="hf:trending-models")
    httpx_mock.add_response(url=URL, json=[_model("Acme/M", "2026-12-03T00:00:00Z")])
    [first] = await adapter.fetch(SINCE)
    httpx_mock.add_response(
        url=URL, json=[_model("X/Y", "2026-12-03T00:00:00Z"), _model("Acme/M", "2026-12-03T00:00:00Z", likes=500)]
    )
    again = [i for i in await adapter.fetch(SINCE) if i.title == "Acme/M"]
    assert again[0].id == first.id and again[0].metrics["hf_trending"] == 2


async def test_limit_goes_into_the_request(httpx_mock: HTTPXMock) -> None:
    httpx_mock.add_response(url="https://huggingface.co/api/models?sort=trendingScore&limit=5", json=[])
    assert await HfTrendingAdapter(name="n", limit=5).fetch(SINCE) == []


async def test_html_instead_of_json_gives_nothing_and_notes_an_error(httpx_mock: HTTPXMock) -> None:
    httpx_mock.add_response(url=URL, text="<html><body>Maintenance</body></html>")
    with collecting() as seen:
        assert await HfTrendingAdapter(name="n").fetch(SINCE) == []
    assert seen.count == 1

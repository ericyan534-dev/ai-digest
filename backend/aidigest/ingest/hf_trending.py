"""Hugging Face trending models: new models the community is reacting to."""

from __future__ import annotations

from datetime import datetime

from aidigest.ingest._health import note_error
from aidigest.ingest._http import get_json
from aidigest.ingest._util import after, log, parse_dt
from aidigest.ingest.base import make_async_client
from aidigest.models import Family, Item

API = "https://huggingface.co/api/models"


class HfTrendingAdapter:
    def __init__(
        self,
        *,
        name: str,
        kind: str = "model",
        limit: int = 30,
        family: Family = Family.INDUSTRY,
    ) -> None:
        if kind != "model":
            raise ValueError(f"hf trending kind {kind!r} is not supported")
        self.name = name
        self.limit = limit
        self.family = family

    async def fetch(self, since: datetime) -> list[Item]:
        url = f"{API}?sort=trendingScore&limit={self.limit}"
        try:
            async with make_async_client() as client:
                data = await get_json(url, client=client)
        except Exception as exc:
            log.warning("hf trending failed: %s", exc)
            note_error(exc)
            return []
        if data is None:
            return []
        if not isinstance(data, list):
            note_error("hf trending returned a non-list payload")
            return []
        items: list[Item] = []
        for rank, model in enumerate(data, start=1):
            try:
                model_id = str(model.get("id") or "")
                created = parse_dt(model.get("createdAt"))
                if not model_id or not after(created, since):
                    continue
                page = f"https://huggingface.co/{model_id}"
                parts = [model.get("pipeline_tag"), model.get("library_name")]
                items.append(
                    Item.create(
                        source=self.name,
                        family=self.family,
                        title=model_id,
                        url=page,
                        author=model_id.split("/", 1)[0] if "/" in model_id else None,
                        published_at=created,
                        raw_text=" · ".join(str(p) for p in parts if p),
                        metrics={
                            "hf_likes": int(model.get("likes") or 0),
                            "hf_downloads": int(model.get("downloads") or 0),
                            "hf_trending": rank,
                        },
                        raw={"hf_model_id": model_id, "tags": model.get("tags") or []},
                    )
                )
            except Exception as exc:
                log.warning("hf trending skipped a bad model: %s", exc)
                note_error(exc)
        return items


__all__ = ["HfTrendingAdapter"]

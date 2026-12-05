"""GitHub release feeds for a list of repositories."""

from __future__ import annotations

from datetime import datetime

from aidigest.ingest._feed import entry_author, entry_text, fetch_feed, iter_recent_entries
from aidigest.ingest._health import note_error
from aidigest.ingest._util import log
from aidigest.models import Family, Item


def _tag(link: str) -> str:
    return link.rsplit("/releases/tag/", 1)[-1] if "/releases/tag/" in link else ""


class GithubReleasesAdapter:
    family = Family.INDUSTRY

    def __init__(self, *, name: str, repos: list[str]) -> None:
        self.name = name
        self.repos = repos

    # The feed lists a repository's latest releases, so one fetch covers any range.
    single_range = True

    async def fetch(self, since: datetime) -> list[Item]:
        return await self._fetch(since, None)

    async def fetch_range(self, start: datetime, end: datetime) -> list[Item]:
        """Releases updated in [start, end)."""
        return await self._fetch(start, end)

    async def _fetch(self, since: datetime, until: datetime | None) -> list[Item]:
        items: list[Item] = []
        for repo in self.repos:
            items.extend(await self._repo(repo, since, until))
        return items

    async def _repo(self, repo: str, since: datetime, until: datetime | None) -> list[Item]:
        try:
            parsed = await fetch_feed(f"https://github.com/{repo}/releases.atom")
        except Exception as exc:
            log.warning("github releases %s failed: %s", repo, exc)
            note_error(exc)
            return []
        out: list[Item] = []
        for entry, published in iter_recent_entries(parsed, since):
            if until is not None and published >= until:
                continue
            try:
                link = entry.get("link") or ""
                tag = _tag(link) or (entry.get("title") or "").split(":")[0].strip()
                if not tag:
                    continue
                out.append(
                    Item.create(
                        source=self.name,
                        family=self.family,
                        title=f"{repo} {tag}",
                        url=link or None,
                        author=entry_author(entry),
                        published_at=published,
                        raw_text=entry_text(entry),
                        raw={"repo": repo, "tag": tag, "release_title": entry.get("title")},
                    )
                )
            except Exception as exc:
                log.warning("github releases %s skipped a bad entry: %s", repo, exc)
                note_error(exc)
        return out


__all__ = ["GithubReleasesAdapter"]

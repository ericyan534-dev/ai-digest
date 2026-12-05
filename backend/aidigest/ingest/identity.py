"""Canonical URLs and identity keys, so the same story is recognisable across sources.

An item's identity keys come from its own URL and `raw["arxiv_id"]` (forms
`url:`, `arxiv:`, `gh:`, `hf:`, `doi:`) and from everything its text links to
(the same forms behind a `link:` prefix). Two items sharing an own
key are the same thing; an own key matching another item's link key means one
discusses the other.
"""

from __future__ import annotations

import re
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from aidigest.models import Item

MAX_LINKS = 40

_TRACKING_PARAMS = frozenset(
    {"ref", "ref_src", "source", "fbclid", "gclid", "mc_cid", "mc_eid"}
)
_SOCIAL_HOSTS = frozenset({"x.com", "twitter.com"})
_SOCIAL_PARAMS = frozenset({"s", "t"})

_ARXIV_ID = r"(?:\d{4}\.\d{4,5}|[a-z\-]+(?:\.[A-Za-z]{2})?/\d{7})"
_ARXIV_PATH = re.compile(rf"^/(?:abs|pdf)/({_ARXIV_ID})(?:v\d+)?(?:\.pdf)?$")
_HF_PAPER_PATH = re.compile(rf"^/papers/({_ARXIV_ID})(?:v\d+)?$")
_ARXIV_BARE = re.compile(rf"^({_ARXIV_ID})(?:v\d+)?$")

_GH_RESERVED = frozenset(
    {
        "about", "apps", "collections", "enterprise", "events", "explore", "features",
        "issues", "login", "marketplace", "notifications", "orgs", "pricing", "pulls",
        "search", "security", "settings", "sponsors", "topics", "trending",
    }
)
_HF_RESERVED = frozenset(
    {
        "papers", "blog", "spaces", "datasets", "docs", "collections", "organizations",
        "settings", "models", "join", "login", "api", "learn", "tasks", "pricing", "new",
    }
)

_BARE_URL = re.compile(r"https?://[^\s<>\"'\])]+", re.IGNORECASE)
_TRAILING_PUNCT = ".,;:!?"


def canonical_url(url: str) -> str:
    """The form of `url` that two links to the same page share.

    Raises ValueError for a URL that cannot be parsed (e.g. an unclosed IPv6 host).
    """
    parts = urlsplit(url.strip())
    host = parts.netloc.lower().removeprefix("www.")
    path = parts.path.rstrip("/")
    if host == "arxiv.org" and (m := _ARXIV_PATH.match(path)):
        return f"https://arxiv.org/abs/{m.group(1)}"
    if host == "huggingface.co" and (m := _HF_PAPER_PATH.match(path)):
        return f"https://arxiv.org/abs/{m.group(1)}"
    dropped = _TRACKING_PARAMS | (_SOCIAL_PARAMS if host in _SOCIAL_HOSTS else frozenset())
    query = sorted(
        (k, v)
        for k, v in parse_qsl(parts.query, keep_blank_values=True)
        if not k.startswith("utm_") and k not in dropped
    )
    return urlunsplit((parts.scheme.lower(), host, path, urlencode(query), ""))


def _schemeless(url: str) -> str:
    """A canonical URL without its scheme, so http and https forms of a page match."""
    return url.split("://", 1)[-1]


def _try_canonical(url: str) -> str | None:
    try:
        return canonical_url(url)
    except ValueError:
        return None


def extract_links(text: str) -> list[str]:
    """Canonical URLs mentioned in `text`, in order of appearance, at most MAX_LINKS."""
    found: list[str] = []
    seen: set[str] = set()
    for match in _BARE_URL.finditer(text or ""):
        link = _try_canonical(match.group(0).rstrip(_TRAILING_PUNCT))
        if link is not None and link not in seen:
            seen.add(link)
            found.append(link)
            if len(found) == MAX_LINKS:
                break
    return found


def _keys_for_url(url: str) -> list[str]:
    """Every key one canonical URL gives: the URL itself plus any entity it names."""
    keys = [f"url:{_schemeless(url)}"]
    parts = urlsplit(url)
    segments = [s for s in parts.path.split("/") if s]
    host = parts.netloc
    if host == "arxiv.org" and (m := _ARXIV_PATH.match(parts.path)):
        keys.append(f"arxiv:{m.group(1)}")
    elif host == "github.com" and len(segments) >= 2 and segments[0].lower() not in _GH_RESERVED:
        keys.append(f"gh:{segments[0]}/{segments[1]}".lower())
    elif host == "huggingface.co" and len(segments) >= 2 and segments[0] not in _HF_RESERVED:
        keys.append(f"hf:{segments[0]}/{segments[1]}".lower())
    elif host in {"doi.org", "dx.doi.org"} and parts.path.startswith("/10."):
        keys.append(f"doi:{parts.path[1:]}".lower())
    return keys


def _own_keys(item: Item) -> list[str]:
    keys: list[str] = []
    own = _try_canonical(item.url) if item.url else None
    if own is not None:
        keys.extend(_keys_for_url(own))
    arxiv_id = item.raw.get("arxiv_id")
    if isinstance(arxiv_id, str) and (m := _ARXIV_BARE.match(arxiv_id.strip())):
        keys.append(f"arxiv:{m.group(1)}")
    return keys


def _links_of(item: Item) -> list[str]:
    own = _try_canonical(item.url) if item.url else None
    links = extract_links(f"{item.raw_text}\n{item.full_text}")
    return [link for link in links if own is None or _schemeless(link) != _schemeless(own)]


def identity_keys(item: Item) -> list[str]:
    """The item's own keys followed by `link:`-prefixed keys for what it links to."""
    keys = _own_keys(item)
    for link in _links_of(item):
        keys.extend(f"link:{k}" for k in _keys_for_url(link))
    return list(dict.fromkeys(keys))


def with_identity(item: Item) -> Item:
    """A copy of `item` carrying its outbound links and identity keys."""
    return item.model_copy(
        update={"links": _links_of(item), "identity_keys": identity_keys(item)}
    )


__all__ = ["canonical_url", "extract_links", "identity_keys", "with_identity"]

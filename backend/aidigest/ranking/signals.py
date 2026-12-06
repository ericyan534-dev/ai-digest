"""The six per-event signals. Pure functions; no I/O.

Engagement counts are never compared across sources: an item's engagement is
turned into a percentile within its own source's recent values.
"""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlsplit

from aidigest.events.models import Event, ItemFacts, Role
from aidigest.ingest.config import load_sources, source_by_name
from aidigest.models import Item
from aidigest.ranking import tuning
from aidigest.ranking.models import Signals

_ENGAGEMENT_KEYS = ("upvotes", "hf_upvotes", "hf_likes")
# Authority of an article found through a discovery feed from a site we do not follow.
DISCOVERED_PUBLISHER_AUTHORITY = 0.6


@dataclass(frozen=True)
class Member:
    """An item that belongs to an event, with its facts and its role in the event."""

    item: Item
    facts: ItemFacts | None
    role: Role


def configured_authority(source: str) -> float:
    """Authority of a configured source; unknown sources get the default."""
    spec = source_by_name(source)
    return spec.authority if spec is not None else tuning.DEFAULT_AUTHORITY


def configured_aggregator(source: str) -> bool:
    """Whether a configured source is an aggregator; unknown sources are not."""
    spec = source_by_name(source)
    return spec.aggregator if spec is not None else False


def configured_discovery(source: str) -> bool:
    """Whether a configured source is a discovery feed: its items are articles found
    through a curated headline list, each a report by its own publisher."""
    spec = source_by_name(source)
    return spec.discovery if spec is not None else False


_TWO_PART_SUFFIXES = frozenset(
    {
        "co.uk", "org.uk", "ac.uk", "gov.uk", "co.jp", "ne.jp", "or.jp", "co.kr", "co.in",
        "co.nz", "com.au", "com.br", "com.cn", "com.tw", "com.hk", "com.sg",
    }
)  # fmt: skip
# Hosting platforms: each subdomain is a different author, so the whole host is the site.
_PLATFORM_SUFFIXES = frozenset(
    {
        "github.io", "substack.com", "medium.com", "wordpress.com", "blogspot.com",
        "notion.site", "vercel.app", "netlify.app", "pages.dev", "hashnode.dev", "ghost.io",
        "bearblog.dev", "mirror.xyz",
    }
)  # fmt: skip
# Sites where the first path segment is the account or organisation.
_ACCOUNT_HOSTS = frozenset({"github.com", "huggingface.co", "x.com", "twitter.com", "gitlab.com"})


def registrable_domain(url: str | None) -> str | None:
    """The domain a URL belongs to (`bloomberg.com` for `https://www.bloomberg.com/x`)."""
    host = _hostname(url)
    labels = host.split(".")
    if len(labels) < 2:
        return None
    keep = 3 if ".".join(labels[-2:]) in _TWO_PART_SUFFIXES and len(labels) >= 3 else 2
    return ".".join(labels[-keep:])


def _hostname(url: str | None) -> str:
    try:
        return (urlsplit(url or "").hostname or "").lower().removeprefix("www.")
    except ValueError:
        return ""


def site_key(url: str | None) -> str | None:
    """Who published a page: its registrable domain; the full host on a hosting platform
    (every author has their own); host and account on sites that host many accounts."""
    host = _hostname(url)
    if any(host == p or host.endswith(f".{p}") for p in _PLATFORM_SUFFIXES):
        return host
    if host in _ACCOUNT_HOSTS:
        segments = [seg for seg in urlsplit(url or "").path.split("/") if seg]
        return f"{host}/{segments[0].lower()}" if segments else host
    return registrable_domain(url)


def _configured_domains() -> dict[str, float]:
    """Sites that configured sources publish on, with the highest authority among them."""
    out: dict[str, float] = {}
    for spec in load_sources():
        domain = site_key(spec.params.get("url")) if spec.enabled else None
        if domain and not spec.discovery and not spec.aggregator:
            out[domain] = max(out.get(domain, 0.0), spec.authority)
    return out


def publisher_identity(item: Item) -> str:
    """Who a discovered article counts as: its publisher, `pub:<site>`."""
    domain = site_key(item.url)
    return f"pub:{domain}" if domain else item.source


def configured_identity(source: str) -> str:
    """Who a configured source counts as: the site it publishes on (`pub:<site>`), so a
    discovered article and that publisher's own feed are one source."""
    spec = source_by_name(source)
    domain = site_key(spec.params.get("url") if spec is not None else None)
    return f"pub:{domain}" if domain else source


def publisher_authority(item: Item) -> float:
    """Authority of a discovered article: its publisher's if that site is a configured
    source, else the default for discovered publishers."""
    domain = site_key(item.url)
    return _configured_domains().get(domain or "", DISCOVERED_PUBLISHER_AUTHORITY)


def is_found(item: Item, discovery: Callable[[str], bool] = configured_discovery) -> bool:
    """Whether an item is an article found through a discovery feed."""
    return discovery(item.source) and bool(item.raw.get("via"))


def is_fallback(item: Item, discovery: Callable[[str], bool] = configured_discovery) -> bool:
    """A discovery-feed entry that kept its feed permalink because no article link was
    found: it is the feed's own item and carries nothing as a source."""
    return discovery(item.source) and not item.raw.get("via")


def source_identity(item: Item) -> str:
    """The outlet an item counts as, for breadth and every count of distinct sources.

    An article found through a discovery feed is its publisher's own report
    (`pub:<site>`); a configured feed counts as the site it publishes on, so the two
    are one outlet; any other source is itself.
    """
    return publisher_identity(item) if is_found(item) else configured_identity(item.source)


# Roles that talk about an event rather than carry it.
_NOT_CARRYING = frozenset({"recap", "discussion", "reaction"})


def carrying_sources(
    members: list[Member], *, aggregator: Callable[[str], bool] = configured_aggregator
) -> set[str]:
    """Distinct outlets carrying the event themselves, the primary's included.

    Recaps, discussion threads, reactions and aggregators do not count.
    """
    return {
        source_identity(m.item)
        for m in members
        if m.role not in _NOT_CARRYING and not aggregator(m.item.source) and not is_fallback(m.item)
    }


def independent_sources(
    members: list[Member], *, aggregator: Callable[[str], bool] = configured_aggregator
) -> int:
    """How many outlets carry the event themselves (``carrying_sources``)."""
    return len(carrying_sources(members, aggregator=aggregator))


def outlets_besides_primary(
    members: list[Member],
    primary: Member | None,
    *,
    aggregator: Callable[[str], bool] = configured_aggregator,
) -> int:
    """Carrying outlets other than the primary item's, as the checklist counts them."""
    outlets = carrying_sources(members, aggregator=aggregator)
    if primary is not None:
        outlets.discard(source_identity(primary.item))
    return len(outlets)


def engagement_value(item: Item) -> float | None:
    """The item's main count: upvotes, else hf_upvotes, else hf_likes, else None."""
    return metrics_engagement(item.metrics)


def metrics_engagement(metrics: dict[str, Any]) -> float | None:
    """The main count in a metrics mapping, as ``engagement_value`` reads it."""
    for key in _ENGAGEMENT_KEYS:
        value = metrics.get(key)
        if value is not None:
            return float(value)
    return None


def percentile(value: float, reference: list[float]) -> float:
    """Share of reference values at or below ``value``; 0.5 with fewer than 2 values."""
    if len(reference) < 2:
        return 0.5
    return bisect_right(sorted(reference), value) / len(reference)


def type_prior(
    event: Event,
    members: list[Member],
    *,
    aggregator: Callable[[str], bool] = configured_aggregator,
) -> float:
    """The prior for the event's type, raised to a floor that grows with independent outlets."""
    prior = tuning.TYPE_PRIOR.get(event.event_type, tuning.TYPE_PRIOR["other"])
    outlets = independent_sources(members, aggregator=aggregator)
    if outlets >= 3:
        return max(prior, tuning.TYPE_PRIOR_FLOOR_3)
    if outlets >= 2:
        return max(prior, tuning.TYPE_PRIOR_FLOOR_2)
    return prior


def compute(
    event: Event,
    members: list[Member],
    *,
    reference: dict[str, list[float]],
    has_parent: bool,
    authority: Callable[[str], float] = configured_authority,
    aggregator: Callable[[str], bool] = configured_aggregator,
    discovery: Callable[[str], bool] = configured_discovery,
) -> Signals:
    """Score one event on the six signals from its members.

    An item found through a discovery feed counts as its publisher's own report: for
    breadth and authority it is `pub:<publisher site>` with the publisher's authority,
    and it also counts as pickup.
    """

    def found(item: Item) -> bool:
        return is_found(item, discovery)

    def authority_of(item: Item) -> float:
        return publisher_authority(item) if found(item) else authority(item.source)

    breadth_authority: dict[str, float] = {}
    for m in members:
        if m.role != "recap" and not aggregator(m.item.source):
            if is_fallback(m.item, discovery):
                continue
            key = source_identity(m.item)
            breadth_authority[key] = max(breadth_authority.get(key, 0.0), authority_of(m.item))
    x = sum(breadth_authority.values())
    breadth = x / (x + tuning.BREADTH_HALF)

    attention = 0.0
    for m in members:
        value = engagement_value(m.item)
        if value is not None:
            attention = max(attention, percentile(value, reference.get(m.item.source, [])))

    n_pickup = sum(
        1
        for m in members
        if aggregator(m.item.source) or discovery(m.item.source) or m.role == "recap"
    )
    pickup = n_pickup / (n_pickup + 1)

    primary = [authority_of(m.item) for m in members if m.role == "primary"]
    if primary:
        source_authority = max(primary)
    elif members:
        source_authority = tuning.NO_PRIMARY_AUTHORITY_FACTOR * max(
            authority_of(m.item) for m in members
        )
    else:
        source_authority = 0.0

    return Signals(
        breadth=breadth,
        attention=attention,
        pickup=pickup,
        authority=source_authority,
        type_prior=type_prior(event, members, aggregator=aggregator),
        novelty=tuning.FOLLOW_UP_NOVELTY if has_parent else 1.0,
    )

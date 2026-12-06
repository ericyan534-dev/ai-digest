"""Named thresholds and weights for ranking."""

from __future__ import annotations

# Breadth: summed source authority x maps to x / (x + BREADTH_HALF).
BREADTH_HALF = 1.5

# Authority assumed for a source missing from the source configuration.
DEFAULT_AUTHORITY = 0.5

# Share of the best member authority given to an event with no primary member.
NO_PRIMARY_AUTHORITY_FACTOR = 0.5

TYPE_PRIOR: dict[str, float] = {
    "model_release": 1.0,
    "evaluation": 0.8,
    "paper": 0.7,
    "product": 0.7,
    "incident": 0.7,
    "policy": 0.6,
    "funding": 0.6,
    "opinion": 0.3,
    "other": 0.3,
}

# Novelty of an event that continues an earlier one.
FOLLOW_UP_NOVELTY = 0.6

# Rank fusion: each signal contributes weight / (FUSION_K + rank).
FUSION_K = 60

# Type prior floor by independent outlets: news several outlets carry is news,
# whatever form its items take.
TYPE_PRIOR_FLOOR_2 = 0.7
# An event this many independent outlets carry is never typed opinion.
NEWS_MIN_OUTLETS = 2
TYPE_PRIOR_FLOOR_3 = 0.9
FUSION_WEIGHTS: dict[str, float] = {
    "breadth": 1.5,
    "attention": 1.5,
    "pickup": 1.0,
    "authority": 1.0,
    "type_prior": 0.75,
    "novelty": 0.5,
}

# Editorial checklist: events per model call and bounds applied to the reply.
CHECKLIST_BATCH_SIZE = 10
CHECKLIST_CONCURRENCY = 4
CHECKLIST_MAX_OUTLETS = 20
CHECKLIST_AFFECTS_MAX_CHARS = 160

# Event cards: sources listed before the rest are summarised as a count.
CARD_MAX_SOURCES = 8
CARD_FACT_MAX_CHARS = 300

# List ranking: events offered to the model and independent shuffled calls.
RANK_LIST_SIZE = 40
# Widely carried or authoritative events outside that top are also offered, up
# to this many events in all.
RANK_LIST_MAX = 60
FORCED_MIN_SOURCES = 2  # independent non-recap sources
FORCED_TYPES = frozenset({"model_release", "funding", "policy", "incident"})
FORCED_MIN_AUTHORITY = 0.8  # for an event of a forced type
RANK_SHUFFLES = 3

# Day tier: history needed before percentiles are trusted, and the cut-offs.
TIER_MIN_HISTORY = 14
TIER_BREAKTHROUGH_PERCENTILE = 0.97
TIER_BREAKTHROUGH_MIN_OUTLETS = 3
TIER_QUIET_PERCENTILE = 0.33

# Personal score: a description's word overlap counts at this share of a cosine.
PERSONAL_LEXICAL_WEIGHT = 0.8

# Personal rerank: events, by personal score, that the model reorders.
PERSONAL_RERANK_SIZE = 30

# Papers funnel: kept by relevance, fused, then read by the model.
PAPERS_RELEVANT = 100
PAPERS_READ = 30
PAPERS_RRF_K = 60
PAPER_ABSTRACT_MAX_CHARS = 1500  # also the cut for the title
PAPERS_MAX_PICKS = 8
PAPERS_FALLBACK_PICKS = 6
PAPER_REASON_MAX_CHARS = 300
PAPERS_TREND_MAX_CHARS = 700

# Interests and mutes are embedded with the task type the event embeddings use,
# so cosines between them are on one scale.
EMBED_TASK_TYPE = "CLUSTERING"

# An event whose centred cosine to a mute's embedding reaches this is muted.
MUTE_COSINE = 0.45

# Fewer usable paper picks than this are topped up from the fused paper rank.
PAPERS_MIN_PICKS = 5

# Selection: how the ranked day is assembled.
PAPER_AS_NEWS_BREADTH = 0.6  # a paper this widely covered also competes as news
TOP_STORIES = 5
TOP_MIN_STRENGTH = 0.35  # a top story needs at least this signal strength
BRIEFS = 14
# The first briefs follow the list ranking's order after the top stories; the
# rest come from the personal rerank.
BRIEF_EDITORIAL = 8
PULSE_COUNT = 3

# An event whose primary item was published this long before the window start
# cannot lead or be a top story (it may still be a brief).
STALE_LEAD_HOURS = 72

# Days of history: per-source engagement for percentiles, and the event
# embeddings added to the window's for the corpus mean.
REFERENCE_DAYS = 30

# Days of recorded daily top scores the day's tier is judged against.
TIER_HISTORY_DAYS = 180

# Window used when no earlier daily issue exists.
DEFAULT_WINDOW_HOURS = 36

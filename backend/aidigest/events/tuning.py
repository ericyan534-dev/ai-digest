"""Named thresholds and limits for the event pipeline."""

from __future__ import annotations

# Most entities kept on an event, most frequent across its members first.
EVENT_MAX_ENTITIES = 12

# A community post below this engagement score whose title has no AI keyword is
# marked irrelevant without asking the model.
LOW_SIGNAL_ENGAGEMENT = 0.02

# Item extraction.
EXTRACT_BATCH_SIZE = 8
EXTRACT_CONCURRENCY = 4
EXTRACT_TEXT_CHARS = 1500  # characters of item text shown to the model
FACT_WHAT_MAX_CHARS = 240
FACT_MAX_ENTITIES = 8
PAPER_AUTHOR_ENTITIES = 3
# An extracted event date further than this from the publication date is discarded.
EVENT_DATE_MAX_DRIFT_DAYS = 400

# Embeddings of facts.
EMBED_BATCH_SIZE = 100

# Events further apart in time than this are never candidates for an item.
MAX_DAYS_APART = 10

# Reciprocal-rank fusion damping constant: larger values flatten the gap
# between neighbouring ranks.
RRF_K = 60

# Candidates returned per item by default.
CANDIDATE_TOP_N = 5

# Assignment bands on the top candidate. Attach without the model when the
# cosine is at least ATTACH_COSINE, entities overlap at all and the dates are at
# most ATTACH_MAX_DAYS apart. Open a new event without the model when there is
# no candidate, or its cosine is missing or under NEW_COSINE and both entity and
# word overlap are under NEW_MAX_OVERLAP. Everything between goes to the model.
ATTACH_COSINE = 0.75
ATTACH_MAX_DAYS = 3
NEW_COSINE = 0.30
NEW_MAX_OVERLAP = 0.1

# Assignment runs: events updated this recently are candidates; the list is
# reloaded after this many items; the embedding mean covers this many days.
ACTIVE_EVENT_DAYS = 7
ASSIGN_RELOAD_EVERY = 50
MEAN_WINDOW_DAYS = 30
# Most events followed through ``merged_into`` before giving up.
MAX_MERGE_HOPS = 20

# Failed model readings of one item before it is stored as irrelevant and dropped.
EXTRACT_MAX_ATTEMPTS = 3

# Consolidation: two open events first seen at most MERGE_MAX_DAYS apart, with a
# centred cosine of at least MERGE_COSINE and a shared entity, are put to the model.
MERGE_COSINE = 0.70
MERGE_MAX_DAYS = 7

# Assignment runs that may leave one item unassigned before it opens its own event
# by rule without asking the model again.
MAX_ASSIGN_ATTEMPTS = 2

# Grouping-quality sampling: each quota is split between the boundary (the pairs
# most likely to be wrong) and a uniform random draw. No event contributes more
# than PAIR_EVENT_CAP pairs to the boundary stratum; the uniform one has no cap.
# Boundary cross pairs come from each item's PAIR_CROSS_NEIGHBOURS most similar
# items in other events. The labeller sees the first PAIR_TEXT_CHARS characters
# of each item's text.
PAIR_EVENT_CAP = 3
PAIR_CROSS_NEIGHBOURS = 5
PAIR_TEXT_CHARS = 600
# Random draws tried per wanted uniform cross pair before giving up.
PAIR_UNIFORM_TRIES = 50

# A second new-event band: moderate similarity with nothing in common (no shared
# entity, at most this much word overlap) is a different story, not a question.
NEW_COSINE_NO_OVERLAP = 0.45
NEW_MAX_LEXICAL_NO_OVERLAP = 0.05

# The attach band also needs evidence beyond the vector: more than one shared
# entity, or at least this much word overlap. Otherwise the model decides.
ATTACH_MIN_LEXICAL = 0.15

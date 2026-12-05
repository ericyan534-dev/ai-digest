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

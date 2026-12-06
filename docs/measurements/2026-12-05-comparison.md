# New pipeline against the current one, 2026-12-05

Both pipelines are scored against the same reference: events that AINews and TLDR AI both carried ("consensus events"), and each day's consensus lead. A story counts only if the pipeline had it by the time of its first issue after the reference published it. The reference newsletters' own posts are never counted as candidates.

## Same 22 news dates (2026-11-13 to 2026-12-04)

39 consensus events, 17 days with a consensus lead. The new pipeline's days were replayed in date order from stored items, each ranked as of its own cutoff.

| Measure | Current pipeline | New pipeline | Target |
|---|---|---|---|
| Event in the item pool in time | 10 of 39 (26%) | 28 of 39 (72%) | |
| Event in the issue | 8 of 39 (21%) | 16 of 39 (41%) | 70% |
| Day's lead in the pool in time | 7 of 17 | 13 of 17 | |
| Day's lead in the issue's top three | 3 of 17 (18%) | 6 of 17 (35%) | 80% |

Sources: `2026-12-05-legacy.md` (current pipeline, these dates taken from its 62-day table) and `2026-12-05-ranked.md` (new pipeline).

## Current pipeline over 62 days (2026-10-04 to 2026-12-04)

125 consensus events, 49 lead days.

| Measure | Value |
|---|---|
| Event in the item pool in time | 41.6% |
| Event grouped into a story | 25.6% |
| Event in the issue | 31.2% |
| Day's lead in the pool in time | 55.1% |
| Day's lead in the issue's top three | 24.5% |

## Event grouping quality (new pipeline)

Sampled item pairs labelled by a model (`2026-12-05-event-quality.md`).

| Sample | Result |
|---|---|
| Random pairs placed in the same event | 0 wrong of 40 (precision 100%, 95% interval 91% to 100%) |
| Random pairs placed in different events | 0 missed merges of 40 (at most 8.8% at 95%) |
| Hardest same-event pairs | 8 wrong of 40 |
| Most similar different-event pairs | 2 missed merges of 40 |

## Where the new pipeline still misses

- **Selection.** Twelve of the 28 events that reached the pool were not selected, and seven of the 13 leads that reached the pool were not in the top three. Both rates are well below their targets.
- **Running stories.** An event was considered only in the window where it first appeared. A story that develops over days (a chief executive's resignation, then reinstatement: 11 items from three sources) was never placed after its first day.
- **News typed by the form of its first item.** Multi-source stories whose first item was an essay or an interview were typed as opinion and ranked low.
- **Sources.** Eleven of the 39 events had no event at all: lab announcements, funding rounds and product launches that none of the registry's sources carried in time. A curated headline feed is now followed to the articles it points at; its effect is not yet measured.
- **Fetch latency.** Ingest used to run with the digest; reading and grouping now run on the three-hourly ingest schedule.

## Cost

Per day: ranking $0.30 to $0.42 and writing $0.29 to $0.75. Fact extraction about $0.003 per item read; event assignment about $0.65 per day of items.

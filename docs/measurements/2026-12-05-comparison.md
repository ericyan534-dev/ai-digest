# New pipeline against the current one, 2026-12-05

Both pipelines are scored against the same reference: events that AINews and TLDR AI both carried ("consensus events"), and each day's consensus lead. A story counts only if the pipeline had it by the time of its first issue after the reference published it. The reference newsletters' own posts are never counted as candidates.

## Same six news dates (2026-11-29 to 2026-12-04)

13 consensus events, 4 days with a consensus lead. The sample is small; read the direction, not the decimals.

| Measure | Current pipeline | New pipeline |
|---|---|---|
| Event in the item pool in time | 2 of 13 (15%) | 10 of 13 (77%) |
| Event grouped into a story or event | 1 of 13 (8%) | 9 of 13 (69%) |
| Event in the issue | 1 of 13 (8%) | 3 of 13 (23%) |
| Day's lead in the pool in time | 1 of 4 | 3 of 4 |
| Day's lead in the issue's top three | 0 of 4 | 2 of 4 |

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

- **Selection.** Seven of the ten events that reached the pool were not selected for the issue. Coverage in the issue (23%) is far below the 70% target, and the lead rate (2 of 4) is below the 80% target.
- **Event type taken from one item.** A two-source story about a lab delaying its next model was typed as an opinion because its first item was an essay, and it received no slot.
- **Funding news.** A $3B funding round was carried only by the reference newsletter; no source in the registry reported it.
- **Fetch latency.** Ingest runs with the digest, so an article published at 15:59 UTC was fetched 13 hours later, after that day's issue.

## Cost

Six shadow days: ranking $0.30 to $0.42 and writing $0.29 to $0.75 per day. Fact extraction about $0.003 per item read; event assignment about $2 for a week of items.

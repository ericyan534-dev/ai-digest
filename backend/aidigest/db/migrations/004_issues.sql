CREATE TABLE IF NOT EXISTS issues (
    id           TEXT PRIMARY KEY,                  -- 'daily-YYYY-MM-DD' | 'weekly-YYYY-Www'
    kind         TEXT NOT NULL CHECK (kind IN ('daily','weekly')),
    window_start TIMESTAMPTZ NOT NULL,
    window_end   TIMESTAMPTZ NOT NULL,              -- the cutoff the next issue starts from
    tier         TEXT NOT NULL DEFAULT 'notable',
    ranked       JSONB NOT NULL DEFAULT '{}'::jsonb, -- serialized RankedDay
    document     JSONB,                              -- the written issue
    created_at   TIMESTAMPTZ NOT NULL DEFAULT now(),
    published_at TIMESTAMPTZ
);
CREATE INDEX IF NOT EXISTS idx_issues_kind_end ON issues (kind, window_end DESC);

CREATE TABLE IF NOT EXISTS issue_events (
    issue_id  TEXT NOT NULL REFERENCES issues (id) ON DELETE CASCADE,
    event_id  TEXT NOT NULL REFERENCES events (id) ON DELETE CASCADE,
    placement TEXT NOT NULL,
    rank      INTEGER NOT NULL,
    PRIMARY KEY (issue_id, event_id)
);
CREATE INDEX IF NOT EXISTS idx_issue_events_event ON issue_events (event_id);

CREATE TABLE IF NOT EXISTS day_scores (
    day       DATE PRIMARY KEY,
    lead_strength REAL NOT NULL,
    tier      TEXT NOT NULL
);

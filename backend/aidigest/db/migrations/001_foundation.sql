CREATE TABLE IF NOT EXISTS source_runs (
    id            BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    run_id        TEXT NOT NULL,
    source        TEXT NOT NULL,
    started_at    TIMESTAMPTZ NOT NULL,
    duration_ms   INTEGER NOT NULL DEFAULT 0,
    status        TEXT NOT NULL CHECK (status IN ('ok','partial','empty','error')),
    http_status   INTEGER,
    error         TEXT,
    items_fetched INTEGER NOT NULL DEFAULT 0,
    items_new     INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_source_runs_source_time ON source_runs (source, started_at DESC);

CREATE TABLE IF NOT EXISTS llm_calls (
    id             BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    at             TIMESTAMPTZ NOT NULL DEFAULT now(),
    run_id         TEXT NOT NULL DEFAULT '',
    stage          TEXT NOT NULL DEFAULT '',
    model          TEXT NOT NULL,
    thinking       TEXT NOT NULL DEFAULT '',
    prompt_tokens  INTEGER NOT NULL DEFAULT 0,
    output_tokens  INTEGER NOT NULL DEFAULT 0,
    thought_tokens INTEGER NOT NULL DEFAULT 0,
    cost_usd       NUMERIC(12,6) NOT NULL DEFAULT 0,
    duration_ms    INTEGER NOT NULL DEFAULT 0,
    truncated      BOOLEAN NOT NULL DEFAULT FALSE,
    ok             BOOLEAN NOT NULL DEFAULT TRUE
);
CREATE INDEX IF NOT EXISTS idx_llm_calls_at ON llm_calls (at DESC);

CREATE TABLE IF NOT EXISTS reference_issues (
    id           TEXT PRIMARY KEY,                 -- '<curator>:YYYY-MM-DD'
    curator      TEXT NOT NULL,
    published_at TIMESTAMPTZ NOT NULL,
    url          TEXT NOT NULL,
    title        TEXT NOT NULL DEFAULT '',
    raw_text     TEXT NOT NULL,
    fetched_at   TIMESTAMPTZ NOT NULL DEFAULT now(),
    extracted_at TIMESTAMPTZ,
    extract_failed BOOLEAN NOT NULL DEFAULT FALSE
);

CREATE TABLE IF NOT EXISTS reference_events (
    id        BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    issue_id  TEXT NOT NULL REFERENCES reference_issues (id) ON DELETE CASCADE,
    position  INTEGER NOT NULL,
    is_lead   BOOLEAN NOT NULL DEFAULT FALSE,
    what      TEXT NOT NULL,
    who       TEXT[] NOT NULL DEFAULT '{}',
    url       TEXT
);
CREATE INDEX IF NOT EXISTS idx_reference_events_issue ON reference_events (issue_id);

CREATE TABLE IF NOT EXISTS consensus_events (
    id                 BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    news_date          DATE NOT NULL,
    what               TEXT NOT NULL,
    curators           TEXT[] NOT NULL,
    n_curators         INTEGER NOT NULL,
    lead_votes         INTEGER NOT NULL DEFAULT 0,
    is_consensus_lead  BOOLEAN NOT NULL DEFAULT FALSE,
    first_reference_at TIMESTAMPTZ NOT NULL,
    embedding          vector(1536)
);
CREATE INDEX IF NOT EXISTS idx_consensus_events_date ON consensus_events (news_date);

CREATE TABLE IF NOT EXISTS consensus_members (
    consensus_id       BIGINT NOT NULL REFERENCES consensus_events (id) ON DELETE CASCADE,
    reference_event_id BIGINT NOT NULL UNIQUE REFERENCES reference_events (id) ON DELETE CASCADE,
    PRIMARY KEY (consensus_id, reference_event_id)
);

CREATE TABLE IF NOT EXISTS consensus_windows (
    news_date DATE PRIMARY KEY,
    built_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS match_cache (
    consensus_id  BIGINT NOT NULL REFERENCES consensus_events (id) ON DELETE CASCADE,
    candidate_key TEXT NOT NULL,
    is_match      BOOLEAN NOT NULL,
    decided_at    TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (consensus_id, candidate_key)
);

CREATE TABLE IF NOT EXISTS item_facts (
    item_id      TEXT PRIMARY KEY REFERENCES items (id) ON DELETE CASCADE,
    relevant     BOOLEAN NOT NULL,
    kind         TEXT NOT NULL,
    event_type   TEXT NOT NULL DEFAULT 'other',
    what         TEXT NOT NULL DEFAULT '',
    entities     TEXT[] NOT NULL DEFAULT '{}',
    event_date   DATE,
    topic        TEXT NOT NULL DEFAULT 'other',
    embedding    vector(1536),
    method       TEXT NOT NULL DEFAULT 'llm',
    extracted_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS events (
    id              TEXT PRIMARY KEY,
    title           TEXT NOT NULL,
    event_type      TEXT NOT NULL DEFAULT 'other',
    topic           TEXT NOT NULL DEFAULT 'other',
    entities        TEXT[] NOT NULL DEFAULT '{}',
    event_date      DATE,
    first_seen_at   TIMESTAMPTZ NOT NULL,
    last_update_at  TIMESTAMPTZ NOT NULL,
    primary_item_id TEXT REFERENCES items (id) ON DELETE SET NULL,
    parent_event_id TEXT REFERENCES events (id) ON DELETE SET NULL,
    embedding       vector(1536),
    n_items         INTEGER NOT NULL DEFAULT 0,
    n_sources       INTEGER NOT NULL DEFAULT 0,
    status          TEXT NOT NULL DEFAULT 'open' CHECK (status IN ('open','merged')),
    merged_into     TEXT
);
CREATE INDEX IF NOT EXISTS idx_events_last_update ON events (last_update_at DESC);

CREATE TABLE IF NOT EXISTS event_items (
    event_id TEXT NOT NULL REFERENCES events (id) ON DELETE CASCADE,
    item_id  TEXT NOT NULL REFERENCES items (id) ON DELETE CASCADE,
    role     TEXT NOT NULL,
    added_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (event_id, item_id)
);
CREATE INDEX IF NOT EXISTS idx_event_items_item ON event_items (item_id);

CREATE TABLE IF NOT EXISTS event_keys (
    key      TEXT PRIMARY KEY,
    event_id TEXT NOT NULL REFERENCES events (id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS decisions (
    id      BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    run_id  TEXT NOT NULL DEFAULT '',
    stage   TEXT NOT NULL,
    subject TEXT NOT NULL,
    verdict TEXT NOT NULL,
    detail  JSONB NOT NULL DEFAULT '{}'::jsonb
);
CREATE INDEX IF NOT EXISTS idx_decisions_subject ON decisions (subject);

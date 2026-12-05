ALTER TABLE items ADD COLUMN IF NOT EXISTS full_text TEXT;
ALTER TABLE items ADD COLUMN IF NOT EXISTS full_text_status TEXT;      -- ok | skipped | failed | NULL (not tried)
ALTER TABLE items ADD COLUMN IF NOT EXISTS identity_keys TEXT[] NOT NULL DEFAULT '{}';
ALTER TABLE items ADD COLUMN IF NOT EXISTS links TEXT[] NOT NULL DEFAULT '{}';
CREATE INDEX IF NOT EXISTS idx_items_identity_keys ON items USING gin (identity_keys);

CREATE TABLE IF NOT EXISTS item_metrics (
    item_id     TEXT NOT NULL REFERENCES items (id) ON DELETE CASCADE,
    observed_at TIMESTAMPTZ NOT NULL,
    metrics     JSONB NOT NULL,
    PRIMARY KEY (item_id, observed_at)
);

CREATE TABLE IF NOT EXISTS item_discussions (
    item_id    TEXT PRIMARY KEY REFERENCES items (id) ON DELETE CASCADE,
    fetched_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    n_comments INTEGER NOT NULL DEFAULT 0,
    comments   JSONB NOT NULL DEFAULT '[]'::jsonb     -- [{"author","text","points","depth"}]
);

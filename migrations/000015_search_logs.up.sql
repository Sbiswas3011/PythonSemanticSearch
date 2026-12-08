CREATE TABLE search_logs (
    id             UUID PRIMARY KEY,
    endpoint       TEXT NOT NULL,
    method         TEXT NOT NULL,
    type           TEXT,                 -- 'text' | 'image' | 'search_id'
    status         INTEGER NOT NULL,
    query          TEXT NOT NULL DEFAULT '',
    filters        JSONB NOT NULL DEFAULT '{}'::jsonb,
    timings        JSONB NOT NULL DEFAULT '{}'::jsonb,
    first_image_id TEXT,
    confidence     DOUBLE PRECISION,
    response       JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at     TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX idx_search_logs_created_at ON search_logs (created_at DESC);
CREATE INDEX idx_search_logs_type ON search_logs (type);
CREATE TABLE extraction_audit (
    file_id BIGINT PRIMARY KEY REFERENCES files(id) ON DELETE CASCADE,
    expected_jpeg TEXT,
    extraction_status TEXT NOT NULL,
    extraction_errors JSONB,
    capture_key_status TEXT NOT NULL,
    audited_at TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX idx_extraction_audit_status
ON extraction_audit (extraction_status);

CREATE INDEX idx_extraction_audit_key_status
ON extraction_audit (capture_key_status);
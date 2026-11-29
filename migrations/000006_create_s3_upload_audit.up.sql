CREATE TABLE s3_upload_audit (
    object_key TEXT PRIMARY KEY,
    bucket TEXT NOT NULL,
    local_path TEXT,
    file_size BIGINT,
    status TEXT NOT NULL,
    error TEXT,
    uploaded_at TIMESTAMPTZ,
    updated_at TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX idx_s3_upload_audit_status
ON s3_upload_audit(status);
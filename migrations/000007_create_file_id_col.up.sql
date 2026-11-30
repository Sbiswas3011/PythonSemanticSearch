ALTER TABLE s3_upload_audit
ADD COLUMN file_id BIGINT;

CREATE INDEX idx_s3_upload_audit_file_id
ON s3_upload_audit (file_id);
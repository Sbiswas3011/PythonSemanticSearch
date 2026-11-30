ALTER TABLE s3_upload_audit
DROP COLUMN file_id;

DROP INDEX IF EXISTS idx_s3_upload_audit_file_id;
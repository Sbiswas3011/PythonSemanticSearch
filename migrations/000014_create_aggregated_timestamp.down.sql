DROP INDEX IF EXISTS idx_files_capture_datetime;

ALTER TABLE files
DROP COLUMN IF EXISTS capture_datetime;
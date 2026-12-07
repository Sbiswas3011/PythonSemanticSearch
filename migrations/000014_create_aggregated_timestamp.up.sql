ALTER TABLE files
ADD COLUMN capture_datetime TIMESTAMPTZ;

CREATE INDEX idx_files_capture_datetime
ON files (capture_datetime);
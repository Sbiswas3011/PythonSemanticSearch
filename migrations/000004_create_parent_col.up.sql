ALTER TABLE files
ADD COLUMN parent_capture_key UUID;

CREATE INDEX idx_files_parent_capture_key
ON files(parent_capture_key);
ALTER TABLE files
DROP COLUMN IF EXISTS derivedfrom_docid,
DROP COLUMN IF EXISTS derivedfrom_instanceid;
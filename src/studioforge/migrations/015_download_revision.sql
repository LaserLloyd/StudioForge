-- 015_download_revision.sql: the commit a download's files are fetched from (D93).
--
-- The 40-hex commit sha the repository listing named when the download was
-- queued (or the one the caller pinned with "revision"), so a resumed or
-- restarted transfer keeps reading the same commit the published sha256 came
-- from, and the library can say which commit a model file is. NULL for rows
-- written before this migration, which fetch from "main" as they always did.
ALTER TABLE downloads ADD COLUMN revision TEXT;

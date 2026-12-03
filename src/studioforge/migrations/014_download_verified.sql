-- 014_download_verified.sql: how a finished download was checked.
--
-- "sha256" when the bytes were hashed against the checksum the hub published,
-- "length-only" when only the size could be compared (no checksum, or a file
-- adopted from disk too large to re-hash). Written when the row completes and
-- read back at startup, so the answer survives a restart instead of turning
-- into null on the next boot. NULL for rows written before this migration
-- and for rows that have not finished.
ALTER TABLE downloads ADD COLUMN verified TEXT;

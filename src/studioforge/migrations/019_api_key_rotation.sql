-- 019_api_key_rotation.sql: replace a key's secret without downtime (D101).
--
-- Rotating a key gives the same row (id, name, scope, limits, and so the leases
-- and tenant registrations stamped with its id) a new secret, and keeps the old
-- one working until prev_expires_at. Only its hash is kept, like key_hash.
--   prev_hash          SHA-256 of the secret before the last rotation
--   prev_prefix        its display prefix, to tell which one a client still holds
--   prev_expires_at    when the old secret stops working
--   prev_last_used_at  last request made with the old secret after the rotation
--   rotated_at         when the last rotation happened
--   last_used_from     the address of the last recorded use
-- Every existing key keeps its hash, scope and expiry.
ALTER TABLE api_keys ADD COLUMN prev_hash TEXT;

ALTER TABLE api_keys ADD COLUMN prev_prefix TEXT;

ALTER TABLE api_keys ADD COLUMN prev_expires_at REAL;

ALTER TABLE api_keys ADD COLUMN prev_last_used_at REAL;

ALTER TABLE api_keys ADD COLUMN rotated_at REAL;

ALTER TABLE api_keys ADD COLUMN last_used_from TEXT;

CREATE UNIQUE INDEX IF NOT EXISTS idx_api_keys_prev_hash ON api_keys (prev_hash);

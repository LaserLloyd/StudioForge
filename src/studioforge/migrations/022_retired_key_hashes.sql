-- 022_retired_key_hashes.sql: every secret a rotation replaced (D101).
--
-- api_keys.prev_hash remembers one old secret, for the overlap. A secret replaced
-- because it leaked must stay refused for good, also when the same value stands in
-- server.api_key, which would otherwise be adopted again as the admin key "legacy".
-- SHA-256 only, like api_keys.key_hash.
CREATE TABLE IF NOT EXISTS retired_key_hashes (
    key_hash   TEXT PRIMARY KEY,
    key_id     TEXT NOT NULL,
    retired_at REAL NOT NULL
);

INSERT OR IGNORE INTO retired_key_hashes (key_hash, key_id, retired_at)
    SELECT prev_hash, id, COALESCE(rotated_at, created_at) FROM api_keys
    WHERE prev_hash IS NOT NULL;

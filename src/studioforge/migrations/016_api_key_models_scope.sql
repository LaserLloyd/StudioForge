-- 016_api_key_models_scope.sql: the "models" key scope (D93).
--
-- api_keys.scope was CHECKed against read, inference and admin (009). A
-- "models" key -- inference plus queueing, cancelling and listing downloads,
-- nothing else an admin key may do -- needs the constraint widened, and SQLite
-- cannot alter a CHECK in place, so the table is rebuilt with the same
-- columns, every row copied as it is, and the index recreated. No existing
-- key changes scope.
CREATE TABLE api_keys_new (
    id             TEXT PRIMARY KEY,
    name           TEXT NOT NULL,
    scope          TEXT NOT NULL CHECK (scope IN ('read', 'inference', 'models', 'admin')),
    key_hash       TEXT NOT NULL UNIQUE,
    prefix         TEXT NOT NULL,
    created_at     REAL NOT NULL,
    expires_at     REAL,
    last_used_at   REAL,
    rate_limit_rpm INTEGER,
    revoked_at     REAL,
    created_by     TEXT
);

INSERT INTO api_keys_new (id, name, scope, key_hash, prefix, created_at, expires_at,
                          last_used_at, rate_limit_rpm, revoked_at, created_by)
    SELECT id, name, scope, key_hash, prefix, created_at, expires_at,
           last_used_at, rate_limit_rpm, revoked_at, created_by
    FROM api_keys;

DROP TABLE api_keys;

ALTER TABLE api_keys_new RENAME TO api_keys;

CREATE INDEX IF NOT EXISTS idx_api_keys_active ON api_keys (revoked_at, expires_at);

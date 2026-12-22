-- SPDX-License-Identifier: MIT-0
-- The broker's own tables (docs/BROKER.md, D110). The same text as broker/schema.sql, with a test
-- that keeps it so. Additive: an older build opens this database and ignores them.

CREATE TABLE IF NOT EXISTS broker_items (
    kind TEXT NOT NULL,            -- lease | request | override | meta
    id   TEXT NOT NULL,
    body TEXT NOT NULL,            -- JSON as the broker core wrote it
    PRIMARY KEY (kind, id)
) WITHOUT ROWID;

CREATE TABLE IF NOT EXISTS broker_audit (
    id     INTEGER PRIMARY KEY AUTOINCREMENT,
    at     REAL NOT NULL,          -- Unix seconds
    tenant TEXT,                   -- whose it was, NULL for nobody in particular
    line   TEXT NOT NULL           -- audit-entry.schema.json without id, at and tenant
);
CREATE INDEX IF NOT EXISTS broker_audit_at ON broker_audit (at);

CREATE TABLE IF NOT EXISTS broker_policy (
    id        INTEGER PRIMARY KEY CHECK (id = 1),
    document  TEXT NOT NULL,       -- policy.schema.json
    rotations TEXT NOT NULL        -- {new key id: old key id}
);

-- SPDX-License-Identifier: MIT-0
-- The broker's own tables. Additive: nothing here touches a table of an older version, so an
-- older build opens the same database and ignores them.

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

-- What was decided, and why (docs/BROKER.md section 17, rule 9). Bounded.
CREATE TABLE IF NOT EXISTS broker_decisions (
    id     INTEGER PRIMARY KEY AUTOINCREMENT,
    at     REAL NOT NULL,          -- Unix seconds
    tenant TEXT,
    line   TEXT NOT NULL           -- JSON
);

-- How the last run of the server used this file, so that a crash is noticed.
CREATE TABLE IF NOT EXISTS broker_run (
    id    INTEGER PRIMARY KEY CHECK (id = 1),
    mode  TEXT NOT NULL,           -- observe | enforce
    clean INTEGER NOT NULL,        -- 0 while it runs, 1 after an orderly end
    at    REAL NOT NULL
);

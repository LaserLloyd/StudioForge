-- D104: notices (one row per episode of a condition) and named launch presets.
-- Additive only: no existing table changes, so an older build ignores both.

CREATE TABLE IF NOT EXISTS notices (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    key           TEXT NOT NULL,
    kind          TEXT NOT NULL,
    severity      TEXT NOT NULL,
    subject       TEXT NOT NULL,
    message       TEXT NOT NULL,
    action        TEXT NOT NULL,
    raised_at     REAL NOT NULL,
    updated_at    REAL NOT NULL,
    resolved_at   REAL,
    read_at       REAL,
    webhook       INTEGER NOT NULL DEFAULT 1,
    send_event    TEXT,
    send_attempts INTEGER NOT NULL DEFAULT 0,
    send_after    REAL NOT NULL DEFAULT 0
);

-- At most one open episode per condition, whoever writes it.
CREATE UNIQUE INDEX IF NOT EXISTS idx_notices_open ON notices (key) WHERE resolved_at IS NULL;

CREATE INDEX IF NOT EXISTS idx_notices_updated ON notices (updated_at);

CREATE TABLE IF NOT EXISTS setting_presets (
    name        TEXT PRIMARY KEY COLLATE NOCASE,
    values_json TEXT NOT NULL,
    note        TEXT NOT NULL,
    created_at  REAL NOT NULL,
    updated_at  REAL NOT NULL
);

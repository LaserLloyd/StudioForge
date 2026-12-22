-- 017_model_files.sql: what the owner writes about a model, and what is known
-- about its files (D100).
--
-- model_notes is deliberately not part of model_settings: a tag or a note is
-- not a launch setting, must not make a model look as if it had overrides, and
-- must not trigger a reload.
CREATE TABLE IF NOT EXISTS model_notes (
    model_id   TEXT PRIMARY KEY,
    tags_json  TEXT NOT NULL,
    note       TEXT NOT NULL,
    updated_at REAL NOT NULL
);

-- The checksum a repository published for a file this server downloaded. The
-- downloads table has it too, but finished rows there are pruned after 30 days,
-- and "is this file still what I downloaded?" is asked long after that. Filled
-- from the download rows before they are pruned. path_key is the normalised
-- absolute path (case-folded on Windows).
CREATE TABLE IF NOT EXISTS file_hashes (
    path_key    TEXT PRIMARY KEY,
    path        TEXT NOT NULL,
    repo_id     TEXT,
    revision    TEXT,
    sha256      TEXT,
    verified    TEXT,
    size_bytes  INTEGER,
    recorded_at REAL NOT NULL
);

-- The last on-demand check of each file. size_bytes and mtime are the file's
-- at that moment, so a result can say that the file has changed since.
CREATE TABLE IF NOT EXISTS file_checks (
    path_key      TEXT PRIMARY KEY,
    status        TEXT NOT NULL,
    detail        TEXT,
    expected_sha256 TEXT,
    actual_sha256 TEXT,
    size_bytes    INTEGER,
    mtime         REAL,
    checked_at    REAL NOT NULL
);

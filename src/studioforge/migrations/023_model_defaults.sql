-- D115: curated launch defaults added on this machine. The ones that ship with the
-- program are in data/model_defaults.json. Additive: an older build ignores the table.
CREATE TABLE IF NOT EXISTS model_defaults (
    match         TEXT NOT NULL COLLATE NOCASE,
    cards         TEXT NOT NULL COLLATE NOCASE,   -- "2x RTX 5090", empty = any
    preferred     INTEGER NOT NULL DEFAULT 0,
    settings_json TEXT NOT NULL,
    source        TEXT NOT NULL,
    note          TEXT NOT NULL,
    updated_at    REAL NOT NULL,
    PRIMARY KEY (match, cards)
);

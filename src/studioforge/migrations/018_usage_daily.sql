-- Per-key usage metering (D102): one row per (day, key, model).
--
-- Counts only. No prompt or response text and no key secret ever lands here;
-- key_id is the audit actor ("key:<id>", "owner:<name>", "local", ...).
-- day is the UTC date, "YYYY-MM-DD". unknown_usage counts the requests whose
-- token numbers the engine did not report (a dropped stream, for one): they are
-- in "requests" and add nothing to the token columns.
CREATE TABLE IF NOT EXISTS usage_daily (
    day               TEXT NOT NULL,
    key_id            TEXT NOT NULL,
    model_id          TEXT NOT NULL,
    key_name          TEXT NOT NULL DEFAULT '',
    requests          INTEGER NOT NULL DEFAULT 0,
    errors            INTEGER NOT NULL DEFAULT 0,
    prompt_tokens     INTEGER NOT NULL DEFAULT 0,
    completion_tokens INTEGER NOT NULL DEFAULT 0,
    unknown_usage     INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (day, key_id, model_id)
);

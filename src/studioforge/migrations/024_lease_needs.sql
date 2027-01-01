-- 024_lease_needs.sql: what the holder of a GPU lease said it needs (D116).
--
-- One JSON object: {min_free_gib, class_keys, host_memory_gib, expected_end_at}. The plan
-- (GET /api/broker/v1/plan) shows it, and a holder that is asked to leave is told which other
-- cards fit it. NULL for a lease that said nothing, and for every row from before.
ALTER TABLE gpu_leases ADD COLUMN needs_json TEXT;

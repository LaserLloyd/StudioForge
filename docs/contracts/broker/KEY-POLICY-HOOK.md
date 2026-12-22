<!-- SPDX-License-Identifier: MIT-0 -->
# Where key management and broker policy meet

Two parts of the server, two owners, one small interface. **Key management** creates, stores, rotates, tests and revokes keys and
owns the Keys page. **The broker** owns what a key counts as: tenants, default priority, ceiling, model rules. Neither reads the other's tables.

They share one thing: the key's public **id** (`KeyRecord.id`, the `<id>` in the actor `key:<id>`). A token or its hash never crosses.

## What key management calls (broker side: `studioforge.broker.keyhook.KeyPolicyHook`)

| Call | When | Effect |
| --- | --- | --- |
| `describe_key(key_id, scope) -> dict` | To draw a row of the Keys page, or for "Test" | `{"stored": bool, "tenants": [{"name", "default_priority", "priority_ceiling"}], "default_tenant", "priority_ceiling", "model_rules": int, "summary": "<one plain sentence>"}` |
| `get_policy(key_id) -> dict` / `set_policy(key_id, row, actor) -> dict` | The page's "may act as" form | The row of `policy.schema.json#/$defs/key_policy`. Checked; `ValueError` with a plain message when wrong. Audited |
| `key_rotated(old_id, new_id)` | A key has a new secret. **This server keeps the id, so both arguments are the same: nothing moves, nothing is audited.** With two ids: a key was made that continues another one: a rotation, **or a new key with the same name** as one that is live or expired less than 30 days ago (renewing by minting) | The new key gets the old one's row, and **both are one principal**: owner of the same leases, tickets and overrides, for as long as either exists. What the old key reserved, the new one can extend and clear |
| `key_revoked(key_id)` | Revoked for good; perhaps told again after a restart. **Not for a key that only expired**: it can be renewed under the same id and must find its row and reservations where they were. Until then `key_info(key_id)["active"]` is false and it can neither acquire nor renew (its calls are `401`) | The row is dropped, or handed to the key that continues it. Leases stay until their TTL; the queue entries it made are cancelled (`key_revoked`), unless a key that continues it is live |

All four are synchronous, do no I/O the caller must wait for, and never raise for an unknown id except `set_policy`.
Key management MUST work when no hook is installed (broker off): then a key has no broker row to show.

## What the broker needs from key management (`KeyDirectory`)

| Call | Answer |
| --- | --- |
| `key_info(key_id) -> dict or None` | `{"name", "scope", "active", "expires_at", "replaced_by"}`. For `whoami` and for refusing a policy for a key that does not exist |

The caller's identity on a request comes from the existing `auth.principal_of(request)` and `auth.key_owner_of(request)`; the broker adds no
second way in.

## Rules both sides keep

- A key with no row gets the **built-in row**: it may act as any known tenant within that tenant's ceiling, and as an unknown one at class 3.
  So existing keys work on the day the broker is switched on. It may **not** pause any tenant (section 11 needs a stored row).
- `whoami` is the broker's route; the Keys page's "Test" for a key this server issued uses `describe_key`, and a program that holds a key uses `whoami`.
- Errors a program sees: `missing_api_key` (new) and `invalid_api_key` (as today), both 401. Key management raises them.

<!-- SPDX-License-Identifier: MIT-0 -->
# Broker core: interface notes for `events`, `views`, `store` and `simulator`

For whoever builds on `studioforge.broker.core`. Behaviour is in [`BROKER.md`](BROKER.md); this page is only about using the class.

## Calling it

- **Single-threaded.** `Broker` has no lock. The caller serialises every call, the reading ones included.
- After every call, drain `take_effects()`, `take_events()` and `take_audit()`.
- `observe(reading)` changes no grant by itself; call `tick()` after it.
- A reading MUST be made **after** the last effects were carried out. Nothing is granted on a card that somebody left
  until a later reading shows it free.
- **Observe at once when this server starts to load a model** outside a lease (listed in `residents`, `busy=True`), not only
  every `tick_s`. Until a reading shows it, the broker takes the card for free and may grant it.
- `grant_failed` MUST be called before anybody was told of the grant.
- `restore(data, policy, clock_factory)` calls `clock_factory(start)`, which returns `Clock(..., start=start)`. Broker time
  stands still while the server is down.
- `snapshot()` is plain JSON data and keeps `spec.passthrough` exactly as it was given.

## Events and audit

- `EventNote.type` is the short name (`lease.granted`, `request.queued`, `resident.evicted` ...); the envelope adds the prefix.
- `EventNote.subject` is `leases/<id>`, `requests/<id>`, `devices/<n>`, `overrides/<id>` or `tenants/<name>`. **Empty means the
  CloudEvent has no `subject`**: `host_memory.low`, and `policy.changed` for anything but a tenant or an override.
- `policy_changed(caller, target, ...)` with a target such as `keys/k1` therefore gives an event without a subject. Everybody
  reads `policy.changed`, and a key's id is not for everybody. The audit entry keeps the whole target.
- `tests/unit/broker/test_core_contract.py` checks events, audit lines and `blocked_by` against the schemas.

## Fields for views

- `request.blocked_by` is already in the contract's words: `until` in Unix seconds, `until_in_s` as of the last round.
- `claim_in_s` is `lease.renewed_at + limits.claim_s - now` while `lease.claimed_at is None`.
- `aged` and `reserved`: use `broker.aging(request_id)`, not `created_at`. Aging counts the waiting of this ticket
  (`queued_at`); a successor starts at zero, or it would outrank the request its predecessor was cut for.
- Optional claims still missing are the names not in `lease.placement`. A claim that was given back stays there with `()`.
- A request with `queue=True` that was granted directly is kept in `broker.requests` (phase `granted`) and was never announced.
- `Request.has_callback` comes from whether `spec.passthrough["callback"]` is there. Its content is never looked at.

## Fields added to `model.py`

All have defaults: `Request.place_at`, `Lease.claimed_at`, `Lease.turn_until`, `Lease.load_failures`.

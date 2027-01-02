<!-- SPDX-License-Identifier: MIT-0 -->
# Changes of the `vt.2` contract

## rc6 → rc7 (2027-01-01)

Planning ahead (D116, `BROKER.md` section 20). Everything is new and optional.

- `GET /api/broker/v1/plan` (`read`): card by card who has it until when, who has booked it next, and the system memory that is promised. Schema `plan.schema.json`. Also while the broker only observes.
- A reservation may start later with `starts_in_s`, and name `count`, `class_keys` and `min_free_gib` instead of `devices`. `host_memory_gib` on it is shown in the plan.
- `class_keys` on an acquire: the card classes that will do.
- `vt.1` leases keep `expected_duration_s`, `host_memory_gib`, `class_keys` and `min_free_gib` in `needs`; `PATCH` takes `expected_remaining_s` beside `renew_time`.
- The vacate request has `move_to` (`[{index, class_key, free_gib}]`) when `leases.plan_ahead` is on and free cards fit the holder.

- While a disk is almost full, replies about a lease have `disk_low`, and the event `disk.low` goes out (`resource`: `system_disk` or `model_disk`).
- `PATCH /overrides/{id}` with `for_s` counts from the start of a reservation that has not begun. `class_keys` and `min_free_gib` beside `devices` are refused on a reservation. Numbers must be finite.
- The fake broker knows all of this: `FakeBroker(plan_ahead=True)`, `GET /plan`, `set_disk()`. Its reservations now conflict only when their times overlap, as the server's do.

## rc5 → rc6 (2026-12-24)

The server can now run `broker.mode: enforce` (D112). Everything here is new and optional; no field, code or status changed its meaning. **Nothing to re-vendor**: replace the `studioforge_tenant` folder only if your tests run its fake broker with a policy that
says `host_memory_gib`.

- `GET /api/broker/v1/decisions` (`limit` 1 to 1000, `before`): what was decided and why, with counters; below `admin` only your own tenants. Schema `decisions.schema.json`.
- Rows of `unload` and `end` have `ref` (`dc_...`). A row of `GET /api/evictions` that the broker caused has `decision` with the same value.
- The reply of `decisions` has `saved`: whether the broker's state is on disk. `held_back` can also be `switched_off`.
- `GET /api/broker/v1/rehearsal` (`admin`): what a broker that decides would do right now; nothing is done. Schema `rehearsal.schema.json`.
- A tenant's row may say `host_memory_gib` (over 0, at most 4096): what its programs need of host memory, for every acquire that does not say it itself. `PATCH /tenants/{name}` with `null` takes it away. The fake broker knows the field.
- While host memory is freed for it, a `vt.1` acquire is answered `409 lease_vacating` with the case `host_memory` (`errors.json`, `cases`).
- A ticket that waits when the broker is switched off ends `failed` with `broker_disabled`.
- `503 server_starting` on the lease routes, `/api/status` and the broker's routes for the first moments after a start: the leases from before are not read yet, and still valid.
- Settings `vt1_defaults` and `vt1_reacquire_hold` (both false): the class of a `vt.1` lease that states none, and whether `vt.1` callers wait for a returning holder.
- A holder that did not opt in is told `503 priority_hold`, never `preempted`; what an `opt_in` tenant loaded without a lease is moved by nobody else (only by the owner); `presence_rule` does not lower work done `on_behalf_of` another tenant.
- `blocked_by: resident_protected`: a model of a program that did not agree to be moved; `until` when it is idle and has a time after which it goes. Programs whose label no policy row knows count as not having agreed.
- Only a reservation of `origin: panel` moves every model on its cards; one made with a key moves what class 1 could.
- Host memory: the defaults are now 4 (reserve), 8 (`low`), 4 (`short`) and 2 GiB (`critical`), and no class uses the reserve. `held_back` can also be `leases_unreadable`.
- `lease_table` in the state (`unreadable`, `damaged_rows`, `declared_empty`), only while the server's lease table cannot be read. Until then every acquire is `503 leases_unreadable`.
- Settings `queue_per_key` (100: tickets one key may have waiting, whatever tenants it acts as) and `vt1_preempts` (true: `vt.1` callers that outrank a holder move it, `BROKER.md` section 18).

## rc4 → rc5 (2026-12-23)

From connecting key management and from a review of the server's `observe` mode. No schema or client changed. **Nothing to re-vendor.**

- `KEY-POLICY-HOOK.md`: a rotation keeps the key's id (`key_rotated(id, id)` moves nothing); `key_revoked` is for a final revoke only, an expired key keeps its row.
- A tenant that no policy describes is called `other` in the state for callers that are not its owner or an admin: its name comes from a label or a key. `GET /tenants` shows `labels` to admins only. The same holds for the event stream.
- Bounds: 200 overrides stand at most (then `429 queue_limit`), a body below `admin` is at most 16 KiB, `settings.tick_s` is 1 to 60.
- While the broker only observes, the event stream has no `resident.evicted` or `lease.preempted`: nothing of the kind happened.

## rc3 → rc4 (2026-12-23)

Two sentences in `BROKER.md`; no schema, code or client changed. **Nothing to re-vendor.**

- `force: true` on a `vt.1` acquire does not move a chat model before its own idle time (`idle_evict_after`, 30 min) is over, pinned or not: the owner's decision about chat models has no exception.
- A holder that left a notice with `?requeue=false` is done; its later plain calls are not refused as `preempted`.

## rc2 → rc3 (2026-12-23)

Small, after a trial of rc2 with real clients. **In your program:** nothing breaks; re-vendor when convenient. The client sends `X-SF-Protocol: vt.2`.

- **Others' leases are never emptied, only filtered, and only for `vt.2` callers.** `GET /api/leases` and the leases inside a refusal keep all `vt.1` fields for old callers. With `X-SF-Protocol: vt.2` a row of another holder leaves out `model_ids`, `reason` and
  `instances` and says `filtered: true`. rc2's fake sent `model_ids: []`, which old clients read as "nothing may load".
- An override says `enforced`: `false` while the broker only observes.
- `force: true` on a `vt.1` acquire keeps its meaning in `enforce` mode, now in writing: idle pinned models give way and are restored.
- A server warns about labels that match no tenant, and lists them to admins (`unmatched_labels`).
- Settled wording: which ticket is `dormant`; a `DELETE` without a label; `keepalive_s` over 15 min for class 1 or 2; `507 gpu_leased` is in the catalogue.

## rc1 → rc2 (2026-12-23)

From a line-by-line review by the people who run the benchmark, translation and interactive callers, and from building the core and the simulator.
**If you vendored rc1: replace the whole `studioforge_tenant` folder, then read "In your program".**

### In your program

- **An older server is now treated as today by default.** On a `vt.1` server a plain `409 lease_conflict` ends `wait()` with `NotGranted("refused", retry_after_s=...)`, as `TenantClient` always did; rc1 asked again for up to
  24 h. A program that wants to keep asking passes `vt1_retry="always"`.
- `wait(mode="once")`: now or not at all, on any server.
- New arguments of `request()`: `holder`, `vt1_force`, `vacate_url` / `vacate_token`, `acquire_timeout_s` (900 s on a `vt.1` server, where an acquire may load models; rc1 gave up after 10 s and could be blocked by its own lost lease), `keepalive_s`.
- Pauses end at the deadline. A lost reply on a `vt.1` server is told (`NotGranted("down", code="reply_lost")`) instead of asked again behind your own lease.
- `BrokerSession` needs **nothing but the standard library**; `httpx` is only for the older `TenantClient`. The test argument `transport` is now a function (see the README).
- `on_preempt` is called again when a notice becomes worse (a new `id`, or a higher `seq`): an `asked` notice may be followed by a `forced` one. `notice.forced` tells.
- `broker.pause(...)`, `broker.extend(...)`; `reserve(...)` takes `for_s`.

### Lending (A1-A4)

- `pause_tenant` takes `devices` and several `tenants`: "keep these lanes off these cards", while everybody else may use them. `reserve_devices` stays for "these cards are for me and my own programs".
- An `inference` key may pause the tenants of its own stored row.
- `PATCH /overrides/{id}` changes the end or the cards without a gap. A key may set an end at most 7 days ahead.
- `for_s` counts on the server's clock; an `until` in the past is refused; `server_time` is in every reply.

### Labels and ownership (A5, A6, F)

- `labels` patterns per tenant; `tenant_matched_by` shows how a call was mapped. The example policies fall back to a neutral tenant, never to the benchmark.
- A lease or ticket belongs to a holder, not to a key: the `vt.1` ownership rule counts for both, and `X-SF-Job` proves the holder too.
- A new key with the same name as a live or just expired one continues it: same principal, same reservations.

### Old and new side by side (A7-A10)

- `vt.1` leases never count for `would_hold_and_wait`.
- A `vt.1` acquire is ranked among the tickets (`queued_ahead`, `set_aside`), and its holder comes first on cards it has just released (`reacquire_hold_s`: 60 s, benchmark role 300 s).
- `vt1_refuse_occupied` is **false** by default.
- `lease_queue` and `lease_preempt` are listed in `enforce` mode only; elsewhere a ticket is `409 broker_disabled`.

### Notices, windows, guards (A11-A16, D)

- After a preemption the holder's plain calls get `503 preempted` and load nothing. A load during a forced notice is `503 preempting`.
- `preemption.seq`; a forced notice always has a new `id`; `state: vacating` only for forced notices and `vt.1` vacate requests.
- The grace runs from the delivery of the notice; `renew_within_s` says when to come back.
- Class 3 may set a guard of 20 min against class 2. `min_runtime_s` per tenant, 600 s for the benchmark role.
- A lease granted in a window keeps class 2 for up to 60 min after it. A lease over several cards is asked for a turn only if it can shrink.
- Waiting time is kept across cuts (`waited_total_s`); a successor stays behind the request it was cut for, at most 30 min.
- `keepalive_s` up to 2 h for class 3; a ticket whose grants went unclaimed twice is kept (`dormant`) instead of dropped.
- `DELETE` during a notice queues a successor only when the holder itself sends it.

### Codes, repeats, state (B, C, E)

- `errors.json`: `retry` (`never`, `after_s`, `after_change`) replaces `retryable`; `cases` lists the inner codes of `lease_conflict`. New: `preempting`, `idempotency_ended`, `broker_disabled`; tickets can end with `load_failed`,
  `exact_load_unavailable`, `unsatisfiable`, `key_revoked` (phase `failed`).
- `Idempotency-Key` on every changing call, counted per tenant too; a repeat answers the present state, never an old copy. `checkpoint_seq`.
- `kind`, `holder_family` and `/touch` stay on every lease. State: `kind`, own `holder`, `term_ends_in_s`, `model_disk`.
- The audit log has closed fields, a line for every cut, `since` and `cursor`, and an `inference` key reads the lines of its own tenants.
- `label` is an opaque id.

### Asked for and not taken

| Ask | Why not |
| --- | --- |
| Pinned models give way to benchmark windows by default (D7) | Moving a pinned model is the owner's decision and still open. `pinned_idle_evict_after_s` is the switch |
| The client's `KeySource.status()` shows no part of the key (E7) | The owner's rule for every program is "show only the last four characters", on that program's own machine. The server still never returns any part |
| `broker.granted_over` in the audit log (E2) | `broker.preempted` names the request a lease was cut for, which answers the same question |
| Any admin key may clear what another key reserved (F) | It would undo "`unfree` clears exactly its own". Continuity of a renewed key solves the case it came from |

The owner's decisions stand unchanged: a chat model stays for 30 idle minutes; a strictly better class may force an unload after notice and grace, an equal one never; a benchmark cannot be cut until its client opts in.

## rc1 (2026-12-23)

First frozen version.

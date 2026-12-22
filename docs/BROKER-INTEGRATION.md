<!-- SPDX-License-Identifier: MIT-0 -->
# Wiring the broker into the server

**State: `observe` is wired (D110), `enforce` is not.** What the core does is in [`BROKER.md`](BROKER.md); how to call it, in
[`broker-core-interface-notes.md`](broker-core-interface-notes.md). `tests/unit/broker/core_server.py` shows every seam of `enforce` on a pretend machine.

| Done for `observe` | Where |
| --- | --- |
| Measuring: cards, processes, models, commit charge, disks | `core/broker_reading.py` |
| Rounds, following the lease book, "would have" lines, stopping itself after five failures | `core/broker_runtime.py` |
| `/api/broker/v1`, and telling a caller that asks to be queued that there is no queue | `api/broker_routes.py` |
| The comparison beside `POST /api/leases` | `api/mgmt_routes.py`, `_broker_beside` |
| `broker.mode`, `broker.policy_file`, the feature `broker_v1` | `config.py`, `api/admin_routes.py` |
| State and policy in a database of its own, `broker.sqlite3` in the data directory (delete it to start afresh; a settings backup does not contain it) | `broker/store.py`, `broker/schema.sql` |

**Left for `enforce`:** the real `Hands` (lease book, unload, drain, vacate, restore), `vt1_bars` before `grant_lease`, routing `/api/leases/{id}` of broker leases to `BrokerApi`, skipping them in the idle sweep, `check_call` before
inference and loads, JIT placement around barred cards, the pin reconciler, `KeyPolicyHook`, webhooks, `401 missing_api_key`, `sfctl` verbs, the panel card, and ending tickets when it is switched off. The rest of this page is the plan for that.

What to look for in the log while it observes: `broker observe: acquire` (`would_refuse` with its cases, `could_queue`), `broker observe: would unload an idle model`, `broker observe: the last hour`, and labels that match no tenant.

## The pieces and what you write

```
 HTTP route ──> BrokerApi.handle(Call) ──> BrokerService (lock, save, events) ──> Broker (decides)
                                                   │ effects
                                                   v
                                     Hands: YOU write this (lease book, unload, vacate, webhook)
 measuring loop: YOU write this ──> service.tick(Reading)
```

| For `enforce` | Against | Notes |
| --- | --- | --- |
| `api/broker_routes.py` | `BrokerApi.handle`, `open_stream`, `check_call` | One catch-all under `/api/broker/v1`, plus the hooks in the lease routes. Fill `Call` from the request: `Caller(actor, scope, label)`, `network`, lower-case headers |
| `core/broker_hands.py` | `service.Hands` | See "Effects" |
| `core/broker_loop.py` | `BrokerService.tick(reading)` | See "Measuring" |
| `config.py` | `broker.mode: off \| observe \| enforce` | Default `off`: no service object, no route, no feature flag |

## Threads and the event loop

`Broker` is single-threaded; `BrokerService` has the one lock. Its calls take well under 100 ms with 200 waiting requests on 16 cards, but they save to SQLite: call them in a worker thread, never on the
event loop, and not in the server's shared pool either (`_off_loop` in `api/broker_routes.py`). `Hands` methods run **with the lock held**: `grant` must finish there, everything else must only *start* work (`loop.call_soon_threadsafe`). `service.changed` is a `threading.Condition`; for long polls and streams let
`Hands.published` set an `asyncio.Event` instead of parking a thread per client.

A reply with a `hold`: wait until `hold.done()` or `hold.seconds`, then send `hold.finish()`. Call both in the thread pool.

## Effects

| Effect | Do |
| --- | --- |
| `GrantLease` | `LeaseBook.acquire(...)` with **this** `lease_id`, now, in the call. The book stays the only record of who has a card. If it raises, raise: the core puts the request back. Load nothing |
| `EndLease(unload)` | Take it out of the book. With `unload`, stop the server's own models under it, also busy ones (`instance_released` for their streams) |
| `ShrinkLease` | Change the lease's cards in the book (fewer, or more after `lease.grown`) |
| `AskToVacate` | `send_vacate_request` with `deadline_s` from the effect. Do not start the D56 window of the manager as well |
| `DrainResident` / `UndrainResident` | Stop / resume routing **new** requests to that model: they get `503 priority_hold` with `Retry-After`. What is in flight goes on |
| `UnloadResident(forced)` | `manager.unload`. `forced`: also when busy. Write an eviction record as today |
| `RestoreResident` | Load it exactly as it was. Never retried |

After carrying out any of them, **measure at once and call `tick(reading)`**: nothing is granted on a card somebody left before a later reading shows it free. Waiting for the next 5 s round works, but every hand-over then costs up to 5 s.
Observe at once, too, when a load starts outside a lease (`residents`, `busy=True`); until then the card looks free to the broker.

## Measuring (`Reading`, every `tick_s`)

| Field | From |
| --- | --- |
| `cards` | `GpuProbe.list_gpus()`; `class_key` from `card_class_key`. A card that fails: `free_gib=None`. A probe that fails: `probe_ok=False`. Do not filter a card with 0 bytes out: that is the sign of a broken reading |
| `processes` | `pdh_process_gpu_bytes()` with the process's start time and parents (`psutil`). `kind="server"` for our own children, `"desktop"` for the known window system processes. **`None`, not `()`, when the counters cannot be read** |
| `residents` | The supervisor's instances: `tenant` and `priority` as `identify_call` gave them at the load, `busy` = loading or requests in flight, `pinned` = TTL 0 or on the pin list, `lease_id` for a model loaded under a lease |
| `commit_*` | Windows: `GetPerformanceInfo` (`CommitLimit - CommitTotal`, times the page size); Linux: `CommitLimit - Committed_AS` only when overcommit is off, else `None` |
| `process_commit_gib` | Private bytes of the pids that leases name and of our own model processes |
| `disk_*`, `model_disk_*` | `shutil.disk_usage`; `None` when the path is gone |

`ready_at` and `last_used_at` are **broker time** (`service.clock`), not Unix time.

## The lease routes

1. `POST /api/leases`: `if opted_in(body, prefer)` → `BrokerApi`. Else **today's code, unchanged**, with three additions in `enforce` mode:
   - before `manager.grant_lease`: `broker.vt1_bars(caller, spec)` gives the barred cards with their case. Named cards: refuse `409 lease_conflict` with `error.studioforge.code` = the case. `devices: "auto"`: add them to `avoid`;
   - an `Idempotency-Key` counts here too: run the acquire inside `service.once(...)`;
   - after every change of the book (grant, release, expiry, the server's own benchmarks): `observe_foreign_lease(lease)` / `foreign_lease_gone(id)`. At start-up, once for each lease in the book that the broker does not know.
   `force` goes on to `manager.grant_lease` as today: idle pinned models give way. `vt1_bars` does not look at models, so nothing of the broker is in the way, with one exception to add: an idle
   model of a tenant whose `idle_evict_after` is not over (`Broker.model_times`) must refuse as `resident_outranks`, `force` or not; the pin reconciler must not reload a pinned model onto a card that is leased, reserved, set aside or held for a
   returning holder.
2. `GET`, `PATCH`, `DELETE /api/leases/{id}`, `/touch`: `if api.knows(lease_id)` → `BrokerApi`. Else today's code. `GET /api/leases/{id}` is new for `vt.1` leases, too.
3. `GET /api/leases` and `/api/status` stay as they are; broker leases are in the book, so they are listed. Pass `lease_base=lambda lease: lease_view(book.get(lease.id), ...)` so that every `vt.1` field is on a broker lease with today's meaning. Run each row of the list through
   `api.list_row(caller, headers, lease_id, row)`: it changes nothing for an old caller and filters others' leases for one that sends `X-SF-Protocol: vt.2`. The leases inside a `409` or `507` are never filtered.
4. The manager's idle sweep must **skip** broker leases: the core ends them.

## Inference and loads

1. Before `ensure_loaded` and in the load routes: `api.check_call(caller, lease_id=X-SF-Lease or the instance's lease, loads=...)`. Not `None`: send it (in the OpenAI shape on `/v1/*`) and load nothing.
2. The class of a call without a lease: `policy.identify_call(caller, model_id, requested)`; store its tenant and class on the instance. An unlabelled, unmatched call keeps today's class.
3. JIT placement must also avoid cards that are `reserved`, `occupied`, `unknown` or set aside; the refusal is `507 gpu_leased` when a lease is the reason, else `503 priority_hold`.
4. An `exact` load that fails: `broker.load_failed(lease_id)`.

5. Call `service.note_label(caller)` for every labelled call, also on `/v1/*`: it logs, once per label, that nobody mapped it.

## Keys

`KeyPolicyHook` is ready; its contract with key management is [`contracts/broker/KEY-POLICY-HOOK.md`](contracts/broker/KEY-POLICY-HOOK.md). Pass `changed=` a function that saves and calls `broker.policy_changed`, `revoked=broker.key_revoked`.
Two new things for the auth layer: `401 missing_api_key` when no key was sent (today both cases are `invalid_api_key`), and `credential_in_query` before anything logs the URL. New `inference` writes: `/api/broker/v1/{presence,requests/*,overrides*}` and
`GET /api/broker/v1/audit`; the core checks whose they are.

## Modes

- `off`: nothing exists. `observe`: measuring loop, state, whoami, events; pass `mode="observe"` to `BrokerApi` (it then refuses tickets) and a `Hands` that only logs; `Broker.submit` is never called. Features: `broker_v1`.
- `enforce`: everything. Features: `broker_v1`, `lease_queue`, `lease_preempt`.
- Switching off with tickets waiting: end them with `broker_disabled`; standing leases go on in the book as `vt.1` leases.

## Before it is switched on

1. `pytest tests/unit/broker` and all existing lease tests, unchanged.
2. The conformance suite against `studioforge serve` with fake cards and the stub engine, both with `--url` and with the inference checks (`Target.model_id`).
3. Record the answers of the build before this one for everything an old client calls (acquire, conflict, vacating, busy, `force`, renew, touch, release, `priority_hold`, status, health) and compare byte for byte, with `off` **and** `enforce`.
4. An older build starts on the same data directory (it ignores `broker.sqlite3` and the `broker` section).
5. Days in `observe`: look at `usage_mismatch`, `unleased` and `occupied` before you trust `vt1_refuse_occupied`.

## Known limits

- Class of a model that several tenants use: the last caller's, unless the integration keeps the best one in flight.
- Placement search is exact up to 3000 steps, then the best found so far.
- `estimated_wait_s` does not count requests that are ahead in the queue; its quality says `low` then.
- Shared cards are read and answered with a whole card and a warning.
- Webhooks: the core keeps the callback (`spec.passthrough["callback"]`) and `events.signature_headers` signs; sending, retrying within the grace and the 410 rule are the integration's.
- Two small wishes of the benchmark client for the load route: say `shape_ignored: true` when a model is already up with other slots than asked, and answer `exact_load_unavailable` when `exact` was asked.

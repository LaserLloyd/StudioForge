<!-- SPDX-License-Identifier: MIT-0 -->
# Wiring the broker into the server

**State: wired, both `observe` (D110) and `enforce` (D112).** What it does is in [`BROKER.md`](BROKER.md) (sections 16 to 19: states, invariants, old callers, fairness); how to call the core, in
[`broker-core-interface-notes.md`](broker-core-interface-notes.md). This page: how it is built into the server, how to operate it, and what is known not to be there.

## The layers

```
 HTTP route ── LeaseRoute / broker_route ──> BrokerApi.handle(Call) ──> BrokerService (lock, save, events, decisions) ──> Broker (decides)
 old acquire ── acquire_beside ──> runtime.judge / note_refused ──> broker/classic.py ───────────────────────────────────> Broker
                                                                                             │ effects                      │ outlook
                                                                                             v                              v
                                                                    ServerHands (event loop: book, manager)      BrokerGate (manager, planner)
 broker thread: BrokerRuntime.round ── BrokerReader.read ──> observe, tick
```

| Module | Has | Must not |
| --- | --- | --- |
| `broker/scheduler.py`, `core.py`, `policy.py`, `hostmem.py`, `occupancy.py` | Every decision | Do I/O, know a model or HTTP |
| `broker/classic.py` | The decisions about old callers | As above. Runs on `Broker.twin()` while observing, so what the log says is what `enforce` does |
| `broker/service.py`, `store.py`, `counters.py` | One lock; carry out, save, publish, record | Decide |
| `core/broker_runtime.py` | The thread, following the lease book, switching, every way out | Decide |
| `core/broker_hands.py` | Doing it, on the event loop; looks once more at what may have changed since the measurement | Decide |
| `core/broker_gate.py` | What the model manager asks, answered from the last `Outlook` | Take the lock |
| `core/broker_callbacks.py` | Webhooks, four tries, `410` ends them | Block |
| `api/broker_routes.py` | HTTP in and out | Decide |

## Threads

- `Broker` is single-threaded; `BrokerService` has the one lock. **The event loop never waits for it.** Requests ask in a worker thread (four of the broker's own for its routes, four for old acquires), at most 2 s; then today's code decides alone.
- `Hands.grant` runs with the lock held and waits for the event loop, at most 5 s: the lease is in the book before anybody is told. A grant that was given up is never made afterwards. Everything else is only started.
- After every call the broker leaves an immutable `Outlook`. The manager and the planner read that; older than 60 s it counts as none.
- Before every answer the broker catches up with the lease book (`service.catch_up`), so a lease that came or went a moment ago counts. An opted-in acquire also waits, up to 2 s, for a measurement that is due.

## Where the server asks

| Place | What |
| --- | --- |
| `POST /api/leases`, old | `judge`: barred cards (`409 lease_conflict` with the case), host memory (`409 lease_vacating`), the class of a call that states none. `note_refused`: a stand-in |
| `LeaseRoute` | Opted-in acquires, and every call about a lease of the broker's own |
| Auth middleware | `credential_in_query`; who calls (`CURRENT_CALL`); a call under a lease that was cut |
| `ensure_loaded`, `admission_check` | A draining model: `503 priority_hold` for a worse class than the one it makes room for |
| `_load_locked` | Nothing under a lease that is about to end; cards that are reserved or spoken for; a refused load of class 1 or 2 waits for room, up to 75 s, and is planned once more |
| `LeaseBook.blocked_for`, `Planner._evictable`, `grant_lease` | The same bars; a chat model's own idle time, `force` or not |
| Idle sweep, pin reconciler | Skip the broker's leases; leave a moved model alone |
| `Supervisor.mark_request_start` | The class of each request in flight: what may not be cut |

## Operating it

| You want to | Do |
| --- | --- |
| Know what it would do | `GET /api/broker/v1/rehearsal` (the panel: "What would it do now?"), and in the log `broker observe: acquire` with `would_make_room` / `would_refuse` and `would_move` |
| Switch it on, or off | Panel, Settings, Graphics cards; or `sfctl config set broker.mode=enforce` (`=observe`); or `PATCH /api/config {"broker.mode": "enforce"}`. At once, no restart. `off` and back need a restart. If it cannot be switched on: `503 broker_not_ready`, and the setting is as it was |
| Stop it in a hurry | The same with `observe`. It takes effect before the change is checked or saved, so neither a lock, a full disk nor another invalid setting in the same call stops it, and a switch goes on to its end when whoever asked for it goes away; when it could not be saved the call says so, and `held_back: switched_off` keeps a restart from beginning again. With a server that does not answer: `broker.mode: observe` in `config.yaml` and restart |
| See who has which card until when, and what is booked | `sfctl plan`, `GET /api/broker/v1/plan`. Book: `sfctl reservations set --count 1 --class sm_120-32g --to <tenant> --in 1h --for 2h` |
| Let bookings count before it enforces | `sfctl config set leases.plan_ahead=true` (`=false`: as before), then restart the server (D116) |
| Know why something happened | `GET /api/broker/v1/decisions`: ticket, rule, who had to give way; counters since the start. Kept: 5000. `saved: false`: the state is not on disk right now. For one model: `sfctl queue why <model>`, which joins `GET /api/evictions` (`decision`) with it (`ref`) |
| Change who may do what | `PATCH /api/broker/v1/tenants/{name}`, `PUT /api/broker/v1/policy` |

- **Enforcing does not survive an unclean end, on purpose.** After a crash, a power cut or a killed process nobody is moved, queued or held off until a person (or the script that restarted it) switches it on. Whoever relies on it looks at `mode` and `held_back` after a restart.
- **`held_back`.** After a crash (also a killed process: a deploy that kills the server must switch to `observe` first), with a damaged database, or after five failed rounds it watches although it is set to enforce. It says so in the log, as a notice, in the panel and in `decisions`, until somebody switches
  it on again. A damaged `broker.sqlite3` is renamed, never deleted; the policy is then read from `broker.policy_file` again, and changes made over the API since are in the renamed file.
- After switching on, nobody is moved for `settling_s` (2 min), and nothing that was only thought while watching is carried out.
- **Before the first time**: `host_memory` in the state and `host_memory=` in the hourly line. `low` (under 8 GiB of free commit) makes class 3 wait, `short` (4) class 2, `critical` (2) sends a holder away, after its notice and grace. An hour's line says `commit_free_gib`: if normal work goes below `low`, enlarge the page file first, or set the marks for the machine. What is kept free is `planner.min_commit_free_gb`, for the broker as for the load check.
- **Then the policy**: every label in `unmatched_labels` needs a row first. Labels that match no tenant (`unmatched_labels`) count as the key's default tenant, and move nobody. Leave `clamp_vt1` off until every program has a row.

## Decided while building it

1. **What cannot be saved is refused** (from D110). Overrides: the change is made on a copy, saved, and only then made; else `503 broker_not_ready` and nothing has changed. Presence is news of the last minutes: it stays in memory, answers `200`, and is said again within 30 s.
2. **Commit memory before switching** (from D110): the script that switches shows level and history, and refuses at `short` or worse.
3. **Old answers win over the contract** where the two differ. For old callers `GET /api/leases` has no `server_time`, `kind` comes from the holder's name and not from the tenant's role, no key is `invalid_api_key` outside `/api/broker/v1`, a card just given back is anybody's (`vt1_reacquire_hold`), and a lease without a priority is class 3 (`vt1_defaults`).
4. **A holder that did not opt in** is asked and given its whole window, or left alone (BROKER.md section 16). It never sees `preempted`.
5. **The class of a load** by a program with a row is that row's default when it states none: a chat need not say that it is one.
6. A drained model comes back as it was, also a class 3 one: it was in use.
7. After a crash it does not go on by itself, although it could: what crashed the server may have been its doing.

## Tests

| What | Where |
| --- | --- |
| The core: rules, random calls with restarts and switching, a soak | `tests/unit/broker/test_core_*.py` |
| Everything an old client calls, against the recording of the build before (off, observe, enforce with and without a policy) | `tests/unit/test_classic_recorded.py` |
| The contract, black box, against the real server | `tests/unit/broker/test_conformance_server.py` |
| Each promise once, on a whole server with pretend cards and time | `tests/unit/test_broker_enforce.py`, `test_broker_enforce_edges.py`, `test_broker_enforce_review.py` |
| Random days on that server, invariants after every step | `tests/unit/test_broker_storm.py` |

## Known limits

- The MCP tool `reserve_gpus` and the server's own benchmarks take leases through the book as ever: they are seen and never cut, but reserved cards and tickets do not hold them back.
- A streaming request whose cards are all leased is refused before the stream begins, as ever; room is made for its next try.
- The tenant that a **model rule** of a key names counts for the class of a call, not for the stand-in it makes: there the label decides.
- A model of an `opt_in` tenant is recognised by the label that loaded it. One loaded without a label, or by the panel, is an ordinary model. A label that no row knows protects its model as well.
- Displaced models come back one at a time: after each, memory is measured again.
- Placement search is exact up to 3000 steps, then the best found so far. `estimated_wait_s` does not count requests that are ahead; its quality then says `low`.
- Shared cards are read and answered with a whole card and a warning. `exact` is kept and handed back, and answered by nobody yet.
- The server process is one point of failure for every lease: what stands comes back from the registry at the start, with at least 45 s to be renewed in, and until it is back the lease routes answer `503 server_starting` (D111). **While the lease table cannot be read every GPU counts as leased by somebody unknown**, with the broker off, observing or deciding: `LeaseBook.blocked` decides, asked by `ModelManager._load_locked` (every load) and `LeaseBook.acquire` (every grant). Both answer `503 leases_unreadable`; loaded models go on serving. If the leases of before a restart are not known, all lease calls answer that; if the table goes away while the server runs, the book in memory is right, so holders renew and release as ever. The table is looked at every 2 s during the first minute of a start and every 30 s after that, and at once when a write fails. `lease_table: unreadable` stands in `/api/status`, `/api/leases` and `/state`, with a notice, a warning on the Status tab and in `sfctl status`. It recovers by itself, and the table then gets what changed meanwhile. The owner may say that nothing is leased: `sfctl leases declare-empty`, the button on the Status tab, or `POST /api/leases/declare-empty {"confirm": true}` (`admin`). **A damaged row is never skipped:** if its GPUs can be read, it stands as a lease by somebody unknown on those (refusals name the row, `lease_table: damaged_rows`), and the others work as ever; if not, every GPU counts as leased. Repairing or deleting the row, its holder's release, or the same declaration ends that.

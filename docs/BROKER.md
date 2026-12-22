<!-- SPDX-License-Identifier: MIT-0 -->
# The broker protocol (`vt.2`)

Priorities, a queue and polite preemption for the GPUs of one machine. This page is **normative**: MUST, SHOULD
and MAY are used as in RFC 2119. It extends [`TENANTS.md`](TENANTS.md) (`vt.1`) and changes nothing in it.

Status: **contract release candidate `vt2-contract-rc1`**. The contract, the client and the broker core exist; the
server's live routes do not serve it yet. A server that does advertises the features of section 1.

| File | What |
| --- | --- |
| [`contracts/broker/openapi.yaml`](contracts/broker/openapi.yaml) | Every endpoint (OpenAPI 3.1) |
| [`contracts/broker/schemas/`](contracts/broker/schemas) | JSON Schemas: request, lease, ticket (`operation`), event, problem, state, policy, whoami ... |
| [`contracts/broker/errors.json`](contracts/broker/errors.json) | The error catalogue |
| [`contracts/broker/examples/`](contracts/broker/examples) | Two example policies |
| [`contracts/broker/KEY-POLICY-HOOK.md`](contracts/broker/KEY-POLICY-HOOK.md) | How key management and policy meet |
| `packages/studioforge-tenant` | The client, a fake broker, and the conformance suite any server must pass |

If this page and a schema disagree about a **shape**, the schema wins; about **behaviour**, this page wins.

## 1. Opting in, and telling whether you can

1. `GET /api/capabilities` lists `broker_v1`, `lease_queue` and `lease_preempt` in `implemented.features` when, and only
   when, the broker is switched on. A client MUST check `lease_queue` before it sends anything below, and
   MUST otherwise speak `vt.1`.
2. A request opts in to queueing with `Prefer: respond-async` (RFC 7240) or `"queue": true`. Without either, a server MUST
   answer exactly as `vt.1` does: same statuses, codes and bodies.
3. Being *preemptible* is a separate opt-in: `"client_capabilities": ["preempt_notice"]`. Queueing, or
   `"protocol": "vt.2"`, never makes a lease preemptible.
4. Everything the server adds to a `vt.1` reply is an additional field. A client MUST ignore fields it does not know.

## 2. Priority

| `priority` | Name | Means |
| --- | --- | --- |
| 1 | `interactive` | A person is waiting right now |
| 2 | `requested` | A person started it and will look at it |
| 3 | `background` | Nobody is waiting. The default |

Lower is better. The server works out the **effective** priority, in this order:

1. the value asked for, else the tenant's `default_priority`;
2. no better than the tenant's `priority_ceiling`, and no better than the key's own cap if it has one;
3. with `on_behalf_of`, no better than the other tenant's ceiling and presence allow;
4. for a tenant with `presence_rule`: class 3 while nobody is present (section 9);
5. an owner override replaces the result.

Too good a priority is lowered, never refused. The reply has `priority_requested`, `priority` and
`priority_clamped_by`.

**Which tenant?** `X-SF-Client` chooses among the tenants the key allows; anything else counts as the key's
`default_tenant`. A label can never raise anything. For inference and load calls **not** made under a lease, the key's
`model_rules` are tried first: the first rule whose pattern matches the model id decides the tenant, the default and the
ceiling, and replaces the key's cap. Model rules are never used for lease requests, so naming a model cannot raise a
lease. One shared key with rules and one key per group of callers are therefore the same kind of data, and changing
from one to the other needs no change in any client.

**Order in the queue:** owner override, class, then original request time.

**Aging** changes the place in the queue, never the right to preempt, and never passes class 1:

| Waited | Effect on a class 3 request |
| --- | --- |
| 4 h | Ranks among class 2 by original request time (`aged`) |
| 12 h | `reserved`: first among class 2; cards are set aside for it as they free up; class 2 holders past their term get a notice. A class 1 request still takes any card, a set-aside one included |

**Terms.** A `vt.2` lease of class 2 or 3 has a longest hold: 4 h and 12 h. After it, renewal goes on unless a `reserved`
request (for class 3: any request of equal or better rank) needs the cards; then the holder gets a notice with
`reason_code: term_ended`. Time held before a preemption counts on in the successor lease; the count starts again after
`term_ended`. A term is a request to hand over: `at_deadline` is `asked`, and an equal class is never cut.

## 3. Windows

A window (`policy.windows`) is a **guaranteed minimum** for the class 3 work of its tenants, for example
01:00-06:00 for benchmark lanes. It is not their only time: outside it they are ordinary class 3 and run whenever nothing
better wants the cards. Inside it:

- their class 3 requests and leases count as class 2 against everyone else, and queue ahead of other tenants' class 2. Class 1
  passes, and preempts, as always;
- a class 2 lease that already runs keeps its cards until its term ends;
- there is no protection from the window tenants' own class 2: a benchmark a person asked for runs at any hour;
- **other class 3 work takes turns.** A class 3 request of another tenant that has waited since before the window tenant's
  last grant on a card both can use goes next there. A window lease held longer than `turn_s` while such a request
  waits gets a `term_ended` notice.

## 4. Preemption

1. Only a **strictly better** class preempts. Equal or better is never forced. An owner override ranks above every class.
2. Resources are found in this order: free cards; idle models (section 6); cards a lease offered to give back;
   preemption. The smallest set of victims is taken: worst class first, then least work lost since the last
   checkpoint, then fewest cards beyond the need, then the youngest.
3. A victim has run at least 120 s, unless class 1 asks.
4. A victim inside its guard is skipped; the ticket's `blocked_by` says `guarded` and until when.
5. The new holder gets a card only when its memory is **measured** free, not when the old holder says so.

**Notice, grace, end.** The holder reads `preemption` in the reply to any renewal (and in events). It has the grace it
declared (`termination_grace_period_seconds`, 5-180 s, default 45). What happens at the deadline is in
`preemption.at_deadline` and follows from the lease's `preempt_mode`:

| `preempt_mode` | Whose lease | At the deadline |
| --- | --- | --- |
| `requeue` | The client sent `preempt_notice` | The lease ends as `preempted`, the server unloads its own models under it, and a successor request with the original time is queued |
| `unload` | The client did not opt in, but it registered a `vacate_url`, the lease is on the server's own models, and the tenant's policy is `notified` | After the `vt.1` vacate request and its full window, the server unloads those models and ends the lease |
| `ask` | Every other client, and always a tenant whose policy is `opt_in` | Nothing is taken: today's vacate request, if a URL was given |

So a benchmark tenant (`role: benchmark` means `preemption: opt_in`) cannot be cut until its client opts in. The server
MUST NOT kill a process it did not start. If an outside program still holds memory after its lease ended, the card is
`occupied` (section 7), nobody gets it, and that tenant gets no new grant until it has let go.

A model that serves requests **without** a lease is moved the same way: a strictly better class that needs its card gives it
a notice (no new requests are routed to it), the grace runs, then the server unloads it. Every unload forced this way is written
to the audit log (`broker.forced_unload`).

**`preempted` is not a failure.** A renewal, load or inference call made under a preempted lease answers `503 preempted`
with `Retry-After` and `successor_request`; mid-stream, an SSE error frame with that code. `GET /api/leases/{id}` keeps
saying `phase: preempted` for 24 h. A client SHOULD NOT count it as a failed attempt.

**The guard.** `PATCH {"no_preempt_for_s": 3600}` protects a class 2 lease (also one that counts as class 2 in a window) for at
most 75 minutes. After it ends, the lease must pass a checkpoint (`{"checkpoint": true}`) before it can set another one; a
waiting preemption takes effect at that checkpoint. The owner override ignores guards.

**Giving back some cards.** When `preemption.devices` is fewer than the lease has, a client with the `shrink` capability answers
`{"renew_time": "now", "release_devices": [1]}` and goes on with the rest. The notice is then over.

## 5. Life of a request and a lease

```
POST /api/leases (Prefer: respond-async)
   |-- cards free ------------------------------> 200 + lease (phase active)
   v 202 + Location
 queued <--> preparing --> granted (ticket done, lease pending_claim) -- first renewal within 60 s --> active
   |                                   |                                                                |
   |-- DELETE --> cancelled            '-- not claimed --> lease expired, successor (once)              |
   '-- max wait, or nobody asks for 15 min --> expired                                                  |
                                                                                                        v
   released (DELETE) | expired (TTL) | preempting --> preempted --> successor request, original time kept
```

- **Ticket.** `202` with `Location: /api/broker/v1/requests/rq_...` and `Retry-After`. `done` goes to true once and never back. A
  granted ticket carries `response.lease`. What follows an unclaimed grant or a preemption is a **new** ticket, named by
  `successor_request` on the old lease and in the error.
- **Claiming.** A granted lease is `pending_claim`; the first `PATCH` claims it. A lease answered directly with `200` is already
  claimed.
- **Staying alive.** A ticket lives while someone polls it, streams events with its key, or left a callback; otherwise it expires after
  15 min. A lease lives by renewal: at a quarter of `idle_ttl_s`, and at least every 20 s while no event stream is open.
- **Ended.** Leases stay readable for 24 h, tickets for 7 days. `GET /api/leases` lists standing leases only.
- **All or nothing.** All required claims are granted in one lease in one step. Optional claims never delay a grant, never preempt
  anyone and never reserve a card; `placement.missing` names them, and `lease.grown` tells when one was added.
- **No hold-and-wait.** A tenant that holds a lease and queues for more required cards gets `409 would_hold_and_wait`. Independent jobs of one
  tenant say so with different `job_id`s: then only the same job counts. A request without a `job_id` counts as every job of its tenant.
- **A big request is not starved.** Once it is first in its class, cards are set aside for it as they free up. Later requests may still
  start on them if their `expected_duration_s` ends in time. Class 1 is never held back.

`phase` is the `vt.2` field. The `vt.1` field `state` keeps its four values and says `vacating` during `preempting`.

## 6. Idle models are not holders

A loaded model nobody uses gives way to a waiting request. How soon depends on the tenant's policy, else on its class:

| Idle model | Gives way |
| --- | --- |
| Any, to a **strictly better** class | At once (nothing is in flight) |
| Class 3, to any class | After 30 idle seconds |
| Class 2, to any class | After 120 idle seconds |
| Tenant with `idle_evict_after` (an interactive chat has 1800 s by default) | Not before that time, to an equal or worse class. When the time is up the broker unloads it **by timer**, whether or not someone waits |
| Class 1 without `idle_evict_after` | After 1800 idle seconds |
| Pinned | Never for being idle, unless `settings.pinned_idle_evict_after_s` is set |

Being briefly idle does not lower a chat model's class: it counts as class 1 until its timer ends, unless the policy sets
`idle_priority`. Presence of a person counts as use. A model keeps its card for at least 60 s after it became ready, unless class 1 asks. A
model that gave way on demand is restored once, with the same settings, when it fits; one unloaded by timer comes back
with its next request.

These rules live in the broker's own tables. No model's saved settings change and no model is ever deleted.

## 7. What is really on the cards

A program that uses a GPU, or a lot of RAM, MUST hold a lease for it, and SHOULD send `"usage": {"pids": [...]}` with its renewals
(child processes count; accepted only from the same machine). The broker compares each card with the leases every 5 s.

| Found | `devices[].status` | Effect |
| --- | --- | --- |
| Nothing, or desktop programs under 512 MiB each | `free` | |
| The server's own idle or busy model | `resident` | Section 6 |
| A standing lease | `leased` | A process that lease does not cover sets `usage_mismatch` |
| **Memory in use that no lease explains**: a process with 512 MiB or more, seen twice 10 s apart, or more than 1.5 GiB no process explains | **`occupied`** | `occupied: {by: outside_broker, gib, attributed, since}`. Nothing is granted there (`blocked_by: occupied`) |
| The card cannot be read | `unknown` | Nothing is granted there |
| **Any card reports 0 bytes in total** | all `unknown` | The reading is broken: nothing is granted anywhere (`probe_unhealthy`); the queue stays |

The broker fails closed: in doubt, no grant. A client SHOULD show `occupied` as "in use by a program outside the broker" rather than as a
refusal.

**Host memory** means commit charge, not free RAM: `available = commit free - declared but not yet used - reserve (16 GiB)`.

| Commit free | Level | Effect |
| --- | --- | --- |
| under 24 GiB | `low` | Class 3 requests that need RAM wait (`blocked_by: host_memory`) |
| under 16 GiB | `short` | Class 2 waits too; idle models are unloaded |
| under 8 GiB | `critical` | The worst-class preemptible holder of class 2 or 3 with the largest commit gets a notice with `resource: host_memory`: it must **end its process** |

## 8. Waiting, renewing, events

The same news travels three ways: the reply to a renewal or poll, server-sent events, and an optional webhook. **Resources are the truth;
events are hints.** A client MUST work with polling alone.

- **Poll:** `GET /api/broker/v1/requests/{id}?wait=30` holds the answer up to 60 s. Respect `Retry-After` when not using `wait`.
- **Events:** `GET /api/broker/v1/events`, CloudEvents 1.0 JSON; `id:` rises, `event:` is the type. Reconnect with `Last-Event-ID`. If the gap is
  too old, the stream starts with `sync.required`: read the resources again. A comment line every 15 s keeps it open.
- **Webhook:** `callback: {url, secret}` on acquire. The client makes the secret (`whsec_` + base64). Signed as in Standard Webhooks: headers
  `webhook-id`, `webhook-timestamp`, `webhook-signature: v1,<base64 HMAC-SHA256 of id.timestamp.body>`. A receiver MUST compare in constant time, MUST reject a timestamp more than 5 min
  off, and MUST drop an id it has seen. `410` ends the callback. The host must be on the tenant's allow-list, which is empty at first.

**Time.** Durations on the server run on a monotonic clock. Every deadline comes as Unix seconds **and** as `..._in_s`; a client MUST use the
second, so a wrong clock does no harm.

**Idempotency.** `Idempotency-Key` counts per API key and route for 24 h. Same key and body: same answer. Different body: `422
idempotency_mismatch`. Still running: `409 idempotency_in_progress`.

**Errors.** Broker routes answer RFC 9457 `application/problem+json`; `/api/leases` does so only if `Accept` lists it. Switch on `code`, never on text.

## 9. Presence

An app with `presence_rule` says whether a person is there: `PUT /api/broker/v1/presence {"present": true, "ttl_s": 90}` every 30 s while a page
is visible and had input in the last 120 s, a chat turn is being answered, or a voice session is open. No news for `ttl_s` means away; the broker
then waits until 5 min after the last sign before it lowers anything. It is one yes/no per tenant and carries nothing else. A chat request is its own
proof of presence. When presence changes, the tenant's standing leases and tickets change class with it.

## 10. Keys

- A key goes in the `Authorization` header and nowhere else. A credential in a query string MUST be refused (`400 credential_in_query`) and not logged.
- `GET /api/broker/v1/whoami` says what the presented key is: tenant, scopes, default priority, ceiling, and in plain terms what it may do. It is what a
  program's "Test key" button needs. It never returns the key or any part of it.
- **No key** is `401 missing_api_key`; **a key that is unknown, revoked or expired** is `401 invalid_api_key`; **a key that is too weak** is `403
  permission_denied`. A client MUST tell them apart, say where the key is set, and MUST NOT retry them in a loop. A client MUST also read a `vt.1` server's
  plain 401 as "missing" or "invalid" by whether it sent a key.

| Action | Scope |
| --- | --- |
| Read state, queue, events, tenants, whoami | `read` |
| Lease, queue, renew, guard, yield, presence: own tenants, within the ceilings | `inference` |
| Tenant priority and ceiling, key policy, overrides, preemption by hand, audit | `admin` |
| End a lease that cannot be cut | A signed-in owner |

A key below `admin` can never raise its own ceiling or a tenant's.

## 11. Overrides and reservations

`POST /api/broker/v1/overrides` with one of `reserve_devices`, `priority`, `outrank_all`, `pause_tenant`.

A **reservation** names cards, who they are for, and an end:

```json
{"kind": "reserve_devices", "devices": [2, 3], "tenant": "owner", "until": 1797980000, "preempt": true, "client_ref": "lend-7f3a"}
```

- `tenant` is a tenant's name, `"owner"` (the person at the machine, whose programs hold no lease), or `null` for nobody. While it stands the broker gives those cards
  to no one else, whatever their class, and does not restore models onto them.
- With `preempt: true` present holders get the normal notice. One that cannot be cut stays until it ends; `waiting_for` lists it.
- A key MUST give `until`. The server records `origin` (`panel` or `key`) and who made it. **A key clears only what that same key made** (`403 not_your_override`); what a person set at
  the panel is cleared at the panel.
- A script that lends cards MUST NOT depend on the broker: it asks for the reservation first and then pauses its own work whatever the answer was, or if there was none.

## 12. Limits (defaults of `policy.settings`)

| Name | Default | |
| --- | --- | --- |
| `tick_s` | 5 | Scheduler and measurement interval |
| `claim_s` | 60 | To claim a grant |
| `request_keepalive_s` | 900 | A ticket nobody asks about |
| `aged_after_s` / `reserved_after_s` | 14400 / 43200 | Aging |
| `term_class2_s` / `term_class3_s` | 14400 / 43200 | Longest hold while others wait |
| `min_runtime_s` | 120 | Before a lease can be preempted, except by class 1 |
| `guard_max_s` | 4500 | Longest guard |
| `grace_default_s` | 45 | 5-180 may be asked for |
| `preempt_limit_per_hour` | 3 | The same tenant by class 2; class 1 is exempt |
| `resident_min_stay_s` | 60 | After a model became ready |
| `restore_cooldown_s` | 180 | Before a displaced model returns to that card |
| `settling_s` | 120 | After a restart: no preemption; a restored lease's cards go to others only after it renewed or expired |
| `pinned_idle_evict_after_s` | null | Pinned models never yield for being idle |
| `presence_away_after_s` | 300 | After the last sign of presence |
| `queue_per_tenant` / `queue_total` | 20 / 200 | Waiting requests |
| `event_streams` | 32 | |
| `host_reserve_gib`, `host_low_gib`, `host_short_gib`, `host_critical_gib` | 16, 24, 16, 8 | Commit charge |
| `occupied_process_mib` / `occupied_unattributed_mib` | 512 / 1536 | Section 7 |
| `leftover_mib` | 1536 | What an old holder's processes may keep before the next grant |

## 13. Privacy

- The broker holds scheduling data only: tenant, priority, resources, times, opaque ids. **No prompts, file names, titles, model outputs, images or audio.** A client MUST NOT put content in any
  field; `job_id` is a random id. `reason` on an opted-in request is dropped.
- A caller below `admin` sees other tenants as tenant, priority and resources: no `job_id`, `label`, model id or process name. Events are filtered the same way.
- Broker routes answer only loopback, a private overlay network (100.64.0.0/10) or TLS; anything else is `403 insecure_transport`.
- Secrets (callback secret, vacate token) are never returned, logged or put in an event.
- Kept: events 24 h (at most 10 000), ended leases 24 h, ended tickets 7 days, `broker.*` audit lines 180 days. No telemetry, and no outbound call except to allowed callbacks.

## 14. When something fails

| Failure | What happens |
| --- | --- |
| Broker down | Work in progress goes on. New work waits, or follows the `vt.1` rule for a clearly free card |
| Server restarts | Leases, tickets and overrides come back; `epoch` rises; `settling_s` applies. A notice that was running starts again with its full grace |
| Holder dies | On the same machine: its processes are gone and the memory is free, so the lease ends within about 10 s. Elsewhere: TTL |
| Holder ignores a notice | Section 4: the server's own models are unloaded at the deadline; an outside program leaves the card `occupied` and is not killed |
| Machine slept, or the scheduler stalled for more than 60 s | Every running time is extended by the gap |
| Queue cannot be saved | `503 queue_unavailable`; standing leases are not touched |
| Broker switched off | Leases stay as `vt.1` leases; tickets end with `broker_disabled`; clients go back to asking |

## 15. Conformance

`python -m studioforge_tenant.testing.conformance --url http://127.0.0.1:<port>` runs the suite against a server that has the test controls enabled, and is
importable from a test (`run_conformance`). A server conforms when every check passes. The fake broker in the same package passes it.

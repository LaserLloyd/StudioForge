<!-- SPDX-License-Identifier: MIT-0 -->
# The broker protocol (`vt.2`)

Priorities, a queue and polite preemption for the GPUs of one machine. This page is **normative**: MUST, SHOULD
and MAY are used as in RFC 2119. It extends [`TENANTS.md`](TENANTS.md) (`vt.1`) and changes nothing in it.

Status: **contract release candidate `vt2-contract-rc7`** ([changes](contracts/broker/CHANGELOG.md)). The contract, the client and the broker exist. The server
runs it with `broker.mode: observe` (it watches and decides nothing, D110) or `enforce` (it decides and carries out, D112); section 1 says how a client can tell.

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

1. `GET /api/capabilities` lists `broker_v1` in `implemented.features` when the broker runs, also while it only observes: state, whoami, the queue view and
   events are there. `lease_queue` and `lease_preempt` are listed when, and only when, `mode` is `enforce`. A client MUST check `lease_queue` before it queues, and
   MUST otherwise speak `vt.1`. Outside `enforce` a request that opted in is refused with `409 broker_disabled`, also when cards are free.
2. A request opts in to queueing with `Prefer: respond-async` (RFC 7240) or `"queue": true`. Without either, a server MUST
   answer exactly as `vt.1` does: same statuses, codes and bodies. What can differ is whether a card is free: tickets and overrides count for old callers too
   (section 2), and the refusal is then the known `409 lease_conflict` with a new case in `error.studioforge.code`.
3. Being *preemptible* is a separate opt-in: `"client_capabilities": ["preempt_notice"]`. Queueing, or
   `"protocol": "vt.2"`, never makes a lease preemptible.
4. Everything the server adds to a `vt.1` reply is an additional field. A client MUST ignore fields it does not know. `kind`, `holder_family` and `POST /api/leases/{id}/touch` stay, on every
   lease; `touch` answers what `PATCH` answers and claims a grant like it. `kind` is `benchmark` whenever the tenant's role is, whatever the holder is called.
5. A grant never loads a model, whatever `model_ids` names.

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
4. for a tenant with `presence_rule`: class 3 while nobody is present (section 9), but not for work it does `on_behalf_of` another tenant;
5. an owner override replaces the result.

A call that uses nothing of `vt.2` keeps the priority it sent, as today, unless `settings.clamp_vt1` is on. A `vt.1` lease that states none is class 3, as today; with `settings.vt1_defaults` it gets its tenant's default, and a load under a lease that states none gets the
class of the lease (or the model's own, if that is better). Only tenants with a row of their own have such a default.

Too good a priority is lowered, never refused. The reply has `priority_requested`, `priority` and
`priority_clamped_by`.

**Which tenant?** `X-SF-Client` chooses among the tenants the key allows: first an exact tenant name, then the first match among the tenants' `labels` patterns, in the order of the
key's list. Anything else counts as the key's `default_tenant`, which should be a neutral row (class 3, no role): a label nobody mapped must not become a benchmark. A label can never raise
anything beyond the tenant it names. A server MUST warn in its log, at start and when it first sees one, about every label that matched no tenant, and list them to admins (`unmatched_labels` in the state). `tenant_matched_by` (`name`, `label`, `rule`, `default`) is in whoami, every ticket and every lease, so that a wrong mapping can be seen.

For inference and load calls **not** made under a lease, the key's `model_rules` are tried first: the first rule whose pattern matches the model id decides the tenant, the default and the
ceiling, and replaces the key's cap. Model rules are never used for lease requests, so naming a model cannot raise a lease. One shared key with rules and one key per group of callers are the same
kind of data; with `labels` in place, changing from one to the other needs no change in any client.

**Order in the queue:** owner override, class, original request time, order of arrival.

**`vt.1` calls among tickets.** A `vt.1` acquire is ranked like a ticket of its class at that instant. If a waiting ticket ranks before it for those cards it gets `409 lease_conflict` with the
case `queued_ahead` or `set_aside`. After a plain release of a `vt.1` lease the same key and holder family come first on its cards for `reacquire_hold_s` (60 s; benchmark role 300 s), so a program
that gives its lease back between two steps finds it again; only class 1 passes. Waiting tickets then show `blocked_by: reacquire_hold` with `until`.

`force: true` keeps its `vt.1` meaning on a `vt.1` acquire, in every mode: **idle** models that are pinned or of a better class give way on the cards asked for, and are restored afterwards. It never touches a busy model or a lease, nor a model whose tenant has an `idle_evict_after` that is not over yet (a chat keeps its 30 minutes, pinned or not), and it
does not pass a reservation, a pause, or a ticket that ranks ahead. An opted-in request that waits with `resident_pinned` alone may therefore be cancelled and asked once the `vt.1` way.

**Aging** changes the place in the queue, never the right to preempt, and never passes class 1:

| Waited | Effect on a class 3 request |
| --- | --- |
| 4 h | Ranks among class 2 by original request time (`aged`) |
| 12 h | `reserved`: first among class 2; cards are set aside for it as they free up; class 2 holders past their term get a notice. A class 1 request still takes any card, a set-aside one included |

"Waited" is `waited_total_s`: the waiting of this ticket and of those it continues; time spent holding does not count. So a job that is cut again and again still comes to its reservation. But a
successor never ranks before the request it was cut for while that one waits, for up to 30 min (`cut_yield_s`): otherwise the cut would have been in vain. After `term_ended` it goes behind those that
already wait in its class.

**Terms.** A `vt.2` lease of class 2 or 3 has a longest hold: 4 h and 12 h. After it, renewal goes on unless a `reserved`
request (for class 3: any request of equal or better rank) needs the cards; then the holder gets a notice with
`reason_code: term_ended`. Time held before a preemption counts on in the successor lease; the count starts again after
`term_ended`. If the holder gives the cards back within the notice, or nobody wants them any more, that is the end of it. A term is a request to hand over: `at_deadline` is `asked`, and an equal class is never cut.

## 3. Windows

A window (`policy.windows`) is a **guaranteed minimum** for the class 3 work of its tenants, for example
01:00-06:00 for benchmark lanes. It is not their only time: outside it they are ordinary class 3 and run whenever nothing
better wants the cards. Inside it:

- their class 3 requests and leases count as class 2 against everyone else, and queue ahead of other tenants' class 2. Class 1
  passes, and preempts, as always;
- a class 2 lease that already runs keeps its cards until its term ends; then a waiting window request counts like a `reserved` one, and the holder gets the
  `term_ended` notice;
- there is no protection from the window tenants' own class 2: a benchmark a person asked for runs at any hour;
- **other class 3 work takes turns.** A class 3 request of another tenant has a turn on a card once it has waited since before the window tenants' last grant
  there, or once a window lease has held that card for longer than `turn_s`. It goes next on **that card**, ahead of the window request, and nowhere else; the turn lasts at most `turn_s`. A
  running window lease is asked for a turn (`term_ended`) only if the card is all it has or its client can `shrink`; a lease over four cards is not asked to end for one short job, and the waiting request
  shows `held`.

**At the edges.** When a window opens, standing class 3 leases of its tenants count as class 2 from then on. A lease **granted** in the window keeps that after the window until it ends, until its first checkpoint, or
for `tail_s` (60 min), whichever comes first. Then it is class 3 again.

## 4. Preemption

1. Only a **strictly better** class preempts. Equal or better is never forced. An owner override ranks above every class.
2. Resources are found in this order: free cards; idle models (section 6); cards a lease offered to give back;
   preemption. The smallest set of victims is taken: worst class first, then least work lost since the last
   checkpoint, then fewest cards beyond the need, then the youngest.
3. A victim has run at least `min_runtime_s` (120 s; 600 s for the benchmark role; per tenant), unless class 1 asks.
4. A victim inside its guard is skipped; the ticket's `blocked_by` says `guarded` and until when.
5. The new holder gets a card only when its memory is **measured** free, not when the old holder says so.

**Notice, grace, end.** The holder reads `preemption` in the reply to any renewal (and in events). It has the grace it
declared (`termination_grace_period_seconds`, 5-180 s, default 45). What happens at the deadline is in
`preemption.at_deadline` and follows from the lease's `preempt_mode`:

| `preempt_mode` | Whose lease | At the deadline |
| --- | --- | --- |
| `requeue` | The client sent `preempt_notice` | The lease ends as `preempted`, the server unloads its own models under it, and a successor request with the original time is queued |
| `unload` | The client did not opt in, but it registered a `vacate_url`, the lease is on the server's own models, and the tenant has a policy row of its own that says `notified` (never a tenant that was only guessed) | After the `vt.1` vacate request and its full window, the server unloads those models and ends the lease |
| `ask` | Every other client, and always a tenant whose policy is `opt_in` | Nothing is taken: today's vacate request, if a URL was given |

So a benchmark tenant (`role: benchmark` means `preemption: opt_in`) cannot be cut until its client opts in. The server
MUST NOT kill a process it did not start. If an outside program still holds memory after its lease ended, the card is
`occupied` (section 7), nobody gets it, and that tenant gets no new grant until it has let go.

A model that serves requests **without** a lease is moved the same way: a strictly better class that needs its card gives it
a notice (no new requests are routed to it), the grace runs, then the server unloads it. Every unload forced this way is written
to the audit log (`broker.forced_unload`).

**When the grace runs.** It runs in full from the moment the notice was **delivered**: in the reply to a renewal, or on the holder's open event stream. An undelivered notice waits for that at most
`notice_delivery_s` (20 s) longer. `renew_within_s` in every lease reply says when to come back; a client that renews by it, or listens, always gets its whole grace.

**One notice at a time.** A `forced` notice replaces an `asked` one, under a new `id`. `seq` rises whenever `at_deadline` or `devices` change or the deadline comes nearer. A client MUST react to a new `id` **or**
a higher `seq`, and MUST NOT treat a notice it knows as proof that nothing changed. After a restart a running notice has a new `id` and its full grace. The `vt.1` field `state` says `vacating` only for a forced
notice or a `vt.1` vacate request.

**`preempted` is not a failure.** A renewal, load or inference call made under a preempted lease answers `503 preempted`
with `Retry-After` and `successor_request`; mid-stream, an SSE error frame with that code. `GET /api/leases/{id}` keeps
saying `phase: preempted` for 24 h. A client SHOULD NOT count it as a failed attempt.

**What is "under a lease"?** A call that names it (`X-SF-Lease: <id>`, or the id of an instance of it). And a call that names none, when its key **and** label are those of a holder whose lease ended as `preempted`, until that holder has a
newer lease, its successor ticket has ended, or 24 h have passed; a holder that left with `?requeue=false` is done, and its later calls are calls like any other. Such a call MUST be answered `503 preempted` and MUST NOT load anything: the model would come back outside any lease, with other settings, on the card that was just
given away. While a **forced** notice runs, a load under the lease is refused with `503 preempting` and nothing is started (it would eat the grace); requests to a model that is already up go on.

**Calls without any lease** never see a new code. While their model is being moved they get `503 priority_hold` with `Retry-After`; when no card may be used, `507 gpu_leased` if a lease is the reason (with its `kind`), else `503
priority_hold`.

**The guard.** `PATCH {"no_preempt_for_s": 3600}`: for class 2 (also counting as class 2 in a window) at most 75 minutes, against everybody but the owner; for class 3 at most 20 minutes, against class 2 only: class 1
passes it. After it ends, the lease must pass a checkpoint (`{"checkpoint": true}`) before it can set another one. A checkpoint during a guard ends the guard. A waiting preemption takes effect at the checkpoint: its
notice is in that same reply. In one call the checkpoint counts first and then the guard, and a waiting notice wins over both. `checkpoint_seq` is the client's own rising number; a checkpoint that arrives late (a lower or equal
number) is ignored.

**Leaving in time.** Stop taking work, save, free the memory, then `DELETE` the lease. During a notice of a `requeue` lease that `DELETE` ends it as `preempted`
and queues the successor by itself, if the holder itself sent it (section 10; a call without any label counts as the holder's when the key is right); a `DELETE` by an admin or in another holder's name queues none. `?requeue=false` says the job needs no successor. A repeated `DELETE` answers
`404 lease_not_found` with the same `successor_request`, for 24 h. Outside a notice the default is a plain release, and `?requeue=true`
means "I yield early": the lease ends as `yielded` and a successor with the original time is queued.

**`phase` is `preempting` exactly while `preemption` is not null**, whatever its `at_deadline` says. An `asked` notice nobody followed ends (`vt.1` window
over) or stays with `deadline_in_s: 0` (a term) until the holder hands over or nobody wants the cards any more.

**Giving back some cards.** When `preemption.devices` is fewer than the lease has, a client with the `shrink` capability answers
`{"renew_time": "now", "release_devices": [1]}` and goes on with the rest. The notice is then over.

## 5. Life of a request and a lease

```
POST /api/leases (Prefer: respond-async)
   |-- cards free ------------------------------> 200 + lease (phase active)
   v 202 + Location
 queued <--> preparing --> granted (ticket done, lease pending_claim) -- first renewal within 60 s --> active
   |                                   |                                                                |
   |-- DELETE --> cancelled            '-- not claimed --> lease expired, successor                     |
   '-- max wait, or nobody asks for 15 min --> expired                                                  |
                                                                                                        v
   released (DELETE) | expired (TTL) | preempting --> preempted --> successor request, original time kept
```

- **Ticket.** `202` with `Location: /api/broker/v1/requests/rq_...` and `Retry-After`. `done` goes to true once and never back. A
  granted ticket carries `response.lease`. What follows an unclaimed grant or a preemption is a **new** ticket with the original time, named by
  `successor_request` (the bare id, `rq_...`) on the old lease and in the error.
- **Headers.** A `202` MUST have `Preference-Applied: respond-async`. `Prefer: wait=N` holds the first answer for at most N seconds.
- **Claiming.** A granted lease is `pending_claim`; the first `PATCH` claims it. A lease answered directly with `200` is already
  claimed.
- **Staying alive.** A ticket lives while its owner polls it, streams events with its key, or left a callback; otherwise it expires after `keepalive_s` (15 min; a class 3 request may ask for up to 2 h, any other gets `400 invalid_request_error`).
  The successor of a second unclaimed grant in a row is `dormant`: it keeps the place and is passed over until its owner asks again. A lease lives by renewal, within `renew_within_s`: a quarter of `idle_ttl_s`, and at most 20 s while no
  event stream is open.
- **An override that ends** does nothing to a lease that was granted under it.
- **Ended.** Leases stay readable for 24 h, tickets for 7 days. `GET /api/leases` lists standing leases only.
- **All or nothing.** All required claims are granted in one lease in one step. Optional claims never delay a grant, never preempt
  anyone and never reserve a card; `placement.missing` names them, and `lease.grown` tells when one was added.
- **No hold-and-wait.** A tenant that holds a `vt.2` lease and queues for more required cards gets `409 would_hold_and_wait`. Independent jobs of one tenant say so with different `job_id`s: then only the same job counts, and a lease
  without a `job_id` is another job than a request with one. A request without a `job_id` counts as every job of its tenant. `vt.1` leases never count, so programs can move over one by one.
- **A big request is not starved.** Once it is first in its class, cards are set aside for it as they free up. Later requests may still
  start on them if their `expected_duration_s` ends in time. Class 1 is never held back.

`phase` is the `vt.2` field. The `vt.1` field `state` keeps its four values; when it says `vacating` is in section 4.

## 6. Idle models are not holders

A loaded model nobody uses gives way to a waiting request. How soon depends on the tenant's policy, else on its class:

| Idle model | Gives way |
| --- | --- |
| Any but a pinned one, to a **strictly better** class | At once (nothing is in flight) |
| Class 3, to any class | After 30 idle seconds |
| Class 2, to any class | After 120 idle seconds |
| Tenant with `idle_evict_after` (an interactive chat has 1800 s by default) | Not before that time, to an equal or worse class. When the time is up the broker unloads it **by timer**, whether or not someone waits |
| Class 1 without `idle_evict_after` | After 1800 idle seconds |
| Pinned | Never, unless `settings.pinned_idle_evict_after_s` is set, or a reservation with `preempt` that the owner made at the panel covers the card |
| Loaded by an `opt_in` tenant, or by a program whose label no row knows, and in no lease | Never for anybody else (`resident_protected`), except for the owner's reservation at the panel (section 16) |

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

A program that is already on a card when it asks for it names itself with `usage` in the request; its own memory then does not count as `occupied`.
A `vt.1` caller gets an `occupied` card as before, until the owner sets `settings.vt1_refuse_occupied`; then it is `409 lease_conflict`, case `occupied`. In `observe` mode the state shows what would have been refused.

The broker fails closed: in doubt, no grant. A client SHOULD show `occupied` as "in use by a program outside the broker" rather than as a
refusal.

**Host memory** means commit charge, not free RAM: `available = commit free - declared but not yet used - reserve`. The reserve is **one number** for
the broker and for the server's own load check, `planner.min_commit_free_gb` (4 GiB): `short` is never above it, so the broker does not unload what a load was just allowed to use. In StudioForge `settings.host_reserve_gib` has no effect of its own.
No class goes below it. The marks are for the machine: 8, 4 and 2 GiB suit one whose cards alone take most of the commit limit. A larger page file raises the limit; then higher marks leave more time to react.

| Commit free | Level | Effect |
| --- | --- | --- |
| under 8 GiB | `low` | Class 3 requests that need RAM wait (`blocked_by: host_memory`) |
| under 4 GiB | `short` | Class 2 waits too; idle models are unloaded |
| under 2 GiB | `critical` | The worst-class preemptible holder of class 2 or 3 with the largest commit gets a notice with `resource: host_memory`: it must **end its process** (models of this server under the lease are ended by the server; the client only stops asking). One at a time; the next only after a new measurement still says so. Its successor waits until at least what it was using fits |

Both numbers are in the state document (`host_memory`), and so is the free space of the disk this server keeps its data on (`system_disk`: `ok`, `low` under
20 GiB, `critical` under 5 GiB) and of the disk with the models (`model_disk`; `unknown` when it is gone). The broker does not schedule disk space; it shows it, because a full or missing disk stops every tenant at once.

## 8. Waiting, renewing, events

The same news travels three ways: the reply to a renewal or poll, server-sent events, and an optional webhook. **Resources are the truth;
events are hints.** A client MUST work with polling alone.

- **Poll:** `GET /api/broker/v1/requests/{id}?wait=30` holds the answer up to 60 s. Respect `Retry-After` when not using `wait`.
- **Events:** `GET /api/broker/v1/events`, CloudEvents 1.0 JSON; `id:` rises, `event:` is the type. Reconnect with `Last-Event-ID`. If the gap is
  too old, the stream starts with `sync.required`: read the resources again. A comment line comes at once on connecting and every 15 s.
- **Webhook:** `callback: {url, secret}` on acquire. The client makes the secret (`whsec_` + base64). Signed as in Standard Webhooks: headers
  `webhook-id`, `webhook-timestamp`, `webhook-signature: v1,<base64 HMAC-SHA256 of id.timestamp.body>`. A receiver MUST compare in constant time, MUST reject a timestamp more than 5 min
  off, and MUST drop an id it has seen. `410` ends the callback. The host must be on the tenant's allow-list, which is empty at first.

**Time.** Durations on the server run on a monotonic clock. Every deadline comes as Unix seconds **and** as `..._in_s`; a client MUST use the
second, so a wrong clock does no harm. The same way in: programs send durations (`for_s`), and `until` is for people. `server_time` is in every lease, ticket, override, whoami and in the state's `generated_at`; a program that is more than 5 s
off it MUST NOT send `until`.

**Idempotency.** `Idempotency-Key` counts per API key, tenant and route for 24 h, on every `POST`, `PATCH` and `DELETE` under `/api/leases` and `/api/broker/v1`, `vt.1` calls included. Same key and body: nothing is done twice, and the answer
is the **present** state of what the first call made, not a copy of the old answer. If that lease or ticket has ended: `409 idempotency_ended` with `lease_id` or `request_id`, `phase` and `successor_request`. Different body: `422 idempotency_mismatch`.
Still running: `409 idempotency_in_progress`. A refused request is not stored under its key. A repeated guard with the key that set it is `200`, unchanged.

**Errors.** Broker routes answer RFC 9457 `application/problem+json`; `/api/leases` does so only if `Accept` lists it. Switch on `code`, never on text. The full
list is [`errors.json`](contracts/broker/errors.json): `retry` is `never`, `after_s` (the same call may succeed later; whether to wait is the caller's choice) or `after_change`; `cases` lists what `error.studioforge.code` can say inside a `409
lease_conflict`. The wording of the old cases stays as it is, and new cases do not use it. New in `vt.2`:

| Status | `code` |
| --- | --- |
| 400 | `no_preempt_too_long` (over 75 or 20 min, or no checkpoint since the last guard), `credential_in_query`, `callback_refused`, `invalid_policy` |
| 401 | `missing_api_key` |
| 403 | `not_your_lease` (a `vt.2` lease or ticket of someone else; a `vt.1` lease keeps `permission_denied`), `priority_not_allowed` (a guard on a class 1 lease), `owner_session_required`, `not_your_override`, `insecure_transport` |
| 404 | `request_not_found`, `override_not_found`, `key_not_found` |
| 409 | `would_hold_and_wait`, `idempotency_in_progress`, `idempotency_ended`, `broker_disabled`, `exact_load_unavailable`, `load_failed`, `not_preemptible`, `override_conflict` |
| 422 | `idempotency_mismatch`, `unsatisfiable` |
| 429 + `Retry-After` | `queue_limit`, `stream_limit` |
| 503 + `Retry-After` | `preempted`, `preempting`, `broker_not_ready`, `queue_unavailable`, `server_starting`, `leases_unreadable` |

## 9. Presence

Presence is kept in memory only: after a restart it is unknown until the app says it again, within 30 s. An app with `presence_rule` says whether a person is there: `PUT /api/broker/v1/presence {"present": true, "ttl_s": 90}` every 30 s while a page
is visible and had input in the last 120 s, a chat turn is being answered, or a voice session is open. No news for `ttl_s` means away; the broker
then waits until 5 min after the last sign before it lowers anything. It is one yes/no per tenant and carries nothing else. A chat request is its own
proof of presence. When presence changes, the tenant's standing leases and tickets change class with it.

## 10. Keys

- A key goes in the `Authorization` header and nowhere else. A credential in a query string (`key`, `api_key`, `apikey`, `token`, `access_token`, `authorization`,
  `secret`) MUST be refused (`400 credential_in_query`) and not logged.
- `GET /api/broker/v1/whoami` says what the presented key is: tenant, scopes, default priority, ceiling, and in plain terms what it may do. It is what a
  program's "Test key" button needs. It never returns the key or any part of it. On a server that lets this caller in without a key it answers
  `authenticated: false`; where a key is needed, no key is a 401.
- **No key** is `401 missing_api_key`; **a key that is unknown, revoked or expired** is `401 invalid_api_key`; **a key that is too weak** is `403
  permission_denied`. A client MUST tell them apart, say where the key is set, and MUST NOT retry them in a loop. A client MUST also read a `vt.1` server's
  plain 401 as "missing" or "invalid" by whether it sent a key.

**Whose lease is it?** A lease or ticket belongs to a *holder*, not to a key: several programs may share one. A caller below `admin` may renew, change, release or cancel it only if its key is the same principal **and** its `X-SF-Client`, when it sends one,
is the holder's name, the label the lease was taken with, or exactly the holder's family; or if it names the lease's job in `X-SF-Job`. A label that is another standing holder's is never enough. Else `403 not_your_lease`. This is the `vt.1` rule.

**One principal, several keys.** A key and the key that replaces it are one principal: leases, tickets, overrides and the policy row go on. That holds for a rotation and for a new key made under the same name as a live or just expired one.

| Action | Scope |
| --- | --- |
| Read state, queue, events, tenants, whoami | `read` |
| Lease, queue, renew, guard, yield, presence; lower the class of what is yours | `inference` |
| Pause **your own** tenants (`pause_tenant`): those in the key's stored row | `inference` |
| Read the audit lines of your own tenants, without the actor | `inference` |
| Tenant priority and ceiling, key policy, every other override, preemption by hand, the whole audit log | `admin` |
| End a lease that cannot be cut | A signed-in owner |

A key below `admin` can never raise its own ceiling or a tenant's. `PATCH /tenants/{name}` for a name the policy does not have yet creates its row.

## 11. Overrides: reserving, pausing, lending

`POST /api/broker/v1/overrides` with one of `reserve_devices`, `pause_tenant`, `priority`, `outrank_all`. `PATCH .../{id}` changes the end, the cards or `preempt` **in place**, without a gap in which somebody else could take the cards.

**A pause** keeps tenants *off* cards and leaves everybody else alone. This is how a script lends the cards of its own lanes: the owner's work reaches them through ordinary tenants.

```json
{"kind": "pause_tenant", "target": {"tenants": ["bench", "bench-judge"]}, "devices": [0, 1], "for_s": 7200, "preempt": true, "client_ref": "lend-7f3a"}
```

Without `devices` it counts everywhere. An `inference` key may pause the tenants of its own stored row, and nobody else (`403 permission_denied`).

Outside `enforce` an override is accepted and shown, but changes nothing: the reply says `enforced: false`. A script that relies on it MUST look.

**A reservation** keeps cards *for* somebody: a tenant's name, `"owner"` (the person at the machine, whose programs hold no lease), or `null` for nobody. While it stands the broker gives those cards to no one else, whatever their class, and does
not restore models onto them.

- With `preempt: true` those who must leave get the normal notice. One that cannot be cut stays until it ends; `waiting_for` lists it.
- **Models:** only a reservation the owner made at the panel moves every model on the card. One made with a key, an admin's included, moves what class 1 could: no pinned model, no chat model whose time runs, and nothing of a program that did not agree to it.
- A key MUST give an end, `for_s` (the normal form) or `until`, at most 7 days ahead (else `400 invalid_request_error`, `param: until`). An `until` that has passed is refused the same way. To go on, extend it.
- The server records `origin` (`panel` or `key`) and who made it. **A key changes and clears only what the same principal made** (`403 not_your_override`); what a person set at
  the panel is changed at the panel.
- It may start later: `starts_in_s`, and `for_s` then counts from that start. `PATCH` with `for_s` counts from now, and from its start while it has not begun. Instead of `devices` it may say `count`, with `class_keys` and `min_free_gib` (only with `count`; `400` beside `devices`): the server picks cards that nobody has booked for that time (section 20).
- Two reservations on one card conflict (`409 override_conflict`); pauses do not.
- A script that lends cards MUST NOT depend on the broker: it asks first and then pauses its own work whatever the answer was, or if there was none.

## 12. Limits (defaults of `policy.settings`)

| Name | Default | |
| --- | --- | --- |
| `tick_s` | 5 | Scheduler and measurement interval, 1 to 60 |
| `claim_s` | 60 | To claim a grant |
| `request_keepalive_s` | 900 | A ticket nobody asks about |
| `aged_after_s` / `reserved_after_s` | 14400 / 43200 | Aging |
| `term_class2_s` / `term_class3_s` | 14400 / 43200 | Longest hold while others wait |
| `min_runtime_s` | 120 | Before a lease can be preempted, except by class 1. Per tenant; benchmark role 600 |
| `guard_max_s` / `guard_class3_max_s` | 4500 / 1200 | Longest guard |
| `cut_yield_s` | 1800 | A successor stays behind the request it was cut for |
| `notice_delivery_s` | 20 | How long a notice waits to be seen |
| `reacquire_hold_s` | 60 | After a `vt.1` release. Per tenant; benchmark role 300 |
| `override_max_s` | 604800 | Longest end a key may set |
| `grace_default_s` | 45 | 5-180 may be asked for |
| `preempt_limit_per_hour` | 3 | The same tenant by class 2; class 1 is exempt |
| `resident_min_stay_s` | 60 | After a model became ready |
| `restore_cooldown_s` | 180 | Before a displaced model returns to that card |
| `settling_s` | 120 | After a restart: no preemption; a restored lease's cards go to others only after it renewed or expired |
| `pinned_idle_evict_after_s` | null | Pinned models never yield for being idle |
| `presence_away_after_s` | 300 | After the last sign of presence |
| `queue_per_tenant` / `queue_total` | 20 / 200 | Waiting requests |
| `queue_per_key` | 100 | Waiting requests of one key, whatever tenants it acts as |
| `event_streams` | 32 | |
| `host_reserve_gib`, `host_low_gib`, `host_short_gib`, `host_critical_gib` | 4, 8, 4, 2 | Commit charge (section 7) |
| `disk_low_gib` / `disk_critical_gib` | 20 / 5 | Told to everybody (section 20); stops nothing |
| `occupied_process_mib` / `occupied_unattributed_mib` | 512 / 1536 | Section 7 |
| `leftover_mib` | 1536 | What an old holder's processes may keep before the next grant |
| `clamp_vt1` | false | Apply ceilings to callers that use nothing of `vt.2` |
| `vt1_refuse_occupied` | false | Section 7 |
| `vt1_defaults` | false | A `vt.1` lease without a priority gets its tenant's default, a load under a lease the lease's class (section 2) |
| `vt1_reacquire_hold` | false | A card that was just given back is kept from other `vt.1` callers, too; tickets always wait for it |
| `vt1_preempts` | true | A `vt.1` caller that outranks what is in its way moves it (section 18) |

## 13. Privacy

- The broker holds scheduling data only: tenant, priority, resources, times, opaque ids. **No prompts, file names, titles, model outputs, images or audio.** A client MUST NOT put content in any
  field; `job_id` and `label` are random ids. `reason` on an opted-in request is dropped, and the state never shows one.
- An audit line has a closed set of actions, targets and fields: never a model id, a holder's text or a key's name. Every cut is in it (`broker.preempted`), so "why was my run cut last night?" has an answer after the lease is forgotten.
- A pause of several tenants writes one audit line for each of them.
- In the state, in tickets and in events a caller below `admin` sees other tenants as tenant, kind, priority and resources: no `holder`, `job_id`, `label`, model id or process name.
- **Old callers see what they always saw.** `GET /api/leases` and the leases inside a `409` or `507` keep every `vt.1` field with its real value, `model_ids` and `reason` included: an emptied `model_ids` would read as "nothing may load here". Only a caller that sends
  `X-SF-Protocol: vt.2` gets others' leases filtered; then those fields are **left out**, and the row says `filtered: true`. `GET /api/leases/{id}` always answers a caller below `admin` that way about another holder's `vt.2` lease.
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

`python -m studioforge_tenant.testing.conformance --url http://127.0.0.1:<port> --allow-policy-reset` runs the suite, and `run_conformance()`
does the same from a test. It talks HTTP only and needs no test hooks: a server with at least two cards and nothing on them, an `admin` key and two
`inference` keys (read from the environment). It **replaces the policy** and takes every card, so it refuses to start on a server with standing leases and must never be
pointed at one in use. A server conforms when every check passes. The fake broker in the same package passes it.

## 16. State machines

**Ticket** (`phase`). `stand-in` rows are the places the broker holds for `vt.1` callers (section 18).

| From | To | Trigger | If it goes wrong |
| --- | --- | --- | --- |
| - | `queued` | An opted-in acquire that cannot be granted now, and the queue was **saved** | Not saved: `503 queue_unavailable`, no ticket |
| `queued` | `preparing` | A plan exists: every required card is free, clearing, under an idle model, or under somebody this request may cut | The plan falls through in any later round: back to `queued`, its notices are withdrawn in that same round |
| `queued`, `preparing` | `granted` | All required cards measured free, after the last user left | The lease book refuses: back to `queued`, old place, next try after 5, 10 ... 60 s |
| `queued`, `preparing` | `expired` | Nobody asked for `keepalive_s`, or `max_wait_s` is over | - |
| `queued`, `preparing` | `cancelled` | `DELETE`; its key was revoked | - |
| `queued`, `preparing` | `failed` | The broker was switched off (`broker_disabled`) | - |
| `queued` | `failed` | This machine could not meet it for 60 s (`unsatisfiable`), or two exact loads failed | - |
| `preparing` (stand-in) | held | Its cards are free: nobody of an equal or worse class gets them until it asks again | It does not ask within its `keepalive_s`: `expired`, the cards are anybody's |

**Preemption** of a lease or of a model that serves without one.

| State | Entered by | Left by | Timeout | Failure branch |
| --- | --- | --- | --- | --- |
| running | - | A strictly better class needs what it has (a card, or host memory) and no guard, minimum runtime, limit or settling period stands against it | - | Any of those: the asker waits and `blocked_by` says which, until when |
| **asked** (lease, `forced: false`) | `ask` leases with a `vacate_url`; a term that is over | It leaves; or its window ends and it **stays** | The `vt.1` window | The request cannot be delivered: it stays, and is not asked again for one window |
| **notified** (lease, `forced: true`) | `requeue` and `unload` leases | It leaves; nobody needs it any more (withdrawn: it goes on as if nothing had been) | Delivery (at most `notice_delivery_s`) **plus** the whole grace | The deadline: *ended* |
| **draining** (model) | A busy model of a worse class | Its last request ends; nobody needs it any more (undrained); **somebody of the asker's class or better starts using it** (undrained) | `grace_default_s` | The deadline: *unloading*, whatever worse-class work it still does |
| **ended** (lease) | Leaving during a forced notice, or its deadline | - | - | The book did not let go: told again every round until it did |
| **unloading** | An idle model that gives way; a drained one; the models of an ended lease | It is gone from the next measurement | 60 s, then it is ordered again | **A class 1 answer is running on it: the unload waits for that answer.** The card stays taken, nobody is granted it |
| **restored / came back** | The card is free, nobody waits for it, `restore_cooldown_s` is over | Loaded once, with the settings it had | One attempt | It comes back with its next request |

A lease that was cut comes back as its successor ticket (`requeue`), with its original time. One that did not opt in is told by the `vt.1` vacate request and gets no ticket: while its cards are in
use by, or held for, those it was cut for, and for at most `cut_yield_s`, its calls answer `503 priority_hold` with `Retry-After`, a code that every old client has known all along; never `preempted`. Then they are calls like any other.

**A holder that has not opted in, and a class 1 request that needs its card.** What can happen to it follows from its tenant's row, and it is never a silent unload:

| The holder's tenant | The holder gave a `vacate_url` | It did not |
| --- | --- | --- |
| `opt_in` (every benchmark tenant) | The `vt.1` vacate request, once per window. If it does not leave, **it stays**; the class 1 request waits (`held`) | Nothing at all. The request waits |
| `notified`, with a row of its own, lease on this server's models | The vacate request and its whole window; then its models are unloaded and the lease ends | Nothing. The request waits |
| Anybody else | The vacate request; it may stay | Nothing. The request waits |

**What an `opt_in` tenant loaded without a lease** is not moved for anybody else, at no class, busy or idle, for a card or for memory: whoever needs it waits, or goes elsewhere. Three things end it: its own tenant (benchmarks also replace each other's idle models, as they always did), the model's own `ttl_s`, and the owner (a reservation with `preempt` made at the panel, or unloading it by name). Who loaded it counts, whoever uses it now, and a lease of another program that names it does not take it down when it ends. **A program whose label no policy row knows never agreed to anything either, so the same holds for its models** (only its own label moves them); a program that sends no label at all is no program we know of, and its models are ordinary ones. A request of such a tenant that runs on somebody else's model protects that model until it is answered.

The price is that class 1 may wait. Its ticket says `resident_protected`, whose it is, and `until` when the model goes by itself if nobody uses it (`ttl_s`). After 10 minutes the owner gets a notice that names the model or the lease, who loaded it and when it ends, also when the waiting program is an old client that only keeps asking.

## 17. What always holds

1. **One holder per card.** The lease book is the only record of who has a card, and every grant, the broker's included, is written there in one step that refuses a card already held.
2. **A class 1 answer is never cut.** Not by a deadline, not for memory, not when the lease above it ends: the unload waits for it.
3. **Nobody is unloaded without having been told, in words its client knows**, and never before the grace it was told. For an old client that is the vacate request (also when its address does not answer: then the whole window passes first). Idle models have nothing in flight and are not told.
4. **Only a strictly better class takes anything**, and only from those the policy allows: never an `opt_in` tenant's lease whose client did not opt in, never a model such a tenant loaded without one, never a pinned model, never a chat model whose own idle time runs. The owner's own hand (a reservation with `preempt`; for a pinned model also the `vt.1` `force`) is the one exception.
5. **Free means measured free**, after the last user left. In doubt nothing is granted.
6. **The broker cannot block the server.** A picture older than 60 s, a lock that does not answer within 2 s, five failed rounds: from then on everything is as if it were switched off.
7. **Switching off converges.** The first step needs no lock and no disk: from that instant every answer is the `vt.1` one, and no order that is still on its way is carried out. Then tickets end with `broker_disabled`, notices are withdrawn, drained models take requests again, and standing leases go on as
   `vt.1` leases. Nothing is unloaded by switching off.
8. **A crash recovers.** The server process is one point of failure for every tenant's lease, so its end must not look like the end of a lease: until the leases are back the lease routes answer `503 server_starting`, never an empty list, and each has at least 45 s to be renewed in. The book and the broker save separately. After a restart the book wins: a lease only the broker knows has ended, one only the book knows is a `vt.1` lease. After a crash, or with a damaged database, the broker starts by **observing**, whatever the
   configuration says, and says so (`held_back`).
9. **Every decision has a reason on record** (`GET /api/broker/v1/decisions`).

10. **One place decides whether a model may be moved**, for whom and when: `protection()` in `broker/scheduler.py`. Requests, a shortage of memory, the timers and reservations ask it; loads, lease grants and the rebalancer, which evict by themselves, get its answers from the gate.
11. **A sick probe holds nobody off.** While the cards cannot be read, drains whose request is gone are taken back and no call is refused for one; what protects a model goes on protecting it.

## 18. `vt.1` callers that outrank a holder

A `vt.1` caller cannot wait in the queue, so on its own it could never move anybody busy. When a `vt.1` acquire (or a model load) is refused, and by **policy** its class is strictly better than what is in its way, the broker keeps a
**stand-in** ticket for it: the preemption of section 4 begins, exactly as for a ticket of that class, and once the cards are free they are held for the caller until it asks again.

- **The answer does not change.** It is the refusal it always was, with the same code and the same `Retry-After`; what is new is that asking again works. Two refusals can be new for it: a card kept for somebody ahead of it (`409 lease_conflict` with the case, section 2), and `409 lease_vacating`
  while host memory its tenant is known to need is being freed (section 7).
- Its class here is the **effective** one of section 2, ceilings included, whatever `clamp_vt1` says. A program nobody mapped counts as the default tenant and moves nobody. **A class is only as good as the row behind it:** without a policy row for its key or label, the `priority` a caller states is taken as it is for the models it loads and the leases it holds, as before the broker. Give every program a row before switching on.
- A stand-in is made only when somebody is really on the way out. It lives for its `Retry-After` plus 30 s (60 to 240 s) after the last time the caller asked, and 15 min altogether. When its cards were free and the caller was refused all the same (for a reason that room does not cure), it is kept once more and not again: it ends as `stand_in_unused`, and the same caller gets no other for 15 min, twice as long each time in a row (at most 4 h). A tenant has at most four.
- It never becomes a lease by itself: only the caller's own next acquire takes the cards.
- A model load waits for the room itself, at most 75 s, then answers as ever.
- `settings.vt1_preempts: false` switches all of this off.

## 19. Fairness, and tenants that misbehave

Order: owner override, class, original time, arrival. Class 3 ages after 4 h and is reserved for after 12 h (section 2). A tenant has at most `queue_per_tenant` tickets waiting, a **key** `queue_per_key` whatever tenants it acts as, everybody together `queue_total`.

| A tenant that ... | gets |
| --- | --- |
| ignores a vacate request (`ask`) | to stay; it is asked again after a quiet window. The asker's ticket says `held` |
| ignores a forced notice | the end of its lease at the deadline; the server's models under it are unloaded; a program of its own that still holds memory makes the card `occupied` and keeps its tenant from new grants until it lets go |
| renews late | nothing worse, as long as the TTL has not run out. After that `404 lease_not_found` with `phase: expired`; it asks again like anybody |
| dies holding a lease | its end within about 10 s when its processes were named, else at the TTL |
| never claims its grants | the card taken back after `claim_s`, its place kept, and grants further and further apart |
| floods the queue | `429 queue_limit`; polling runs in four threads of the broker's own and slows nobody else |
| claims class 1 for everything | its ceiling |

**Host memory beside cards.** A request may need cards, memory, or both, and is granted when both are there. A tenant's row may say what its programs need (`host_memory_gib`), which counts for every acquire that does not say it itself, `vt.1` ones included. When the cards could be had and the memory could not, a class 1 or 2
request moves **one** thing at a time that is strictly worse (or idle for long enough to give way to anybody, section 6), cheapest first: an idle model with enough; idle models that together have enough, the largest first; and only for class 1 a busy model with enough (drained), then a lease with enough (notified). It does not matter which card they are on. After each one memory is measured again. Nobody is moved if it would still
not be enough.

## 20. The plan

`GET /api/broker/v1/plan` (`read`; `sfctl plan`) is one page that every tenant and a person can read, in `observe` as in `enforce`. For each card: `now`, the lease on it and when its holder said it will be done;
`outside`, memory used by a program without a lease; `bookings`, the reservations on it, the earliest first; `kept_off`, the pauses. Then who waits, the system memory that leases and bookings say they use, and the two disks.

**Say what you need, not which card.** An acquire with `devices: "auto"` takes `count`, `min_free_gib` and `class_keys` (`["sm_120-32g"]`, as the plan shows them), and says `expected_duration_s` and `host_memory_gib`. A tenant that names a card takes that card, free or not,
while another one stands empty.

- `expected_duration_s` is information. Nothing ends because of it: a lease lives by renewal. A holder that needs longer, or less, says so with `PATCH {"renew_time": "now", "expected_remaining_s": 1800}`.
- In `enforce`, `expected_duration_s` and `host_memory_gib` make the caller a `vt.2` one (section 1). Send `idle_ttl_s` with them: without it a `vt.2` lease lives 90 s between renewals, a `vt.1` one an hour.
- `host_memory_gib` in the plan is a promise to the others. What the broker does when memory runs short is section 7.

**`leases.plan_ahead`** (default `false`; `sfctl config set leases.plan_ahead=true`, then restart the server) lets bookings count, in `observe` too:

1. An automatic placement takes a card that nobody else has booked for the time it is wanted before one that somebody has, and a card booked for its own tenant before both. Without `expected_duration_s` every coming booking counts.
   It is an order among the cards that fit: when only booked cards are free, the caller gets one.
2. A holder that is asked to leave is told where it can go: the vacate request ([`TENANTS.md`](TENANTS.md) section 4) has `move_to` (index, class and free memory of each card), as many free cards as it holds, chosen as an automatic placement of its own would be, from what it said it needs.
   A holder that said nothing is sent only to cards of the class it is on. Two holders on their way out are never sent to one card, and nobody to a card that another tenant has booked for the time the holder still needs. No free card fits: no `move_to`.

**A disk that is almost full** is everybody's: the server's own (`system_disk`) and the one with the models (`model_disk`). Below `disk_low_gib` (20 GiB) it is `low`, below `disk_critical_gib` (5 GiB) `critical`; both are
in `policy.settings`, changed with `PUT /api/broker/v1/policy`. While it is, every reply about a lease (the grant, a renewal, `touch`) has `disk_low`: `[{"disk": "model_disk", "free_gib": 12.0, "level": "low"}]`, the plan marks the disk,
and the event `disk.low` (`resource`, `level`, `gib`) went out once per level; the next one comes after the disk had 10 % more than `disk_low_gib` free again. It is information: nothing is refused, ended or waits because of it. A program that writes much stops writing, or clears up.

Nobody is moved by the server. The holder takes a lease on those cards, starts there, and releases the old one.

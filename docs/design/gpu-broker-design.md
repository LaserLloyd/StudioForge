<!-- SPDX-License-Identifier: MIT-0 -->
# Design record: GPU priorities and queue (`vt.2`)

> **Why, not what.** [`BROKER.md`](../BROKER.md) is normative and wins wherever the two differ. Names of programs are generic; machine details are left out.

Design, 2026-12-22, amended the same day with the bench lead's answers (§9; changed places are marked **[B1]**-**[B6]**). Nothing here is deployed. Rig: GPU 0,1 = RTX 5090 (32 GB), GPU 2,3 = RTX 3090 (24 GB).

**In one paragraph.** StudioForge already has most of a broker: exclusive GPU leases, three priority tiers with the same
meaning the owner described, a polite "please vacate" callback, a tenant registry and a client library (`vt.1`). It lacks a
queue, a call-back when cards free up, real preemption, RAM accounting, sight of programs that hold a card without a
lease, and rules on who may claim which priority. `vt.2` adds those to the same lease resource. Old clients get exactly
today's answers until they opt in.

**Marking.** [R] = read in code, config or a log on 2026-12-22. [I] = inferred, to be confirmed by the package that touches it.
Paths are relative to this repository.

Contents: 1 What exists · 2 The protocol · 3 Access, keys, privacy · 4 Bench constraints · 5 Per-service changes ·
6 Failure modes · 7 Work packages, test, rollout, rollback · 8 Standards and licences · 9 Open questions

---

## 1. What exists today

### 1.1 StudioForge

| Piece | What it does | Where |
|---|---|---|
| Priority tiers | 1 = active chat, 2 = dispatched agent, 3 = background (default). Sent per load and per chat request. The load gate serves the best tier first, with no aging, on purpose | [R] `SF/src/studioforge/core/priority.py` |
| `priority_hold` | While a tier 1 or 2 load is in flight, worse-tier requests get 503 | [R] `core/manager.py` `_refuse_if_held` |
| Leases | Whole cards only. Holder, models, idle TTL (3600 s default, `null` = until released), priority, saved in SQLite, restored after a restart | [R] `core/leases.py`, migrations 008, 010, 012, 013 |
| Vacate | A strictly better class naming the card causes **one POST** to the holder's `vacate_url`. The asker gets `409 lease_vacating` and re-asks every 15 s for up to 180 s. "The book never takes a lease away" | [R] `manager._vacate_or_conflict`, `docs/TENANTS.md` §4 |
| Grant | Unloads idle residents of equal or worse tier. Refuses for a busy, pinned or better-tier resident; `force` overrides the last two only | [R] `manager.grant_lease` |
| Auto placement | `devices:"auto"`, `min_free_gib`, `prefer`, `avoid`, `count` (one card class). Never asks anyone to vacate | [R] `leases.choose_auto_devices` |
| Lease instances | A lease can have its own exact copies of a model (`<model>:<n>`); they end with the lease (410 `instance_released`) | [R] `docs/MULTI-INSTANCE.md`, `core/instances.py` |
| Tenant registry | Name, family, default priority, health URL; polled every 30 s; never starts or stops a tenant | [R] `core/tenants.py` |
| Client library | `packages/studioforge-tenant` (`httpx` only). voice-server, image-frontend and chat-app do not import it; each has its own client | [R] package and import search |
| Who holds VRAM | Per process and per card from Windows PDH counters | [R] `core/vram_holders.py` |
| Host RAM | Physical RAM is reported. I found no commit-charge check in planner or supervisor | [R] `core/gpu.py` `system_ram`; [I] "no check" |
| Restore | A model displaced by a priority **load** is reloaded once if it was recently active. A model evicted by a **lease** only gets an eviction record | [R] load path; [I] lease path |

**"Bench-first" is not a named policy in the StudioForge code.** [R] A search found no such setting. What produces the effect:
StudioForge's own benchmarks lease at class 2 (`benchmark.lease_priority: 2`, live); `TENANTS.md` §6.9 tells tenants that
lease kind `benchmark` means "stand down"; image-frontend and chat-app hard-code that stand-down; and people follow it.

### 1.2 The tenants

Five kinds of tenant were looked at: a **video pipeline** (long runs, leases a render card and optionally a second card), an **image front end** (short renders, works for others too), a
**voice server**, a **chat app**, and remote **benchmark lanes** with a translation tool. What they had in common: some leases said no class and could not be asked to leave; an idle embedding
model could block a whole card; waiting meant polling; a crashed program could hold its card for a long time; lending cards by hand was invisible to the server.

### 1.3 Two facts that shape the design

1. **`nvidia-smi` cannot give VRAM per process on this machine.** Under Windows' WDDM driver NVML returns 0 bytes for every
   process [R] `vram_holders.py`. StudioForge's PDH reader can. The broker uses that, not `nvidia-smi`.
2. **RAM means commit charge.** Measured 2026-12-22 evening: 127.4 GiB physical, commit limit 150.8 GiB, 77.4 GiB commit free;
   one Python process alone had 34.8 GiB committed [R]. Physical free RAM looked fine (89.4 GiB). Only the commit figure
   shows the shortage that hit the rig today.

---

## 2. The protocol

### 2.1 Decisions

| Question | Decision |
|---|---|
| Where | A module inside StudioForge, `src/studioforge/broker/`. The scheduling core has no LLM knowledge and no I/O, so ComfyUI and speech are ordinary tenants |
| One truth | The existing `LeaseBook` stays the only record of who has a card. The broker adds queue, policy and enforcement. There is no second book |
| HTTP shape | Leases stay at `/api/leases`. New resources live under `/api/broker/v1/` |
| Opt-in | Standard header `Prefer: respond-async` (RFC 7240) on `POST /api/leases`; body `"queue": true` means the same. Without either: today's answers, byte for byte |
| Waiting | `202 Accepted` + `Location` to a request resource shaped like a long-running operation (AIP-151) |
| Telling | Three ways, same content: the reply to every lease renewal, an SSE stream, an optional signed webhook. The resource is the truth; events are hints |
| Preempting | Slurm's REQUEUE: notice, grace, release, automatically re-queued with its age kept |

### 2.2 Priority classes

| `priority` | `priority_class_name` | Means | Examples |
|---|---|---|---|
| 1 | `interactive` | A person is waiting right now | Chat turn, open voice session, single picture asked for by hand, edit in video-pipeline |
| 2 | `requested` | A person started it and will look at it | video-pipeline run, benchmark someone asked for |
| 3 | `background` | Nobody is waiting | Scheduled bench lanes, translation slots, embedding/indexing, scheduler-made pictures |

These are the numbers already on the wire. **Lower is better.** Unstated = 3.

**Effective priority** is worked out by the server, in this order:

1. The value asked for, else the tenant's `default_priority`.
2. Clamped to the **tenant's** ceiling, which is where ceilings live **[B2]**. A key may carry an extra cap; the lower-ranked of the two
   counts. If a **model rule** of the key matched the call (§3.1), the rule's tenant, default and ceiling are used and the key's cap is not.
   A clamp never fails the call; the reply carries `priority_requested`, `priority` and `priority_clamped_by`.
3. Clamped by presence, for tenants that have the rule (§2.4).
4. Replaced by an owner override, if one applies. The override wins over everything.

**Queue rank** = (owner override first, class, aged-or-not, original request time).

**Aging changes the place in the queue, never the right to preempt.** Otherwise old background work could evict a person's run.

| Waited | Effect on a class 3 request |
|---|---|
| 4 h | Ranks among class 2 requests by original request time |
| 12 h | Becomes `reserved`: the broker sets cards aside for it as they free up, and class 2 holders past their term must hand over (below). Class 1 still passes |

**[B1] Aging caps at class 2.** However long it has waited, a request never ranks above, or takes a card set aside for, a class 1 request.

**Terms.** A `vt.2` class 2 or 3 lease has a term (`max_term_s`: class 2 = 4 h, class 3 = 12 h). When it ends, renewal goes on
unless a `reserved` request (or, for class 3, any queued request of equal rank) needs those cards. Then the holder gets the normal notice with
`reason_code: term_ended`. This is a term expiring, not a lower class preempting.
**[B1]** The 12 h class 3 term is the longest *hold for one model's whole run*: time held before a preemption counts on in the lease that follows it,
and the count starts again only after a `term_ended`.

**Windows [B5]** (`broker.windows`): daily 01:00-06:00 JST, tenants `bench` and `bench-judge`. Set by the owner. A window is a guaranteed
**minimum** for the lanes, not their only time: outside it they are ordinary class 3 and run whenever nothing better wants the cards. Inside it:

- a class 3 request or lease of a window tenant counts as class 2, and queues ahead of other tenants' class 2 requests. Class 1 still passes and still preempts;
- a class 2 lease that was already running keeps its cards until its term ends;
- the window gives no protection against the window tenants' own class 2: a benchmark a person asked for runs at any hour;
- **lanes alternate with other class 3 work.** A class 3 request of another tenant (the translation tool) that has been waiting since before the lane's last grant on a
  card it could use takes the next turn there. An opted-in lane that has held such a card for `turn_s` (2 h) gets a `term_ended` notice while
  somebody is waiting for a turn.

### 2.3 Preemption rules

1. Only a **strictly better** class preempts. Never equal, never better. The owner override is the only exception.
2. Free resources first, in this order: (a) free cards, (b) idle residents, (c) shrinking a lease that offered it, (d) preempting.
3. Among possible victims choose: worst class; then least work lost since its last checkpoint; then fewest cards beyond the need;
   then the youngest. Take the smallest set that is enough.
4. A victim must have run `min_runtime_s` (120 s), unless class 1 is asking.
5. A victim inside `no_preempt_until` is skipped. The asker is offered other cards, or a ticket that states that time.
6. The new holder gets the cards only after memory is **measured** free (§2.7), not when the old holder says so.

**Notice and grace.** Grace is what the holder declared at acquire, `termination_grace_period_seconds`, within 5-180 s (default 45):

| Tenant | Grace | Does in that time |
|---|---|---|
| voice-server | 15 s | Finish the sentence, unload |
| Bench engine | 60 s | Stop cleanly, save |
| video-pipeline, image-frontend | 90 s | Finish the item if it fits, else cancel and re-queue it |

**`no_preempt_until`.** Class 2 only (including class 2 by owner override or window). At most **75 min** from when it is set. After it ends, the lease must pass
one checkpoint (`"checkpoint": true` on a renewal), where a waiting preemption takes effect, before it can set another. So guards cannot be
chained. The owner override ignores guards.

**`preempt_mode`** on a lease says what the broker may do at the deadline. **[B4]** It is `requeue` only if the acquire said
`"client_capabilities": ["preempt_notice"]`; queueing or `"protocol": "vt.2"` alone never makes a lease cuttable:

| Mode | Who | At the deadline |
|---|---|---|
| `requeue` | Clients that sent `preempt_notice` | Lease ends as `preempted`. StudioForge stops its own model instances under it. For an outside program see §6 |
| `ask` | Everyone else, old clients included | Today's behaviour: one vacate POST if a URL was given; the lease is never taken |

So **a bench lane cannot be cut until the remote box's client opts in**. Until then the owner's way to take those cards is an owner action or his
existing lending switch.

### 2.4 Presence: when is image work "interactive"? (the remote box question 1)

**Image work is class 1 only while a person is present. Presence is reported by the app and expires by itself.**

*Present* means one of:

- a page of the app is visible (`document.visibilityState`), not auto-locked, and had input in the last 120 s;
- a chat turn is being answered;
- a voice session is open.

The app sends `PUT /api/broker/v1/presence {"present": true, "ttl_s": 90}` every 30 s while that holds. No news for 90 s means away. The
broker then waits until 5 min after the last sign of presence before lowering anything, so a short glance away changes nothing. (5 min is chat-app's existing "active" limit.)

| Image work | Person present | Nobody present |
|---|---|---|
| Up to 4 pictures asked for by hand | 1 | 3 |
| Bigger batch started by hand | 2 | 3 |
| Made by a scheduler (heartbeats, routines) | 3 | 3 |

- The broker applies it to standing leases and tickets when presence changes, both ways.
- A chat request is its own proof of presence and is not clamped.
- image-frontend works for others, so its lease carries `on_behalf_of: "chat-app"`. The rules of **both** tenants apply, the stricter wins.
  Its lease priority is the best class among its unfinished jobs, updated by renewal.
- Presence is one yes/no per tenant. It holds no page, user or content information.

### 2.5 Resources

A request has one or more **claims**. All required claims are granted together in **one** lease, or none are.

```json
"claims": [
  {"name": "render", "count": 1, "mode": "exclusive", "min_free_gib": 30, "prefer": [1, 0], "class_key": "sm_120-32g"},
  {"name": "brain",  "count": 1, "mode": "exclusive", "min_free_gib": 20, "prefer": [2, 3, 0], "optional": true}
],
"host_memory_gib": 50
```

| Field | Meaning |
|---|---|
| `devices` | Exact cards (`[3]`, `[0,1]`). Honoured strictly: pinning always survives |
| `count`, `class_key`, `prefer`, `avoid` | Choose for me; same rules as today's auto placement |
| `mode` | `exclusive` = nobody else loads there, even into free memory. `shared` = reserve `vram_gib` only |
| `optional` | The lease may start without it. `placement.missing` lists it. The broker may add it later (`lease.grown`) |
| `host_memory_gib` | Commit charge the whole job will need |

The old `devices` / `count` / `min_free_gib` fields still work and mean one exclusive claim.

**Requested against measured.** VRAM: the larger of what is reserved and what PDH measures. The peak seen per tenant is kept, so that a request
well under its past peak gets a `warning` in the reply.

**Shared cards** suit small residents (embedder about [I] 8-10 GiB, speech 7.2 GiB [R]) on GPU 3. voice-server's decision S3 left sharing out because
nobody had measured the audio jitter. So `shared` is in the contract but `broker.shared_enabled` stays **false** until it is measured. Until then a small tenant takes the whole
card but gives way easily.

**Host RAM.** Every 5 s: `available = commit_free - (declared but not yet used) - reserve`. Reserve = 16 GiB, the same margin the job runner uses [R].

| Commit free | Broker does |
|---|---|
| Under 24 GiB | Class 3 requests that need RAM wait (`blocked_by: host_memory`) |
| Under 16 GiB | Class 2 waits as well; idle holders are told to release |
| Under 8 GiB | Preempt the worst-class holder with the largest commit (`resource: host_memory`: it must **end its process**, not only free VRAM); alert in the panel |

A StudioForge model load declares its own estimate, learned from the measured commit of past loads [I: starts at 4 GiB].

**Idle residents are not holders.** A loaded model that nobody is using gives way to a queued request of **any** class:

| Resident | Yields after idle for | Never within |
|---|---|---|
| Class 3 (embedder) | 30 s | 60 s of becoming ready |
| Class 2 | 120 s | 120 s |
| Class 1 (chat model) | 300 s and nobody present | 120 s |
| Pinned | 1800 s and nobody present | 120 s |

Afterwards it is restored once, with exactly the same settings, if it fits. Class 3 returns on its next request instead (the embedder reloaded in 3.7 s [R]
a log). This replaces the need for `force`. **chat-app's models are exempt until the owner answers question 2 (§9).**

These rules live in the broker's own tables. No model's saved settings change, and nothing is written to the model store.

### 2.6 Life of a request and a lease

```
 POST /api/leases  (Prefer: respond-async)
        |
        |-- cards free now ------------------------------------> 200 + lease
        |
        v 202 + Location
   +---------+  cards chosen, holders told  +-----------+  memory measured free  +---------------+
   | QUEUED  | ---------------------------> | PREPARING | ---------------------> | PENDING_CLAIM |
   +---------+ <--------------------------- +-----------+                        +-------+-------+
     |  |  ^        plan fell through                            first renewal within 60 s|
     |  |  |                                      no renewal: cards go back,              v
     |  |  +---- one more try at its old place <--------------------------------      +--------+
     |  +-- DELETE --> CANCELLED                                                      | ACTIVE |<--+ renew
     +-- max wait / nobody asks any more --> EXPIRED                                  +---+----+---+
                                                                                         |
        +--------------------+-------------------------+--------------------------------+
        | DELETE             | TTL ran out             | better class / RAM / owner / term
        v                    v                         v
   +----------+        +---------+             +------------+  holder releases, or deadline  +-----------+
   | RELEASED |        | EXPIRED |             | PREEMPTING | -----------------------------> | PREEMPTED |
   +----------+        +---------+             +------------+                                +-----+-----+
                                                                                                   |
                                      new QUEUED request, original time kept (`successor_request`) <+
```

- The field is **`phase`** (lower case: `active`, `preempting`, `preempted` ...). The old `state` field keeps its four values; a preempting lease shows
  `vacating` there.
- Ended leases stay readable at `GET /api/leases/{id}` for 24 h, so "was I preempted or did it break?" always has an answer. They are not in the `GET /api/leases`
  list.
- **`PENDING_CLAIM`** protects against granting cards to a client that has died or been paused.
- `vt.2` lease TTL: 90 s on the rig, 900 s for the remote box's lanes. Renew at a quarter of it, but at least every 20 s when no event stream is open.
- A waiting request stays alive while someone polls it, streams events, or left a callback. Otherwise it expires after 15 min.

### 2.7 How the broker sees the real cards (the remote box question 2)

**Rule: every program that uses a GPU or a lot of RAM holds a lease for it**, ComfyUI and speech included. The program that starts a ComfyUI covers it. Renewals carry
`"usage": {"pids": [1234]}`; child processes count too. A pid is matched together with its start time, so a reused number cannot match. Pids are accepted only from callers on the rig.

**And the broker checks.** Every 5 s it compares each card's PDH list with the leases and its own models:

| Found | Result |
|---|---|
| Process with 512 MiB or more on a card, not ours, not under a lease, seen twice 10 s apart | Card is **`occupied`**: no exclusive grant, no automatic placement. Listed under `unleased`, alert in the panel |
| A lease covers the card but not that process | Lease stands, `usage_mismatch` is shown |
| Memory in use that no process explains (over 1.5 GiB) | `occupied`, `unattributed` |
| Desktop programs under the limit | Ignored |
| **Any card reports 0 bytes in total** | GPU reading is broken: grant **nothing** anywhere, keep the queue, `blocked_by: probe_unhealthy` |

The broker never kills a process it did not start. A new grant is given only when the card's measured free memory reaches the request and the previous holder's processes
are down to a leftover of at most 1.5 GiB in total (an adopted ComfyUI keeps a CUDA context after `/free` [R]).

### 2.8 Endpoints

All bodies JSON. Times are Unix seconds, as in today's API; every deadline also comes as `..._in_s`, which clients should use, so clock differences do not matter.

| Method and path | Scope | Purpose |
|---|---|---|
| `GET /api/broker/v1/state` | read | The whole picture (§3.2) |
| `POST /api/leases` | inference | Acquire; with `Prefer: respond-async`, or queue |
| `GET /api/leases/{id}` | read | One lease, ended ones too (**new**; today there is only the list) |
| `PATCH /api/leases/{id}` | inference, own | Renew; also `priority`, `no_preempt_for_s`, `checkpoint`, `usage`, `expected_remaining_s`, `release_devices` |
| `DELETE /api/leases/{id}` | inference, own | Release. `?requeue=true` = yield early: release and go back in the queue |
| `GET /api/broker/v1/requests` | read | The queue |
| `GET /api/broker/v1/requests/{id}?wait=30` | read | One request; holds the answer up to 60 s |
| `PATCH` / `DELETE /api/broker/v1/requests/{id}` | inference, own | Change priority / cancel |
| `GET /api/broker/v1/events` | read | SSE |
| `PUT /api/broker/v1/presence` | inference, own | §2.4 |
| `GET /api/broker/v1/tenants` · `PATCH .../tenants/{name}` | read · **admin** | Default priority, ceiling, rules |
| `GET` · `POST` · `DELETE /api/broker/v1/overrides[/{id}]` | read · **admin** | Owner's manual settings |
| `POST /api/broker/v1/preemptions` | **admin** | Start a preemption by hand, with normal notice and grace |
| `GET /api/broker/v1/audit` | **admin** | Who changed what |

**Queue for a card**

```http
POST /api/leases HTTP/1.1
Authorization: Bearer <key>
X-SF-Client: video-pipeline
Prefer: respond-async, wait=5
Idempotency-Key: "7c1f0e5e-2b0b-4c55-9b53-3f6f0a8f9a11"
Content-Type: application/json

{"holder": "video-pipeline", "protocol": "vt.2", "priority": 2, "job_id": "k3v9",
 "claims": [{"name": "render", "count": 1, "min_free_gib": 30, "prefer": [1, 0]},
            {"name": "brain", "count": 1, "min_free_gib": 20, "prefer": [2, 3], "optional": true}],
 "host_memory_gib": 50, "expected_duration_s": 5400,
 "termination_grace_period_seconds": 90, "idle_ttl_s": 90, "max_wait_s": 86400}
```

```http
HTTP/1.1 202 Accepted
Location: /api/broker/v1/requests/rq_01JFQ8
Retry-After: 15
Preference-Applied: respond-async

{"name": "requests/rq_01JFQ8", "done": false,
 "metadata": {"phase": "queued", "tenant": "video-pipeline", "priority": 2, "priority_requested": 2, "priority_clamped_by": null,
   "position": 2, "ahead_of_you": {"1": 0, "2": 1, "3": 0}, "created_at": 1797950000, "age_s": 0,
   "estimated_wait_s": 1260, "estimate_quality": "low",
   "blocked_by": [{"code": "held", "devices": [1], "tenant": "image-frontend", "priority": 2, "until": null}]}}
```

When it is granted, `GET` answers `{"name": "...", "done": true, "response": {"lease": {...}}}`. The first `PATCH` claims it. If it ends without a lease:
`{"done": true, "error": {"code": "request_expired", ...}}`. `estimated_wait_s` is `null` when there is nothing to base it on.

**Renew, and hear about a preemption**

```http
PATCH /api/leases/ab12cd34ef56
{"renew_time": "now", "usage": {"pids": [32964]}, "expected_remaining_s": 900}
```
```json
{"id": "ab12cd34ef56", "phase": "preempting", "state": "vacating", "devices": [1, 2],
 "preemption": {"id": "pr_9", "reason_code": "higher_priority", "resource": "gpu", "devices": [1],
                "by_priority": 1, "deadline_at": 1797950400, "deadline_in_s": 88},
 "...": "all of today's lease fields"}
```
**[B4]** `phase` and `preemption` are additional fields. Every field of today's renewal reply keeps its name, type and meaning, so today's client ignores them safely.
`preemption.devices` can be fewer cards than the lease has. The holder can then give back just those with `{"renew_time": "now", "release_devices": [1]}`.

**Guard:** `PATCH /api/leases/{id} {"renew_time": "now", "no_preempt_for_s": 3600}`; reply has `no_preempt_until`.

**Overrides**

```json
{"kind": "reserve_devices", "devices": [2, 3], "tenant": "image-frontend", "until": 1797980000, "preempt": true}
{"kind": "priority", "target": {"request_id": "rq_01JFQ8"}, "priority": 1, "until": 1797960000}
{"kind": "outrank_all", "target": {"tenant": "video-pipeline"}, "until": 1797960000}
{"kind": "pause_tenant", "target": {"tenant": "bench"}, "until": null}
```
`reserve_devices` with `"tenant": "owner"` = the person at the rig, and `null` = nobody. **[B3]** It needs an end time when a key sets it. The server records who made it
(`origin`: `panel` or `key`), and a key can clear only reservations made with that same key: `unfree-rig` clears exactly its own, never one a person set at the rig.
`free-rig` sends the reservation first and then pauses the lanes **whatever the broker answered**, or if it did not answer. While a reservation stands, the broker gives those cards to no one else, so **a pair lent by hand is never handed back to the bench**.

**OpenAPI 3.1 sketch** (the full file is package A's first output):

```yaml
openapi: 3.1.0
info: {title: StudioForge broker, version: "1.0", license: {name: MIT-0, identifier: MIT-0}}
paths:
  /api/leases:
    post:
      parameters:
        - {name: Prefer, in: header, schema: {type: string, examples: ["respond-async, wait=5"]}}
        - {name: Idempotency-Key, in: header, schema: {type: string, maxLength: 255}}
      requestBody: {content: {application/json: {schema: {$ref: "#/components/schemas/LeaseRequest"}}}}
      responses:
        "200": {description: Granted, content: {application/json: {schema: {$ref: "#/components/schemas/Lease"}}}}
        "202":
          description: Queued
          headers: {Location: {schema: {type: string}}, Retry-After: {schema: {type: integer}}}
          content: {application/json: {schema: {$ref: "#/components/schemas/Operation"}}}
        "409": {description: Refused as today (callers that did not opt in)}
        "422": {$ref: "#/components/responses/Problem"}
        "429": {$ref: "#/components/responses/Problem"}
        "503": {$ref: "#/components/responses/Problem"}
  /api/broker/v1/requests/{id}:
    get: {responses: {"200": {content: {application/json: {schema: {$ref: "#/components/schemas/Operation"}}}}}}
components:
  securitySchemes: {bearer: {type: http, scheme: bearer}}
  schemas:
    Priority: {type: integer, enum: [1, 2, 3], default: 3}
    Claim:
      type: object
      properties:
        name: {type: string, pattern: "^[a-z0-9_-]{1,24}$"}
        count: {type: integer, minimum: 1, maximum: 16, default: 1}
        devices: {type: array, items: {type: integer}}
        mode: {type: string, enum: [exclusive, shared], default: exclusive}
        min_free_gib: {type: number}
        vram_gib: {type: number, description: "required when mode is shared"}
        prefer: {type: array, items: {type: integer}}
        avoid: {type: array, items: {type: integer}}
        class_key: {type: string}
        optional: {type: boolean, default: false}
    Operation:
      type: object
      required: [name, done]
      properties: {name: {type: string}, done: {type: boolean}, metadata: {type: object}, response: {type: object}, error: {type: object}}
```

### 2.9 Events

CloudEvents 1.0 JSON. SSE: `id:` is a rising number, `event:` the type, `data:` the CloudEvent. Reconnect with `Last-Event-ID`. If the gap is too old the
stream starts with `sync.required`: read `state` again. A comment line every 15 s keeps the connection open. Browsers cannot set headers on `EventSource`, so web pages
use `fetch` streaming or go through their own server; **a key never goes in the URL**.

```
id: 48213
event: com.laserlloyd.studioforge.lease.preempt_notice
data: {"specversion":"1.0","id":"48213","source":"/studioforge/broker","type":"com.laserlloyd.studioforge.lease.preempt_notice",
data:  "subject":"leases/ab12cd34ef56","time":"2026-12-22T13:40:00Z","datacontenttype":"application/json",
data:  "data":{"tenant":"video-pipeline","priority":2,"devices":[1],"resource":"gpu","reason_code":"higher_priority","by_priority":1,"deadline_in_s":90}}
```

| Type (after `com.laserlloyd.studioforge.`) | When |
|---|---|
| `request.queued` · `request.updated` · `request.ended` | Joined; place or estimate changed (at most every 10 s); cancelled or expired |
| `lease.granted` | Cards are ready: claim within 60 s |
| `lease.grown` | An optional claim was added |
| `lease.preempt_notice` · `lease.preempted` | Notice with deadline; it is over |
| `lease.released` · `lease.expired` | |
| `lease.usage_mismatch` · `device.occupied` · `device.free` | From §2.7 |
| `host_memory.low` · `policy.changed` · `sync.required` | |

**Webhook** (optional): `"callback": {"url": "...", "secret": "whsec_..."}` on acquire. The client makes the secret itself. It is sent only in the request body, held like today's
`vacate_token`, and never shown or logged. Signed the Standard Webhooks way: headers `webhook-id`, `webhook-timestamp`, `webhook-signature: v1,<HMAC-SHA256 of id.timestamp.body>`. Receivers reject a
timestamp more than 5 min off and drop repeated ids. Up to 5 tries within the grace; 410 disables the callback; redirects are not followed. An old lease with a `vacate_url` still gets today's POST.

**Recommendation:** use SSE plus renewals; the remote box then needs no open port. Use webhooks only where a program cannot hold a connection.

### 2.10 Answers and error codes

Broker routes answer errors as RFC 9457 `application/problem+json`. `/api/leases` keeps the OpenAI-shaped error unless the caller sends that `Accept` (as today [R] `api/problem.py`).
Inference routes always keep the OpenAI shape.

| Status | `code` | Meaning | Client does |
|---|---|---|---|
| 503 + `Retry-After` | `preempted` | The lease was preempted. Given for renewals, loads and inference made **under that lease**; carries `successor_request`. Mid-stream: an SSE error frame with the same code | Not a fault. Save, wait for the successor request |
| 503 + `Retry-After` | `priority_hold`, `model_busy` | As today | Wait and retry |
| 503 + `Retry-After` | `broker_not_ready` | Starting, or GPU reading is broken | Wait |
| 429 + `Retry-After` | `queue_limit` | Too many waiting requests for this tenant (default 20) | Wait |
| 409 | `lease_conflict`, `lease_vacating` ... | Unchanged. **Never sent to a caller that opted in** and whose request could be queued | As today |
| 409 | `would_hold_and_wait` | A holder tried to queue for more cards (§6) | Release first, or use an optional claim |
| 409 | `idempotency_in_progress` | Same key, first call still running | Retry shortly |
| 409 | `exact_load_unavailable` | An `exact` load cannot be done as asked | Report; nothing was loaded differently |
| 422 | `idempotency_mismatch` | Same key, different body | Bug in the client |
| 422 | `unsatisfiable` | This rig can never meet it (five cards, 40 GiB on one card) | Do not retry |
| 403 | `priority_not_allowed`, `permission_denied`, `not_your_lease` | `priority_not_allowed`: only for a guard on class 1 or 3 (a high priority is clamped, not refused) | Do not retry |
| 400 | `no_preempt_too_long` | Over 75 min, or no checkpoint since the last | Fix |

To connect an inference call to a preempted lease the server needs `X-SF-Lease` or the instance id (`<model>:<n>`). A call that names only the base model cannot be connected and is
answered as an ordinary call.

**Idempotency:** the key counts per API key and route for 24 h. The same key and body return the same request or lease. The client library always sends one.

### 2.11 Scheduler

Runs on StudioForge's event loop, on every change and every 5 s. The core is a pure function: `(state, clock) -> actions`.

```
if probe unhealthy or in restart settling: return
for r in queue sorted by rank:
    plan = cheapest placement that satisfies all required claims
           (free -> idle residents -> shrink -> preempt), checking devices, reservations, occupied cards, host memory
    if plan needs nothing:          grant -> PENDING_CLAIM (one atomic step in the LeaseBook)
    elif plan only waits on victims: send notices; reserve those cards for r -> PREPARING
    elif r is the head of its class or `reserved`: hold its future cards; note its earliest start
    # later requests may still start if they do not touch reserved cards,
    # or will end before that start by their own expected_duration_s (backfill). Class 1 ignores backfill limits.
```

- One plan at a time per card. A better request may take over a plan; the first one goes back to its old place.
- A four-card request is one claim with `count: 4` (or `devices: [0,1,2,3]`), and holds cards as they free up once it is at the head. So small jobs cannot starve it.
- The load gate is never held while waiting for a preemption.
- StudioForge's own loads (JIT, pin, restore) go through the same planner as tenant `studioforge`, with the request's class.
- When a class 1 chat request hits a card leased by a worse class, the preemption starts at once; the caller gets today's answer (507 `gpu_leased` or 503) with a short `Retry-After`, and chat-app's
  existing retry succeeds.

### 2.12 Rules for clients

1. Lease before you allocate. Ask for everything you need in one request.
2. State your honest class, `expected_duration_s` and `host_memory_gib`.
3. Renew on time and read `preemption` in every reply, even if you use events.
4. On a notice: stop taking work, save, free, release. Do not argue; you are already back in the queue.
5. `preempted` is not a failure. Do not count it as a failed attempt.
6. Set a checkpoint wherever stopping is cheap.
7. Never send `force`. It is accepted and ignored for `vt.2`; old clients keep today's effect.
8. Put no content in any field (§3.4).

---

## 3. Access, keys and privacy

### 3.1 How keys work today [R]

Keys look like `sf-<letter>-<43 characters>`, 256 bits; only the SHA-256 is stored (`authkeys.py`). Scopes are ordered `read < inference < models < admin`. The rule
per route is `required_scope()` in `api/auth.py`: every GET is `read` apart from keys, users, audit and doctor; taking, renewing and releasing leases is `inference` and limited to leases that key created;
any unknown write is `admin`. There is an admin audit log (`auditlog.py`, `GET /api/audit`). Keys can be created and revoked; there is **no way to change a key's scope**.

**Answer: the remote box's existing keys work as they are. None has to be replaced or re-scoped, and no key value has to travel.** The general key needs `inference` or better (read and own-tenant
actions), the admin key is `admin`. Package C adds the new own-tenant writes to the `inference` list and `/api/broker/v1/audit` to the admin-only reads. [I] That the remote box's general key is really `inference`: the remote box can check
with `sfctl`; the rig lead can see the scope in the panel.

New: a **policy row per key id**, no secret involved. **[B2]** Default priority and ceiling belong to the *tenant*; the key row says which tenants it may act as:

| Field | Meaning |
|---|---|
| `tenants` | Which tenants this key may act as, e.g. `[bench, bench-judge, doc-assistant, translator, embedder]`. `X-SF-Client` picks one; an unknown label gets the key's `default_tenant` |
| `priority_ceiling` | Optional extra cap for this key, whatever label it sends |
| `model_rules` | Ordered list `{models, tenant, default_priority, priority_ceiling}`. The first rule whose `models` pattern matches the model id of an inference or load call decides the tenant. Never used for lease requests, nor for calls made under a lease (those have the lease's class), so naming a model cannot raise a lease |
| `networks` | `loopback`, `tailnet`, `lan-tls` |

A label can therefore only choose among allowed tenants. It cannot raise anything.

**[B2] Both key set-ups are the same file, and changing over needs no client change:**

| | Key rows |
|---|---|
| Target: three keys | (a) benchmark engine and ops tools: `[bench, bench-judge]`, ceiling 2. (b) translation: `[translator]`, ceiling 3. (c) interactive callers: `[chat-fallback, doc-assistant, embedder]`, ceiling 1 |
| Until the owner has carried the new keys | The one general key: all of these tenants, default tenant `bench`, cap 2, and `model_rules` that map the model ids of chat fallback, doc-assistant and the embedder to their tenants (ceiling 1) |

### 3.2 What the general key reads: `GET /api/broker/v1/state`

The old `/api/status` document does **not** change. This is a separate, versioned one.

```json
{"schema": "studioforge.broker.state/v1", "generated_at": 1797950000, "mode": "enforce", "ready": true, "epoch": 41,
 "devices": [{"index": 1, "class_key": "sm_120-32g", "status": "leased", "total_gib": 32, "free_gib": 1.1,
              "lease_ids": ["ab12cd34ef56"], "unleased_gib": 0, "reserved_by_override": null}],
 "host_memory": {"commit_limit_gib": 150.8, "commit_free_gib": 77.4, "reserve_gib": 16, "level": "ok"},
 "leases": [{"id": "ab12cd34ef56", "tenant": "video-pipeline", "on_behalf_of": null, "priority": 2, "phase": "active", "protocol": "vt.2",
             "devices": [1, 2], "mode": "exclusive", "host_memory_gib": 50, "acquire_time": 1797940000, "expires_in_s": 71,
             "no_preempt_until": null, "preempt_mode": "requeue", "preemption": null, "mine": false}],
 "requests": [{"id": "rq_01JFQ8", "tenant": "bench", "priority": 3, "phase": "queued", "position": 1, "age_s": 5400, "aged": false,
               "claims": [{"count": 4, "mode": "exclusive"}], "estimated_wait_s": null, "blocked_by": [{"code": "held", "devices": [1, 2]}], "mine": true}],
 "tenants": [{"name": "bench", "default_priority": 3, "priority_ceiling": 2, "present": null, "healthy": true}],
 "residents": [{"tenant": "embedder", "priority": 3, "devices": [3], "idle_s": 410, "yields_in_s": 0}],
 "unleased": [{"device": 0, "gib": 4.2, "attributed": true}],
 "overrides": [{"id": "ov_3", "kind": "reserve_devices", "devices": [2, 3], "tenant": "image-frontend", "until": 1797980000}],
 "windows": [{"days": "daily", "from": "01:00", "to": "06:00", "tenant": "bench", "priority": 2}]}
```
**[B6]** `devices[].status` is one of `free`, `resident`, `leased`, `reserved`, `occupied`, `unknown`. `occupied` means *memory in use on this card that no lease explains*: it comes with
`"occupied": {"by": "outside_broker", "gib": 4.2, "attributed": true, "since": 1797949000}`, so a client can show that instead of a bare refusal. The broker grants nothing on
such a card (`blocked_by: occupied`), and nothing on an `unknown` one.

Admin callers also get `job_id` and `label` for every row, process names under `unleased`, and `set_by` on overrides. Supports `ETag` / `If-None-Match`.

### 3.3 Who may do what

| | General key | Admin key | Only a person at the panel (signed-in owner) |
|---|---|---|---|
| Read the state, queue, events | ✔ (others without labels) | ✔ all | ✔ |
| Lease, queue, renew, guard, yield | Own tenants, within ceilings | ✔ | ✔ |
| **Raise its own ceiling or tenant's priority** | **Never** | ✔ | ✔ |
| Tenant priority/ceiling, overrides, cancel any request, start a preemption, audit | ✖ 403 | ✔ | ✔ |
| Cut a load without notice and grace | ✖ | **✖** `owner_session_required` | ✔ with a confirmation |
| Delete models | ✖ | Only the existing model-delete calls | ✔ |
| Change keys | ✖ | As today; broker routes never do | ✔ |

Today's unload call with `force: true` can already cut a leased model that serves others [R] `TENANTS.md` "instances". Changing that is a change to a live endpoint, so it is question 5, not part of this design.

**`sfctl`** (`packages/studioforge-companion`):

| Verb | Key |
|---|---|
| `sfctl queue [--watch]`, `sfctl priorities`, `sfctl leases show <id>` | general |
| `sfctl queue cancel <id>` (own), `sfctl leases yield <id>`, `sfctl leases guard <id> --minutes 60` | general |
| `sfctl priorities set <tenant> --default 3 --ceiling 2` | admin |
| `sfctl override give 2,3 --to image-frontend --until 06:00` · `override list` · `override clear <id>` | admin |
| `sfctl preempt <lease-id>` · `sfctl broker audit` | admin |

`sfctl` reads its key from the environment or its config file, not the command line, in all examples and docs. All verbs take `--json`.

### 3.4 Privacy

- **The broker holds scheduling data only:** tenant, priority, resources, times, opaque ids. No prompts, file names, run titles, model outputs, images or audio.
- `job_id` is opaque (`^[A-Za-z0-9_-]{1,40}$`); video-pipeline sends a random id, not the run name. `label` is optional, at most 40 characters, and docs say: no content. Machine-readable `reason_code` replaces free
  text. A `reason` sent on a `vt.2` acquire is dropped. (Old leases show `reason` to every reader today; that stays for compatibility.)
- Other tenants are shown to a general key as tenant + priority + resources. The same filter applies to events.
- **Transport:** `/api/broker/v1/*` answers only loopback, tailnet (100.64.0.0/10) or TLS callers; anything else gets 403 `insecure_transport`. A credential in a query string is refused with 400 and its value is not logged.
- **Callbacks:** per-tenant allow-list, set by an admin, empty by default. Each URL must also pass the existing guard (loopback, tailnet, listed hosts; names never resolved [R] `netguard.py`). No other outbound calls, no telemetry.
- **Retention:** events 24 h (at most 10 000); ended leases 24 h; ended requests 7 days; daily totals per tenant (hours, preemptions, waits) 90 days; audit log as today, 10 MB × 5 files, plus a 180-day limit for `broker.*` entries.
- **The audit log** gets one line per policy change, override, manual preemption and cancelled request: actor (`key:<id>`), action, target, old and new value.

**Adding the remote box's remote key without its value ever travelling.** StudioForge stores only a hash, so the new machine can make its own key:

1. the remote box runs `sfctl keys new --scope inference --store <its secret store>`. It makes the token locally and prints only the SHA-256.
2. That hash may go in a message; a hash of 256 random bits cannot be used or reversed.
3. An admin registers it: `POST /api/keys {"name": "the remote box-priority", "scope": "inference", "key_hash": "<sha256>", "networks": ["tailnet"], "expires_in_days": 90}`.
4. the remote box checks it with `GET /api/broker/v1/state`.

`key_hash` is new (package C). Renewal is the same with overlap: register the new one, switch, revoke the old one. Until this exists, a private file drop remains the way. Keys go in the `Authorization` header only.

---

## 4. Bench constraints

| # | Constraint | How it is met |
|---|---|---|
| a | Preemption is not a fault | `phase: preempted`; 503 `preempted` + `Retry-After` under that lease; readable for 24 h (§2.6, §2.10) |
| b | Clean stop in 30-60 s; guard of 60-75 min, class 2 only | Declared grace 60 s; `no_preempt_for_s` up to 4500 s, class 2 only, checkpoint between guards (§2.3) |
| c | Exclusive cards; four cards in one grant | `mode: exclusive` also blocks free memory; one atomic grant, cards collected at the head of the queue (§2.11) |
| d | Exact loads | `"exact": true` on the lease: always its own instance (exists today: D91), never reuse, never step down, `exact_load_unavailable` instead. The rebalancer and automatic run fixes stay off for it |
| e | No starvation; "ceiling 12 h per model" | Aging at 4 h, reservation at 12 h, owner windows; class 3 term 12 h. "12 h per model" is the longest hold for one model's whole run; it is also used as the longest wait before a reservation. Aging caps at class 2 (**[B1]**, confirmed) |
| f | Idle residents are not holders | Yield after idle, any class, then restored (§2.5). `force` no longer needed |
| | Card pinning (speech GPU 3, translator `[2]`, 5090 pair) | `devices` is strict (§2.5) |
| | Models by id stay loadable and are never deleted; saved settings untouched | Broker has no delete; its rules are in its own tables |
| | Hand-lending; a lent pair never goes back to the bench | `reserve_devices` (§2.8). Until `free-rig` also sets one, its paused lanes ask for nothing, and the broker never starts bench work itself |
| | "0 B on every GPU" = start nothing | `probe_unhealthy`: no grants (§2.7) |
| | Engine install/activate endpoints | Not touched |
| | Old clients: same 409, `priority_hold`, bodies; `force` accepted | Opt-in by header or field; frozen by recorded-answer tests (§7) |
| | `/health` `build`, status document unchanged | New document instead (§3.2) |
| | Plain OpenAI callers need no change | Class by key and tenant on the server. Embedding calls carry no priority today [R] `openai_routes.py`; the tenant's default applies |
| | Ceilings; owner outranks all | §2.2, §3.1 |
| | Never cut a bench load mid-run (existing rule) | Old lanes are `ask` = never cut. A `vt.2` lane accepts notice + grace by opting in; its guard covers grading |

**Starting policy** (owner can change; `ceiling` = best class it can reach):

| Tenant | Default | Ceiling | Note |
|---|---|---|---|
| chat-app | 1 for turns, 3 for schedulers | 1 | Presence rule for images |
| voice-server | 1 while a session is open, else 3 | 1 | GPU 3 first |
| video-pipeline | 2 | 1 | Class 1 only from the slider or an edit made by hand. The broker cannot check that: video-pipeline is trusted to send 1 only then |
| image-frontend | 3 | 1 | Also bound by `on_behalf_of` |
| bench, bench-judge | 3 | 2 | A run someone asked for sends 2. Night window (§2.2) |
| translator | 3 | 3 | Alternates with the lanes in the window |
| chat-fallback, doc-assistant, embedder | 1, 2, 3 | 1 | **[B2]** Interactive callers on demand. The defaults are my proposal; the remote box gave only the ceiling |
| anything unknown | 3 | 3 | |

---

## 5. Changes per service

Sizes: S = up to a day of agent work, M = a few packages of edits with tests, L = a new subsystem.

### 5.1 StudioForge (L)

| Files | Change |
|---|---|
| **new** `src/studioforge/broker/{model,scheduler,policy,hostmem,occupancy,events,service,store}.py` | Pure core plus thin I/O around it |
| **new** `migrations/030_broker.sql` | `broker_requests`, `broker_tenants`, `broker_overrides`, `broker_events`, `broker_key_policy`; new nullable columns on `gpu_leases` (`protocol`, `grace_s`, `no_preempt_until`, `job_id`, `claims_json`, `ended_at`, `phase`) and `api_keys` (`networks`) |
| **new** `api/broker_routes.py` | §2.8 |
| `core/leases.py`, `types.py` | New fields, shrink, ended-lease records |
| `core/manager.py` | `grant_lease` asks the broker first when opted in; preempt end; restore after lease eviction; idle-yield; its own loads as a tenant |
| `api/mgmt_routes.py`, `api/auth.py`, `api/openai_routes.py`, `error_catalog.py`, `core/capabilities.py` | Opt-in on `POST /api/leases`, `GET` by id, longer `PATCH`; scopes; `preempted` answers; feature flags `broker_v1`, `lease_queue`, `lease_preempt` |
| `config.py` | `broker.mode: off | observe | enforce` (default `off`), limits from §2 |
| `gui/tabs/` new "GPU queue" card | Who holds what, queue, overrides, alerts, history |
| `packages/studioforge-companion` | `sfctl` verbs |

Tests: unit tests of the core with a fake clock, the simulator (§7.2), all existing lease tests unchanged (`test_lease_vacate.py`, `test_leases.py`, `test_lease_persistence.py` and others), recorded old answers.

### 5.2 Client library (M): `packages/studioforge-tenant`

Same package, new minor version; `vt.1` functions stay. Adds a synchronous client next to the async one (video-pipeline uses threads), and:

```python
with BrokerSession("http://127.0.0.1:1234", tenant="video-pipeline", key=key) as s:
    req = s.request(claims=[...], priority=2, host_memory_gib=50, grace_s=90)
    lease = req.wait(cancel=ev, on_update=show_position)      # Granted | Cancelled | Expired | BrokerDown
    lease.on_preempt(lambda notice: ...)                      # from renewal, SSE or webhook, once per notice
    lease.guard(minutes=60); lease.checkpoint(); lease.shrink([1]); lease.release(requeue=True)
```
It renews in its own thread, sends idempotency keys, and works against a `vt.1` server by falling back to acquire and re-ask (feature check on `/api/capabilities`). It ships a **fake broker** (`studioforge_tenant.testing`) that every
other package tests against.

### 5.3 A long-running pipeline (M)

One session for the server; a run becomes the claims `render` (required) and `helper` (optional). A slider per run: *Now (1), Normal (2), Background (3)*. On a notice: lanes on the named cards stop taking
items; an item in flight finishes if it fits the grace, else it goes back without using up an attempt; the card is freed and released; the run shows its place in the queue and goes on when granted.

### 5.4 An image front end (M)

The lease's class follows its best unfinished job. On a notice, jobs that have not started go back to its own queue; a render that cannot finish is cancelled and queued again once. The renderer's pid goes into `usage`.

### 5.5 A voice server (S)

Class 1 while a session is open, 3 otherwise; a time limit of 90 s instead of none; queue for the preferred card while a fallback serves.

### 5.6 A chat app (S)

Request classes were already right. Adds the presence report and reads `preempted` like any other wait.

### 5.7 Remote callers

Nothing is required. When ready: the lending script also sets a reservation, the bench engine opts in and reads `preemption` in its renewals.

---

## 6. Failure modes

| Failure | What happens |
|---|---|
| **Broker (StudioForge) down** | Work in progress goes on: nobody else can be granted those cards. New GPU work waits. Exception, class 1 only: voice-server's existing rule, start without a lease on a card that is clearly free and has no `llama-server` [R] S16. image-frontend's "always go ahead" becomes this rule in `queue` mode |
| **StudioForge restarts** | Leases, queue, overrides come back from SQLite. For 120 s nothing is preempted, and restored cards are granted to others only once their holder has renewed or its TTL has passed. `epoch` goes up; clients read the state again |
| **Tenant dies** | On the rig: pid gone and memory free → released within about 10 s. Elsewhere: TTL |
| **Tenant ignores a notice** | StudioForge models: stopped at the deadline. Outside program: lease ends as `preempted`, but the card stays `occupied` until its memory is really free. **It is not given away and nothing is killed.** The waiting request is planned onto other cards; the panel shows an alert; the tenant gets no new grants until it is clear |
| **Notice does not arrive** | It is in every renewal reply. If renewals stop too, the TTL ends the lease |
| **Clock changes, PC sleeps** | Durations use a monotonic clock; if the 5 s tick comes more than 60 s late, all TTLs are extended by the gap |
| **Thrash** | `min_runtime_s`; residents' minimum stay; a displaced resident does not return to that card for 180 s; the same tenant is preempted at most 3 times an hour by class 2 (class 1 is exempt) |
| **Deadlock** (A has card 0 and wants 1, B the reverse) | Cannot form: all required claims come in one atomic grant, and a holder may not queue for required cards while holding (409 `would_hold_and_wait`). Optional claims never block anyone and never reserve cards |
| **Starvation** | Aging, reservation at 12 h, terms, backfill limits. Steady class 1 use can still delay class 3; that is intended and shown |
| **Model load crashes** | The lease stays; the holder gets the load error. Two failures in a row for the same exact load → no more automatic tries from the queue, `load_failed`. A failed four-card grant is rolled back as today |
| **GPU reading wrong or missing** | No grants (§2.7). If only PDH fails, use card totals and treat unexplained memory as occupied |
| **Commit memory runs out** | §2.5 levels. The broker prevents most cases; it cannot stop a program that grows far past what it declared |
| **Database cannot be written** | Memory stays the truth, as for leases today; new queue entries get 503 so nobody relies on a place that a restart would lose |
| **Too many requests** | 20 waiting per tenant, 200 in total, 32 event streams, existing per-key rate limits |

---

## 7. Work packages, testing, rollout

### 7.1 Packages

A: contract and client. B: core and simulator. C: integration into the live server, command line and panel. Then one package per tenant.

### 7.2 Testing without the live rig

1. **Simulator** (B). Replays a trace against the core with a fake clock: hours in seconds. Traces come from StudioForge's own log lines (`gpu lease acquired`, `gpu lease released`, `gpu lease vacate requested`), reduced to tenant, cards and times. Plus random traces from fixed seeds. After every step it checks:
   - no card with two exclusive holders; no grant onto an occupied card or an override's card;
   - no preemption by an equal or worse class; none inside a guard; none before the grace ended;
   - no lease with only part of its required claims; queue rank respected;
   - class 3 waits under 12 h plus one term when class 1 leaves room; host-memory reserve kept by declared use.
   It prints wait times per class, preemptions per hour and card use, so settings can be compared.
2. **Old-client freeze** (C). Record today's answers from the starting commit on 1299 for the calls every old client makes (acquire, conflict, vacating, busy, `force`, renew, touch, release, `priority_hold`, status, health). The new build must give the same with `mode: off` and `enforce`.
3. **Whole system on fakes.** Broker on 1299 with four fake cards and D, E, F and G on their ports: slider to 1 bumps a fake bench; the embedder yields and returns; one tenant is killed; the broker is restarted; one tenant ignores its notice.
4. **On the real rig, with the owner's OK, idle hours:** observe mode, then one hour of real use per step.

### 7.3 Rollout

`off`, then `observe` (records what it would do), then `enforce`; tenants opt in one at a time. Each step backs out by its own setting.

## 8. Standards and licences

### 8.1 What comes from where

Checked at the source on 2026-12-22 unless marked *(k)* = from general knowledge.

| Source | Adopted | Not adopted |
|---|---|---|
| [Kubernetes priority](https://kubernetes.io/docs/concepts/scheduling-eviction/pod-priority-preemption/) | Named priority classes; clean stop with `termination_grace_period_seconds`; Lease field names (already in StudioForge); disruption budget idea → guard *(k)* | Large integer priorities: 1/2/3 is on the wire and is what the owner uses |
| [Kueue](https://kueue.sigs.k8s.io/docs/concepts/cluster_queue/) | Queue in front of admission; a blocked big job need not block small ones (BestEffortFIFO) | Quotas and borrowing: one owner, four cards |
| [Slurm preemption](https://slurm.schedmd.com/preempt.html), [priority](https://slurm.schedmd.com/priority_multifactor.html) | REQUEUE; GraceTime; PreemptExemptTime → `min_runtime_s`; age raises queue priority up to a cap; reservations and backfill *(k)* | SUSPEND: a suspended job keeps its VRAM |
| [HTCondor](https://htcondor.readthedocs.io/en/latest/admin-manual/cm-configuration.html) | Do not preempt what has just started; both sides' conditions must match | Expression language |
| [Nomad](https://developer.hashicorp.com/nomad/docs/concepts/scheduling/preemption) | Victims from the lowest priority up, by closest fit; a gap to prevent chains of preemptions (here: strictly better class) | |
| [KAI Scheduler](https://github.com/NVIDIA/KAI-Scheduler) | All-or-nothing groups; guaranteed minimum runtime; GPU sharing as an option | Fair-share between teams |
| [Ray placement groups](https://docs.ray.io/en/latest/ray-core/scheduling/placement-group.html) | Atomic group of claims, stays pending as a whole | |
| RFC 9110, RFC 7240 *(k)* | 202, 429/503 + `Retry-After`; `Prefer: respond-async` as the opt-in | |
| [AIP-151](https://google.aip.dev/151) | `name`, `done`, `metadata`, `response`, `error` | gRPC types |
| [CloudEvents](https://github.com/cloudevents/spec/blob/main/cloudevents/spec.md) | Event envelope; nothing sensitive in its attributes | |
| [Standard Webhooks](https://github.com/standard-webhooks/standard-webhooks/blob/main/spec/standard-webhooks.md) | Headers, `whsec_`, signature `v1`, 410 rule | Retries over days: a notice is useless after its deadline |
| [Idempotency-Key](https://datatracker.ietf.org/doc/draft-ietf-httpapi-idempotency-key-header/) | Header and 409/422 use. Still an Internet-Draft (-09), not an RFC | |
| RFC 9457 *(k)*, OpenAPI 3.1 *(k)*, SSE (WHATWG HTML) *(k)* | Errors, description, stream | |

### 8.2 Licences

New code, client and contract: MIT-0. Ideas only from the projects above; no source of theirs was used, so no notices are needed. No new dependency.

---

## 9. Decisions

**By the owner, 2026-12-22**

| | Decision | Built as |
|---|---|---|
| J1 | A chat model is not evicted for being briefly idle: 30 idle minutes, set per tenant | `idle_evict_after` (1800 s for `role: interactive_chat`), by timer. Before that, only a strictly better class can move it |
| J2 | An idle chat model still counts as class 1 until its timer ends, unless the policy says otherwise | `idle_priority`, unset |
| J3 | The broker may force an unload itself when a better class needs the card, after notice and grace. Equal or better is never forced | `preempt_mode` `requeue` and `unload`; models without a lease get a notice, a grace and then the unload. Each one is in the audit log |
| J4 | The guard, and the rule that benchmarks cannot be cut until their client opts in, stay | `no_preempt_for_s`; `role: benchmark` means `preemption: opt_in` |

**By the lead of the benchmark lanes, 2026-12-22**

| | Decision | Built as |
|---|---|---|
| B1 | "12 h per model" is the longest hold for one model's whole run. Also the longest wait before a reservation; aging never passes class 1 | `term_class3_s`, `reserved_after_s` |
| B2 | Default class and ceiling belong to the tenant, not the key. One key per group of callers later; one shared key with model rules until then | `policy.keys[].model_rules` |
| B3 | Lending cards sets a reservation first; ending it clears exactly that one; lending works without the broker | `reserve_devices`, `origin`, `not_your_override` |
| B4 | Notices are additional fields; no lane is cut until its client opts in | `client_capabilities: ["preempt_notice"]` |
| B5 | The night window is a guaranteed minimum, not the only time; the translator alternates with the small-model lane; a person's benchmark runs at any hour | `policy.windows`, turns |
| B6 | "Memory in use that no lease explains" is a state of its own; nothing is granted there | `devices[].status: occupied` |

**Learned while building**

- A cut job's successor must not outrank the request it was cut for: its aging starts anew.
- A turn counts only on the card it is due on, and must be protected for `turn_s`, or the window takes the card back at once.
- Releasing during a notice is the notice's normal end, so the server queues the successor by itself.
- Disk space and commit memory ran out on the reference machine in one evening; both are shown in the state document.

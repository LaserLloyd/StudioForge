# Migrating to the 2.4 API names

StudioForge 2.4 gives several of its own surfaces a standard spelling: the llama-server router
vocabulary for loading and unloading (D90), the Kubernetes Lease names for leases (D87) and RFC 9457
problem documents for management errors (D90). The old spellings **keep working**. A response from one
of them is marked, and this page says what replaces each one.

One behaviour also changed without a new name: **releasing or expiring a lease now unloads the idle
models it names** ([below](#lease-ownership-release-and-expiry-unload)).

## What a client sees

A response from a deprecated route carries two headers
(`src/studioforge/api/identity.py`, `src/studioforge/core/leases.py`):

```
Deprecation: @1794182400
Link: <docs/MIGRATION.md>; rel="deprecation"
```

`@1794182400` is the RFC 9745 structured-field date for 2026-11-09T00:00:00Z, the release that
introduced the standard spellings. The value is the same on every deprecated surface.

**No removal date is set.** No `Sunset` header is sent on any route. A removal date will be set per
surface, and that surface will start sending `Sunset` with it. Until then every old form below
behaves as it did in 2.3.

The two headers appear on:

- every response (success or error) from the routes in the table below;
- error responses from a management route (`/api/*` other than `/api/v0/*` and `/api/v1/*`, and the
  router `/models`, `/models/*`) that come back in the legacy `{"error": {...}}` envelope
  ([Error bodies](#error-bodies-legacy-envelope-to-applicationproblemjson)).

They never appear on `/v1/*`, the llama-server native routes or a canonical route's success.

| Deprecated | Replacement |
| --- | --- |
| `POST /api/models/{id}/load` | `POST /models/load` (explicit load) |
| `POST /api/models/{id}/load-recommended` | `POST /models/load` with `context_length` alone (strict walk) |
| `POST /api/models/{id}/unload` | `POST /models/unload` |
| `GET /api/models/{id}/plan` | `POST /models/load?dryRun=true` (explicit load) |
| `GET /api/models/{id}/plan-recommended` | `POST /models/load?dryRun=true` with `context_length` alone |
| `POST /api/v1/models/load` | `POST /models/load` |
| `POST /api/v1/models/unload` | `POST /models/unload` |
| `POST /api/leases/{id}/touch` | `PATCH /api/leases/{id}` with `{"renew_time": ...}` |
| lease record fields `holder`, `idle_ttl_s`, `created_at`, `last_activity_at`, `lease_id`, `expires_in_s` | `holder_identity`, `lease_duration_seconds`, `acquire_time`, `renew_time`, `id`, `expires_at` |
| the legacy `{"error": {...}}` body on management routes | `Accept: application/problem+json` |

Everything else under `/api/models/{id}/...` (`settings`, `options`, `profiles`, `pin`, `test`,
`benchmark`, `introspect`, ...) and `POST /api/models/unload-all` is **not** deprecated.

## Loading and unloading: the llama-server router routes

`POST /models/load` takes the model in the body (`{"model": "<id>"}`) and picks one of two decisions
from what else the body carries (`ModelManager.load_route_for`, `src/studioforge/core/manager.py`):

- **explicit load** (the old `/load`): the body names `devices`, `parallel`, `kv_cache_type`,
  `kv_cache_type_v` or `force: true`, **or names no `context_length`**. `context_length` is then the
  old `ctx_size` (`ctx_size` is also accepted).
- **strict walk** (the old `/load-recommended`): the body names `context_length` and none of the
  fields above. `min_slots`, `max_slots`, `kv_unified`, `kv_min`, `prefer_mode` and `persist` belong
  to this mode only. Combining them with the explicit fields is a `400 invalid_request`.

`allowed_devices`, `priority` and `lease_id` (body or `?lease_id=`) work in both modes. Unknown body
keys are ignored, as llama-server ignores them. A real load answers with the same instance object
the old route returned, with `"success": true` added in front.

### `POST /api/models/{id}/load` → `POST /models/load`

```http
POST /api/models/Example-8B-Q4_K_M/load
{"ctx_size": 32768, "parallel": 2, "devices": [0]}
```

```http
POST /models/load
{"model": "Example-8B-Q4_K_M", "context_length": 32768, "parallel": 2, "devices": [0]}
```

One case has no one-to-one twin: an old explicit load that named **only** `ctx_size` (no devices,
slots, KV type or force). On `/models/load`, `context_length` alone selects the strict walk, which
gives exactly that context per slot or a structured refusal, instead of the explicit load's plan.
To keep the explicit load, also name `parallel` (or `devices`, or a KV type).

### `POST /api/models/{id}/load-recommended` → `POST /models/load`

```http
POST /api/models/Example-8B-Q4_K_M/load-recommended
{"ctx_size": 65536, "max_slots": 4, "kv_min": "q8_0"}
```

```http
POST /models/load
{"model": "Example-8B-Q4_K_M", "context_length": 65536, "max_slots": 4, "kv_min": "q8_0"}
```

`prefer_mode` takes one mode name, as before.

### `GET /api/models/{id}/plan` and `/plan-recommended` → `POST /models/load?dryRun=true`

The dry run is the same decision as the real load, nothing started (`load_dry_run`). It answers with
the plan body plus `dry_run: true` and `dry_run_of` (`load` or `load_recommended`). Query parameters
become JSON body fields; a repeated `devices=0&devices=1` becomes `"devices": [0, 1]`.

```http
GET /api/models/Example-8B-Q4_K_M/plan?ctx_size=32768&parallel=2&devices=0
GET /api/models/Example-8B-Q4_K_M/plan-recommended?ctx_size=65536&max_slots=4
```

```http
POST /models/load?dryRun=true
{"model": "Example-8B-Q4_K_M", "context_length": 32768, "parallel": 2, "devices": [0]}

POST /models/load?dryRun=true
{"model": "Example-8B-Q4_K_M", "context_length": 65536, "max_slots": 4}
```

The `ctx_size`-only caveat above applies to `plan` too.

### `POST /api/models/{id}/unload` → `POST /models/unload`

```http
POST /api/models/Example-8B-Q4_K_M/unload
{"force": true}
```

```http
POST /models/unload
{"model": "Example-8B-Q4_K_M", "force": true}
```

The reply changes shape: `{"model_id", "unloaded", "unloaded_id"}` becomes
`{"success": true, "model": <the instance taken down>, "unloaded": bool}`. A model that was not
loaded is `success: true, unloaded: false`. Lease rules are identical: both routes go through the
same `unload_for_request` (`src/studioforge/api/mgmt_routes.py`).

### `POST /api/v1/models/load` and `/unload` → `POST /models/load` and `/unload`

```http
POST /api/v1/models/load
{"model": "Example-8B-Q4_K_M", "context_length": 32768, "parallel": 2}

POST /api/v1/models/unload
{"instance_id": "Example-8B-Q4_K_M"}
```

```http
POST /models/load
{"model": "Example-8B-Q4_K_M", "context_length": 32768, "parallel": 2}

POST /models/unload
{"model": "Example-8B-Q4_K_M"}
```

The LM Studio route's load is always the explicit one, so name `parallel` (as above) to keep that
on `/models/load`. Its extras have no twin on `/models/load`: the load-time `ttl` (a per-request
`ttl` on `/v1/chat/completions` and `/v1/completions` still works), `echo_load_config`, and the
`ignored` list for `eval_batch_size`, `flash_attention` and `num_experts`.

## Leases

### `POST /api/leases/{id}/touch` → `PATCH /api/leases/{id}`

```http
POST /api/leases/3f9c2a7b1d04/touch
```

```http
PATCH /api/leases/3f9c2a7b1d04
{"renew_time": "2026-12-01T12:00:00Z"}
```

`renew_time` is the only field the PATCH accepts (any other key is a `400` naming it). Its value is
not used: the server stamps its own clock, so a holder's clock can neither shorten nor stretch the
lease. Both routes need the same scope (`inference`) and the same ownership (an `inference` key
renews only its own lease), and both answer the lease record, or `404 lease_not_found` when the
lease is gone. Only the touch carries the deprecation headers.

The MCP tool `renew_lease` is the canonical name; `touch_lease` does the same thing.

A client that must also talk to servers older than 2.4 can send the PATCH and fall back to the touch
when it gets `405`: before 2.4 the lease path answered `DELETE` only. The tenant SDK
(`packages/studioforge-tenant`) does this.

### Lease record field names

Every lease record (`POST /api/leases`, `GET /api/leases`, the PATCH and touch replies, the
`released` record of a release) carries both spellings with the same value
(`lease_view`, `LEASE_FIELD_ALIASES` in `src/studioforge/core/leases.py`). `GET /api/leases` and the
grant list the old names in `deprecated_fields`.

| Deprecated | Canonical | Note |
| --- | --- | --- |
| `holder` | `holder_identity` | |
| `idle_ttl_s` | `lease_duration_seconds` | |
| `created_at` | `acquire_time` | Unix epoch seconds, as before |
| `last_activity_at` | `renew_time` | Unix epoch seconds |
| `lease_id` | `id` | |
| `expires_in_s` | `expires_at` | **different unit**: `expires_in_s` is seconds left, `expires_at` the Unix time it lapses (`renew_time + lease_duration_seconds`) |

New with no old twin: `lease_transitions` (always `0`, a lease never changes holder) and
`allocation.devices[{index, uuid}]`.

These fields are deprecated in the body only; the routes that carry them are not, so they send no
`Deprecation` header for them.

## Error bodies: legacy envelope to `application/problem+json`

A management route answers an error as an RFC 9457 problem document when the request sends
`Accept: application/problem+json` (a `q=0` weight does not count). Without it, the body is the
legacy `{"error": {...}}` envelope as before, plus the deprecation headers
(`src/studioforge/api/problem.py`).

```http
POST /models/load
Accept: application/problem+json
{"model": "no-such-model"}
```

```json
{"type": "urn:studioforge:error:model_not_found", "title": "Model not found", "status": 404,
 "detail": "The model 'no-such-model' does not exist. ...",
 "instance": "urn:studioforge:request:<request id>", "code": "model_not_found",
 "fix": "...", "docs": "errors/model_not_found", "param": "model",
 "error": {"message": "...", "type": "invalid_request_error", "code": "model_not_found", "...": "..."}}
```

Without the `Accept` header the same request answers `404` with only the `error` object and the
`Deprecation` / `Link` pair.

The problem document embeds the whole legacy `error` object, so a client that still reads
`error.code` keeps working after it opts in. `/v1/*`, `/api/v0/*`, `/api/v1/*` and the llama-server
native routes never negotiate: they keep the error shapes their clients parse.

## Lease ownership: release and expiry unload

This is a behaviour change, not a rename (D87, D91).

**Before 2.4:** releasing a lease (`DELETE /api/leases/{id}`) or letting it expire left its models
resident. The next tenant on those cards had to evict them.

**From 2.4:** the models a lease names (the ones it was taken for, a resident copy the grant
adopted, a model a `lease_id` load bound to it) are unloaded when the lease is released or expires
(`release_and_unload`, `_unload_lease_models` in `src/studioforge/core/manager.py`). A model is
**kept** and listed with its reason when it is:

| `reason` | When |
| --- | --- |
| `not_requested` | the release said `?unload=false` |
| `elsewhere` | it is resident off the lease's cards |
| `leased` | another standing lease names it |
| `pinned` | it is pinned (`ttl` 0) |
| `busy` | it is serving a request or still loading; its idle TTL takes it down later |

To keep the old behaviour on a release:

```http
DELETE /api/leases/3f9c2a7b1d04?unload=false
```

The MCP `release_gpus` tool takes the same switch (`unload`, default `true`). The release reply is
now `{"released": {...}, "unloaded": [...], "kept": [{model_id, reason, detail}],
"instances_ended": [...]}`.

Expiry has no switch: an expired lease's idle models go down the same way. The one exception is the
server's own in-process benchmark (holder family `benchmark`), whose runs put back what they found.

Two related changes:

- **A lease's own instances always end with it** (D91), `?unload=false` or not, busy or not. A
  request in flight on one ends with `410 instance_released`; a later request naming its id is
  `404 instance_not_found`. They are listed in `instances_ended`.
- **A second holder never replaces the first** (D91). A lease, or a `lease_id` load, that names a
  model another holder holds now gets its own copy `<model>:<n>` instead of taking the first
  holder's instance (before, a bound load was `409 lease_conflict`). Use the id the reply names in
  `model` on later requests. See [TENANTS.md](TENANTS.md) and [MULTI-INSTANCE.md](MULTI-INSTANCE.md).

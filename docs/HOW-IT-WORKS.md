# How StudioForge works

Moved from the README: the components, the path of a request, placement, GPU leases, priority tiers and tenants. For the component list and watchdog states see [ARCHITECTURE.md](ARCHITECTURE.md).

## Architecture

One gateway process serves four surfaces and starts one `llama-server` per loaded model on an internal port. A separate watchdog process shares no code path with the gateway, so it can still diagnose and restart it when the gateway is wedged.

```mermaid
flowchart LR
  subgraph clients["Clients"]
    sdk["OpenAI / Anthropic SDKs"]
    agent["Agent (sfctl mcp)"]
    browser["Browser"]
  end
  subgraph host["Host machine"]
    subgraph gw["Gateway :1234"]
      api["/v1 and /api"]
      mcp["/mcp (31 tools)"]
      core["Registry, planner,<br/>supervisor, leases"]
    end
    panel["Panel :8080"]
    wd["Watchdog :1235<br/>(10 tools)"]
    llama["llama-server children<br/>:18100-18200"]
    lib[("GGUF library")]
  end
  sdk --> api
  agent --> mcp
  agent --> wd
  browser --> panel
  panel --> core
  api --> core
  mcp --> core
  core --> llama
  llama --> lib
  wd -. "probe, restart, kill" .-> gw
  wd -. "kill" .-> llama
```

The gateway holds the registry (SQLite), the VRAM planner, the supervisor and the lease book. A crashed model takes down one `llama-server`, not the gateway. The tray (Windows) restarts the server on a crash. Components, the watchdog's four health states and the version scheme are in [`docs/ARCHITECTURE.md`](ARCHITECTURE.md).

## A request, step by step

This is what happens to `POST /v1/chat/completions`.

```mermaid
flowchart TD
  req["Client request"] --> auth{"Credential<br/>and scope OK?"}
  auth -- "no" --> e401["401 or 403"]
  auth -- "yes" --> resolve["Resolve the model name<br/>(id, local-model, loaded)"]
  resolve --> found{"Model in<br/>registry?"}
  found -- "no" --> e404["404 with the known ids"]
  found -- "yes" --> hold{"Better-tier load<br/>in flight?"}
  hold -- "yes, and this tier is worse" --> e503["503 priority_hold<br/>+ Retry-After"]
  hold -- "no" --> ready{"Resident and ready?"}
  ready -- "yes" --> proxy["Proxy to llama-server,<br/>stream the reply back"]
  ready -- "no" --> lock["Wait on the per-model lock,<br/>then the load gate"]
  lock --> plan["Planner chooses the placement"]
  plan --> fits{"Fits?"}
  fits -- "no" --> e507["507 insufficient_vram<br/>or gpu_leased"]
  fits -- "yes" --> spawn["Evict idle models if needed,<br/>start llama-server, wait for health"]
  spawn --> proxy
```

A burst of requests for a cold model starts exactly one `llama-server`; the rest wait on the same
lock and are served once it is up. The model name can also be `local-model` (or `default`, `auto`,
`current`), which means `models.default_model`, or `loaded`, which means the largest resident model
that can serve this kind of request. A request body may carry `priority` (1, 2 or 3) and `ttl`
(idle seconds); [`docs/API.md`](API.md) has the contract.

## Loading and placement

The planner decides whether a model fits and where. It never decides to use the CPU. Every load
records predicted against actual VRAM, and the next plan of the same shape is sized from what was
measured.

```mermaid
flowchart TD
  ask["Load request:<br/>model, context, tier"] --> gate["One load at a time,<br/>best tier first"]
  gate --> modes["Try each hardware mode<br/>(for example two big cards,<br/>then all cards)"]
  modes --> kv["KV cache ladder:<br/>f16, then q8_0 K and V,<br/>then q8_0 K with q4_0 V"]
  kv --> fit{"Fits in free VRAM<br/>now?"}
  fit -- "yes" --> go["Start llama-server<br/>on those cards"]
  fit -- "no, more modes left" --> modes
  fit -- "no mode fits" --> evict{"Idle models of the same<br/>or a worse tier to evict?"}
  evict -- "yes" --> modes
  evict -- "no" --> refuse["507 with the largest context<br/>that would work, per mode"]
```

Two ways to ask:

- **Plain load** (`studioforge load`, `POST /models/load`) walks the context down a ladder
  (262144, 131072, 98304, 65536, and so on down to 512) until the model fits.
- **Load at a context** (`sfctl models load-recommended`, MCP `load_recommended`, or
  `POST /models/load` naming only `context_length`) is strict. The context you name is the request:
  you get exactly that window per slot or a refusal that says what would fit instead. Agents use
  this when a transcript needs a specific window.

To see a plan without loading anything, use `sfctl models plan <model>`, the drawer in the panel, or
`POST /models/load?dryRun=true` with the same body as the load.
`sfctl models options <model>` prints the best context and slot count per hardware mode.

## GPU leases

A lease is an exclusive claim on whole CUDA devices. While it stands, the planner treats those cards
as absent: a JIT load goes elsewhere, or is refused with `507 gpu_leased` naming the lease. This is
how an image server or a speech server keeps its card.

```mermaid
flowchart TD
  acq["POST /api/leases<br/>devices, holder, priority"] --> taken{"A card already<br/>leased?"}
  taken -- "yes, holder gave a<br/>vacate_url and this tier is better" --> vac["Ask the holder to leave<br/>409 lease_vacating, retry in 15 s"]
  taken -- "yes, otherwise" --> c409["409 lease_conflict"]
  taken -- "no" --> loading{"A model load<br/>in flight?"}
  loading -- "yes" --> b503["503 busy, retry"]
  loading -- "no" --> res{"Residents on<br/>those cards?"}
  res -- "one is serving a request" --> b2["503 model_busy"]
  res -- "pinned, or a better tier" --> refused["Refused unless force"]
  res -- "idle, same or worse tier" --> grant["Unload them,<br/>grant the lease"]
```

Once granted, a lease lives until it is released or goes idle:

```mermaid
stateDiagram-v2
  [*] --> active: acquire
  active --> active: renew
  active --> idle: quiet for half the TTL (at most 5 min)
  idle --> active: renew
  idle --> expiring: last quarter of the TTL (at most 5 min)
  expiring --> active: renew
  expiring --> [*]: idle sweep releases it
  active --> vacating: better tier asks, holder has a vacate_url
  vacating --> [*]: holder releases
  vacating --> active: window lapses (180 s)
  active --> [*]: DELETE /api/leases/id
```

- The idle TTL defaults to 3600 s (`null` means until released). A holder must renew a long job
  (`PATCH /api/leases/{id}`) because StudioForge cannot see what the holder is doing.
- Releasing or expiring a lease unloads the idle models it names. Release with
  `DELETE /api/leases/{id}?unload=false` to keep them loaded.
- If a lease names a model another holder already holds, it gets its own copy on its own cards
  instead of taking theirs ([`docs/MULTI-INSTANCE.md`](MULTI-INSTANCE.md)).
- A lease is never taken away. A better tier can only ask the holder to leave, once, and the holder
  has `leases.vacate_timeout_s` (180 s) to release.
- Leases survive a StudioForge restart with their clocks, so a holder that did everything right keeps
  its card.

## Priority tiers

Every load carries a tier, saved per model in `settings.priority` so it survives a restart. The default
is background.

| Tier | Meant for | Idle timer | May evict, idle only |
| --- | --- | --- | --- |
| 1 | The model a person is chatting with | 900 s | idle models of tier 1, 2 or 3 |
| 2 | A model an agent was sent off to use | 900 s | idle models of tier 2 or 3 |
| 3 | Background work, and any load that did not say | 600 s | idle models of tier 3 |

```mermaid
flowchart TD
  load["Load at tier T"] --> queue["Waits in the load queue:<br/>lowest tier number first,<br/>arrival order within a tier"]
  load --> hold["While T is 1 or 2 and loading:<br/>new requests and loads for<br/>worse tiers get 503 priority_hold"]
  queue --> victims["Eviction candidates:<br/>unpinned, ready, idle,<br/>tier T or worse"]
  victims --> order["Worst tier first,<br/>least recently used within it"]
  order --> never["Never touched:<br/>busy or loading models,<br/>pinned models, leased cards"]
```

A tier 1 or 2 load also plans as if every idle model of a strictly worse tier were already gone, so it
gets the placement an empty box would give it; those models are moved off its cards and reload
afterwards where they fit. An equal-tier model is evicted only when the fit demands it.

A `priority_hold` and a lease `409` mean different things. `503 priority_hold` (with `Retry-After`)
means wait for a load to finish and retry. A `409 lease_conflict` against a standing lease is
terminal for that request: the card is not coming back soon. The idle timers are
`models.ttl_by_priority`; a pin or a per-model `ttl_s` outranks them.

## Tenants: sharing the GPUs

A tenant is any other GPU program on the box: an image gateway, a speech server, a benchmark harness.
The VRAM Tenant Protocol (`vt.1`) is a few HTTP calls. A tenant takes a lease before it allocates,
announces itself so the panel can show its health, and steps aside when asked. StudioForge never
starts or stops a tenant.

```mermaid
sequenceDiagram
  participant T as Tenant
  participant S as StudioForge
  T->>S: POST /api/tenants/register (inference key)
  T->>S: GET /api/leases, release its own stale ones
  T->>S: POST /api/leases (devices or "auto", priority, vacate_url)
  S-->>T: lease id
  loop while working
    T->>S: PATCH /api/leases/{id} (renew)
  end
  Note over S: A better tier asks for the card
  S->>T: POST vacate_url (token header, one try)
  S-->>S: lease marked vacating
  T->>S: DELETE /api/leases/{id}
  S-->>S: next asker is granted
  loop every 30 s
    S->>T: GET health_url
  end
```

Tenants hold `inference` keys, never `admin`. Each lease is bound to the key that created it, so one
tenant cannot renew or release another's. Automatic placement (`devices: "auto"`) picks one card
(or `count` cards of one class), fewest evictions first, and never triggers a vacate. The `packages/studioforge-tenant` SDK is a small
HTTP client for all of this. Full protocol: [`docs/TENANTS.md`](TENANTS.md).

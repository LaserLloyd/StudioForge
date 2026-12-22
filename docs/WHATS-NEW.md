# What is new in 2.4 and 2.3

Moved from the README. Every release is in [CHANGELOG.md](../CHANGELOG.md).

Version 2.4.0 changes what releasing a GPU lease does, so read [What is new in 2.4](#what-is-new-in-24) before upgrading.

The version is `2.4.0`. It is what `GET /api/version`, `GET /health`, the MCP `server_status` tool and
`sfctl status` report, and release tags are `v2.4.0`. Releases before 2.0.0 were calendar-versioned.
To check what a server runs, `curl -s <host>/api/version`; to branch on behaviour, read
`GET /api/capabilities` instead of comparing versions ([`ARCHITECTURE.md`](ARCHITECTURE.md#versions-and-builds)).

## Not released yet

Several engines side by side, crash recovery, model verification, key rotation and renewal, usage per key and
settings backup are on the development branch: see "Unreleased" in [CHANGELOG.md](../CHANGELOG.md).

## What is new in 2.4

- **Releasing or expiring a lease unloads the idle models it names** (D87). Pass `?unload=false` on
  `DELETE /api/leases/{id}` (MCP `release_gpus(unload=false)`) to keep them. `PATCH /api/leases/{id}`
  renews a lease; `POST /api/leases/{id}/touch` still works but is deprecated.
- **Several copies of one model** (D91): under a lease, a model can run as `X:2`, `X:3` or `X@<tag>`,
  each with its own cards, context and slots. A second holder never replaces the first.
  [`docs/MULTI-INSTANCE.md`](MULTI-INSTANCE.md) is the contract.
- **A superset of stock `llama-server`** (D90): `GET /models`, `POST /models/load` and
  `/models/unload`, the native `/completion`, `/tokenize`, `/props`, `/slots` and friends, KServe
  `/v2/health/*`, and RFC 9457 problem details on request. The old `/api/models/{id}/load` family
  keeps working with `Deprecation` headers.
- **Migrating:** every deprecated route, lease field and error shape, with its replacement and a
  before/after request, is in [`docs/MIGRATION.md`](MIGRATION.md). None has a removal date yet.
- **Planning:** plan bodies say how much room a load leaves (D88), cards are grouped by class rather
  than by name (D89), and a load that overruns its plan into a card's headroom is stopped with a 507
  instead of served slowly (D92).
- **Also:** gpt-oss multi-turn chats no longer fail with HTTP 500 (D82), every auth refusal is
  logged as `auth refused`, and new MCP tools read and override chat templates and update the
  engine. The full list is in [`CHANGELOG.md`](../CHANGELOG.md).

### 2.3

2.3.0 was a security release. The authentication changes:

```mermaid
flowchart TD
  subgraph a["Same-machine trust"]
    r1["Request from a loopback peer"] --> c1{"Host header names this<br/>server, and not behind_proxy?"}
    c1 -- "yes" --> t1["Trusted as this machine"]
    c1 -- "no (DNS rebinding shape,<br/>or a proxy)" --> t2["Needs an admin key"]
  end
  subgraph b["MCP over HTTP"]
    r2["tools/call"] --> c2{"Credential readable?"}
    c2 -- "no" --> t3["Denied (fails closed)"]
    c2 -- "yes" --> t4["Scope from the key;<br/>unknown tool needs admin"]
  end
  subgraph c["Unknown routes"]
    r3["Mutating /api route<br/>nobody classified"] --> t5["Needs admin"]
  end
```

- **Loopback trust needs a loopback `Host`.** A page on another site whose name was re-pointed at
  `127.0.0.1` is no longer "this machine". Accepted hosts are loopback names, the hosts of
  `server.cors_origins`, and `server.allowed_hosts`. New `server.behind_proxy` turns the shortcut off
  entirely for proxied installs, and `studioforge doctor` warns about it.
- **MCP fails closed.** An HTTP tool call whose headers cannot be read is denied, not treated as the
  local process. `PATCH /api/config` refuses a non-loopback bind without an admin credential.
- **Unknown mutating routes need `admin`**, so a route added later without a scope fails safe.
  `GET /logout` no longer signs you out.
- **Hardened TLS and secrets.** Self-signed certificates cover only loopback and your bind hosts, are
  renewed only when needed, and are written under a lock. The legacy `server.api_key` has a
  16-character minimum, and support bundles mask more of the paths and peers they contain.
- **Licence: MIT-0**, author Laser Lloyd.
- **Also fixed:** interleaved streamed tool calls are no longer dropped.

2.2.0 reorganised the panel into four tabs, 2.1.0 added `studioforge users` and `RESET_LOGIN`, and
2.0.0 introduced scoped keys, secure-by-default binds and backend-aware engines. Every release and the
decisions it carries are in [`CHANGELOG.md`](../CHANGELOG.md).

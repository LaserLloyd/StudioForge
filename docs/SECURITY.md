# Security

How StudioForge decides who may do what, what it protects, and what it does not. For reporting a
vulnerability see [`SECURITY.md`](../SECURITY.md) at the repository root.

## The short version

- **Out of the box nothing is reachable from the network.** All three services (the gateway on
  `:1234`, the control panel on `:8080`, the recovery watchdog on `:1235`) bind `127.0.0.1`.
- **A server that would listen on the network refuses to start** until an owner account or an
  admin API key exists. The message names the services and the two commands that fix it
  (`studioforge setup`, `studioforge keys create --name admin --scope admin`).
- **Credentials are named, scoped and hashed.** `read` < `inference` < `models` < `admin`; an optional expiry
  and requests-per-minute limit; last use is recorded; only a SHA-256 is stored.
- **Everything an admin does is written to an append-only audit log.**
- **Secrets at rest are owner-only files or the OS keyring.**

## What is protected, and from whom

| Asset | Who we defend it from |
| --- | --- |
| GPU time and VRAM (a request can load a model and evict another) | other machines on the network; a web page in your browser; an agent holding a key that is too strong |
| The ability to change the box (config, files, engine, updates, restarts, kill) | the same, and every caller that is not an admin |
| Credentials (`config.yaml`, keys, the owner password hash, the HF token) | other accounts on the same computer; anyone who gets a copy of the database, a backup, a support bundle or a log |
| Model files and the model library | the same as the box; deletion needs `admin` and a confirmation |
| Prompts and completions | not stored by StudioForge; logs record sizes and timings, never content by default |

Not defended: a user with administrator rights on the machine (they can read process memory and the
data directory), and a network you do not control carrying plain HTTP (turn TLS on, see below).
There is no telemetry; the only outbound calls are listed in the architecture notes (GitHub for
llama.cpp releases and optional app updates, Hugging Face for search and downloads).

## Binding and the bind rule

| Setting | Default | Meaning |
| --- | --- | --- |
| `server.host` | `127.0.0.1` | gateway (`/v1`, `/api`, `/mcp`, `/metrics`) |
| `gui.host` | `127.0.0.1` | control panel |
| `watchdog.host` | `127.0.0.1` | recovery watchdog |

Loopback-only installs need no credential at all (first run is friction-free). The moment any of the
three is set to a non-loopback address (`0.0.0.0`, a LAN address, a hostname), `studioforge serve`
checks for a credential that could be used to log in: an **owner account**, an **admin API key**, or
the deprecated `server.api_key`. If there is none it prints `auth_required_for_remote_bind` with the
exact fix and exits with code 4 (the tray reads that as "needs setup", not a crash to respawn).

Once a credential exists and an address is on the network, **every request needs one**: authentication
is enforced when `server.api_key` is set, when any active key exists, or when a listener is on the
network and an owner account exists. `/health` stays public for probes.

Existing installs: a `config.yaml` written by an earlier version names `host: 0.0.0.0` explicitly, so
the new default does not change it, and the server will refuse to start until you run
`studioforge setup` (see the CHANGELOG for the exact steps).

## Credentials

Tried in this order:

1. **`server.api_key`** (deprecated). Still accepted everywhere as an `admin` credential. It is
   mirrored into the key table on start as the admin key named `legacy`, so it shows up in
   `keys list` and `keys revoke legacy` really disables it.
2. **Scoped API keys**: `sf-<r|i|a>-<43 base62 characters>` (256 bits). Shown once when created.
   The letter is a hint for humans and secret scanners; the scope that counts is stored beside the
   hash.
3. **`mcp.pin`** (deprecated). Eight digits; accepted on the MCP endpoints only, as an `admin`
   credential, with a warning in the log. On an install with no keys it also opens the box-changing
   HTTP routes for a remote caller (the old D32 rule) so existing pairings keep working.

Sessions in the panel use the owner password (argon2id) or an admin key; see below.

The order in which a request is judged:

```mermaid
flowchart TD
  req["Request"] --> pub{"Liveness probe<br/>(/health)?"}
  pub -- "yes" --> ok["Served without a credential"]
  pub -- "no" --> cred{"Credential<br/>presented?"}
  cred -- "yes" --> who["Key, owner session, legacy key<br/>or MCP PIN (MCP path only)<br/>gives a scope"]
  who --> enough{"Scope covers<br/>the route?"}
  enough -- "yes" --> run["Run it"]
  enough -- "no" --> d403["403 permission_denied"]
  cred -- "no" --> enforced{"Auth enforced?<br/>(any key, server.api_key,<br/>or a network bind with an account)"}
  enforced -- "yes" --> d401["401 key required"]
  enforced -- "no" --> box{"Changes the box?"}
  box -- "no" --> run
  box -- "yes" --> local{"Trusted local caller?<br/>(loopback peer, loopback Host,<br/>not cross-site, not behind_proxy)"}
  local -- "yes" --> run
  local -- "no" --> d403b["403 remote_admin_requires_credential"]
```

### Scopes

| Scope | May | Examples |
| --- | --- | --- |
| `read` | look | `GET` anything except accounts, keys, audit, doctor; `/v1/models`; `/metrics`; MCP read tools |
| `inference` | read + use the models | `POST /v1/chat/completions`, `/v1/messages`, `/v1/responses`, `/api/v0/*`, `/api/v1/*`; load, unload and test a model; **the tenant side of the VRAM protocol** (take, renew and release your own lease; register and deregister yourself); MCP `load_model` |
| `models` | inference + the download queue (D93) | queue, pause, resume and cancel downloads (`POST`/`DELETE /api/downloads*`, `POST /api/v1/models/download`), the leftovers list and its delete; MCP `download_model`, `cancel_download`. Nothing else `admin` may do |
| `admin` | change the box | config, restart, engine install/activate, updates, downloads, delete, pin, keys, accounts, audit, doctor, support bundle, releasing or renewing another key's lease, warming a tenant; MCP destructive tools |

The mapping is code, not convention: `api/auth.py:required_scope`. It matches by prefix
(`/v1/`, `/api/v0/`, `/api/v1/`), so routes added later are covered without an edit, and any
mutating route nobody classified needs `admin`.

A scope is enforced whenever a credential is presented, even on an install that needs none: a read
key cannot `POST`.

**Tenants hold `inference` keys (2.0.1, D80).** A program that shares the rig's cards (SpeechForge,
an image-generation tenant, a benchmark harness) never needs `admin`: `POST /api/leases`,
`POST /api/leases/{id}/touch`, `DELETE /api/leases/{id}` (which is also how a holder answers a vacate
request), `POST /api/tenants/register` and `DELETE /api/tenants/{name}` are `inference`
(`api/auth.py:_TENANT_PROTOCOL_ROUTES`). Each lease and each registration is stamped with the key that
created it, and a non-admin key can renew, release or re-register only its own: another `inference`
key gets `403 permission_denied`, and an `admin` key can act on any. The MCP `release_gpus` tool
follows the same rule. A lease taken with no scoped key (an owner session, `server.api_key`, the PIN,
a local caller) or before 2.0.1, or one whose key was since revoked, is administered by `admin`
callers or by its holder's D55 proof (its `X-SF-Client` label from the address it was taken from,
or its vacate token); a lease a live key owns yields to that key or its vacate token only -- every
tenant on one box shares the loopback peer, so the peer proves nothing there.
`POST /api/tenants/{name}/warm` stays `admin` (the server makes an outbound call to a registered
URL), and for the same reason a non-admin caller's lease `vacate_url` must be loopback, a tailnet
address or a host in `tenants.allowed_hosts` (`400 tenant_url_refused`). On an install with no keys the D32 rule is unchanged: these
routes still need a caller on this machine or the MCP PIN.

### Keys

```
studioforge keys create --name openclaw --scope inference --rate-limit-rpm 120
studioforge keys create --name my-agent --scope read --expires-in-days 30
studioforge keys list            # name, scope, prefix, last used, expiry, state - never the token
studioforge keys rotate openclaw --overlap-hours 48
studioforge keys update openclaw --name openclaw-laptop --expires-in-days 90
studioforge keys revoke openclaw
```

**Rotating (D101).** `keys rotate` gives a key a new secret, shown once. It stays the same key: id, name,
scope, limits, and the GPU leases and tenant registrations bound to it. The old secret keeps working for
the overlap (24 hours by default, at most 90 days, never past the key's own expiry), so each client can
be moved without downtime; `--overlap-hours 0` stops it at once, for a leaked key. Only one old secret is
remembered, so rotating again inside the overlap is refused (`409 key_rotation_pending`) unless
`--replace-previous` says you mean it. `keys update` renames a key, renews or removes its expiry, changes
its rate limit, or ends the overlap early (`--end-overlap`); a key's scope never changes. The same is
`POST /api/keys/{id}/rotate` and `PATCH /api/keys/{id}`, and **Rotate** and **Edit** in the panel.

**Renewing (D101).** `studioforge keys renew <key> [--days N]`, `sfctl keys renew <key>`, **Renew** in the
panel or `POST /api/keys/{id}/renew` (`{"days": null, "allow_shorter": false}`) extends a key's life. The
key itself stays the same: secret, id, scope, limits, leases and registrations. The new expiry counts from
now, by default for as long as the key was made for (30 days for one made without an end), and never comes
sooner than the present one unless `--allow-shorter`. A key that has already lapsed works again, and the
answer says that it had; a revoked key is refused, because revoking is final. The audit log has the old and
the new expiry.

**Telling its owner.** `keys update <key> --notice-url <url>` (also `notice_url` on `POST /api/keys` and
`PATCH /api/keys/{id}`, and in **Edit**) has StudioForge POST a short JSON body there 14 days before the key
lapses, 3 days before and when it does: `event`, `key_id`, `key_name`, `expires_at`, `days_left`,
`how_to_renew`, never the secret or a part of it. Off unless set. The address follows the tenant rule
(loopback, the tailnet or `tenants.allowed_hosts`, no redirects). Each is sent once, also across restarts;
a failed one is tried three times, an hour apart.

**Before a key lapses.** A key within 14 days of its expiry, an old secret still in use, a key nobody has
used for 90 days and an admin key with no expiry are pointed out in `keys list`, the panel's keys table,
`GET /api/keys` (`warnings`) and `studioforge doctor`; the first two also in the log at start. The program
that holds the key is told as well: responses carry `X-SF-Key-Notice` (`sfctl` prints it once), and
`GET /api/auth/status` has a `you` block with the caller's own scope and `valid_until`. *Last used*
includes the address and the `X-SF-Client` label it came from.

**The watchdog's copy.** The watchdog knows keys from `keys.snapshot.json`, which is rewritten with every
change, under a lock shared with the command line. If it cannot be written the answer says so
(`watchdog_updated: false` and a `warning`; a warning in the CLI and the panel), and the running server
compares the file with its key table every five seconds and puts it right. A secret that a rotation replaced
is refused for good, also when the same value stands in `server.api_key`.

**A key is not an id.** Commands and routes that take a key's id refuse a pasted key without repeating it,
and the audit log and the server log reduce anything shaped like a key to `sf-i-***`.

The names `legacy` and `local-cli` belong to keys the server manages itself and cannot be given to others.

Creating the first key turns authentication on (clients on this machine too). The CLI, the tray and
the panel on the same machine keep working: they use a local admin key kept in `<data-dir>/cli.key`
(owner-only), created on demand. Errors are specific: `api_key_revoked`, `api_key_expired` (401) and
`key_rate_limited` (429 with `Retry-After`).

Two rules answer 429, and they are easy to confuse from the client side:

- `too_many_credential_attempts` is **per client address**: three wrong credentials (an unknown,
  revoked or expired key, or a wrong PIN) are free, then each further one locks the address out for
  1 s, 2 s, 4 s ... up to 300 s; the record is forgotten after 15 minutes without a failure, and
  only a successful `admin` credential clears it early. Every client behind one address shares it:
  one machine with a stale key in one config locks out the machine, except for clients with a valid scoped
  key: those are 256 random bits, nobody is guessing them, and they are let through (D101) without ending
  the lockout. `server.api_key`, the PIN and passwords wait, right or wrong. The panel lists locked-out addresses with a **Let it try again** button
  (`GET /api/auth/lockouts`, `DELETE /api/auth/lockouts/{address}`). An IPv6 client counts by its /64, except private addresses (`fc00::/7`, a tailnet's) and link-local ones,
  which count one by one.
- Where a credential is optional (the watchdog's `/health`, listings that say more to an admin, the panel's
  pages) a wrong PIN or `server.api_key` counts as well, each different value once, and none is compared
  during a lockout (D101).
- `key_rate_limited` is **per key**, a sliding 60-second window of `--rate-limit-rpm` requests. It
  never counts toward the lockout.

Every refusal by the auth layer (401, 403, 429) is logged as `auth refused` with the code, status,
method, path, peer address, `X-SF-Client` label and user agent (trimmed), the message and
`retry_after_s` -- never the credential. 401 and 429 are WARNING, 403 is INFO; repeats from one
address with one code are held to one line per 10 seconds and counted (`suppressed=`) on the next.

### The owner account

`studioforge setup` (or `studioforge users create`, or the panel's Settings > Accounts and keys page) creates it. The
password is hashed with argon2id and the hash is stored through the secret store (OS keyring, else a
`0600` file), not in `registry.sqlite3`, so a copied database carries no login material. Passwords
must be at least 10 characters by default (`server.min_password_length`, 4 to 128). The minimum is
checked when a password is set (account creation, a password change, `RESET_LOGIN`), never against
existing passwords, and it never applies to API keys, which keep their own 16-character minimum.
Lowering it below 10 is meant only for a server nobody outside a trusted network can reach:
`studioforge doctor` (and the panel's Diagnostics) warns while it is below 10, and a running server
accepts a change to it only through `PATCH /api/config` (or the panel) from this machine with an
admin credential (an owner sign-in, an admin-scope key or `server.api_key`). The MCP `set_config`
tools, the watchdog and the MCP PIN are refused with `403 local_only_setting`; otherwise edit
`config.yaml` on the box.

Accounts are managed with `studioforge users list | add | passwd | delete` (the password on
`--password-stdin` or `--password-env`, never an argument), and a locked-out operator with access to
the data directory can drop a `RESET_LOGIN` file there (D81). Both are local operator tools: the CLI
opens the database directly, and the sentinel is read once by `serve` at start, deleted before it is
applied, and referenced by no route, panel action or MCP tool, so nothing over the network can
reset a login. A person who can write to the data directory can already read the database and
`cli.key`, which is why the file widens nothing. The commands per platform are in
[`ACCOUNTS.md`](ACCOUNTS.md).

## The control panel

- Sign in with the owner password or an `admin` key. A `read` or `inference` key cannot open the panel.
- The session cookie is signed with a per-install secret, `HttpOnly`, `SameSite=Lax`, `Secure` when TLS
  is on, and bound to the password (or the key's hash): changing the password or revoking the key ends
  the session.
- Login attempts share the API's lockout (three free failures, then a doubling wait up to five
  minutes, per client address). The login `POST` refuses a foreign `Origin`.
- The control channel (socket.io) already refused cross-site `Origin`s and every response carries
  `X-Frame-Options: DENY` and `frame-ancestors 'none'`.

## TLS

`server.tls.mode`, one switch for all three listeners:

| Mode | What it does |
| --- | --- |
| `off` | plain HTTP (fine on loopback) |
| `self_signed` | an EC P-256 certificate generated into `<data-dir>/tls/` on first use, renewed 30 days before it expires or when the machine's addresses change; its **SHA-256 fingerprint** is shown in the panel and in `GET /api/status` (`tls.fingerprint_sha256`) so clients can pin it |
| `cert` | your PEM files: `server.tls.cert_file` and `key_file` |

A self-signed certificate protects against passive eavesdropping, and against an active attacker only
for clients that pin the fingerprint. For a public name use `cert` behind a real CA, a reverse proxy,
or `tailscale serve`. If TLS is misconfigured `serve` stops with `invalid_tls_config` instead of
quietly serving plain HTTP. Internal callers (the watchdog hand-off, the tray, the updater, the port
probe) follow the same switch and skip verification only for loopback.

## CORS and Origin validation

`server.cors_origins` is **empty by default** and `allow_credentials` is off. Non-browser clients
(OpenClaw, SDKs, curl) are unaffected. A browser page can read the API only from an origin you list.

Both MCP endpoints (the gateway's `/mcp` and the watchdog's `/mcp` and `POST /restart`) add an
**Origin allowlist** on top: a request that carries an `Origin` header is refused with `403
origin_not_allowed` unless it comes from a loopback page (`http(s)://127.0.0.1|localhost|[::1]`, any
port) or is listed in `server.cors_origins`. A wildcard `*` is deliberately **not** honoured here: it
means "any page may read the API", not "any page may drive the management tools". This is what stops
DNS rebinding and drive-by cross-site pages, which always send an `Origin`.

### "A caller on this machine" on an open install

With no key and no `server.api_key`, the box-changing routes and the MCP PIN reveal accept a loopback
caller without a credential. That shortcut needs all of: a loopback peer, no cross-site `Origin`, and
a `Host` header that names this server (a loopback literal, `localhost`, a host of an explicit
`server.cors_origins` entry, or an entry of `server.allowed_hosts`: a host, `host:port` or URL,
where an entry without a port matches any port). A page on `evil.test` re-pointed at 127.0.0.1
sends `Host: evil.test` and is refused. If a reverse proxy or `tailscale serve` forwards to the
server, set `server.behind_proxy: true`: every proxied client arrives from 127.0.0.1, so the
shortcut is switched off. The control panel then asks for the owner's sign-in (once an owner
account exists) and a change through the API needs an admin key (`studioforge doctor` warns about
an owner account with no keys). Both settings take effect at once, without a restart, and the
watchdog applies the same rule before its `/health` shows more than the verdict. A new
`server.api_key` must be at least 16 characters, whichever surface or form (dotted key or whole
section) sets it; config dumps show `redacted:` plus a fixed eight-character fingerprint, never a
character of the key, and sending such a placeholder back is refused rather than saved as the
secret. An edit that would put a service on the network while no owner account or admin key exists
is refused the same way the next start would refuse it.

On such an install everything a scoped key would need `admin` or `models` for is refused to any other
caller, whether or not anybody remembered to list the route (D101); that includes reading the accounts,
the keys, the audit log and the doctor. The exceptions are written down in `api/auth.py`
(`_OPEN_INSTALL_ADMIN_ROUTES`: rescans, unload-all, benchmarks, restarting one model), and
`tests/unit/test_route_scopes.py` holds the scope of every route and fails when one is added without.
Running models stays open, as LM Studio's is, but not to a web page: a write whose `Origin` is another
site is `403 origin_not_allowed`, because a browser sends a `text/plain` POST to `127.0.0.1` for any page
that asks. Loopback pages, `server.cors_origins` (`*` included) and browser extensions are unaffected.

## MCP

- **Annotations.** Every tool is published with `readOnlyHint`, `destructiveHint` and
  `idempotentHint`, derived from one table (`studioforge/mcp_policy.py`). A tool nobody classified is
  treated as destructive.
- **Scopes per tool.** Read tools need `read`; state-changing tools need `inference`; destructive tools
  (`delete_model`, `set_config`, `download_model`, `reserve_gpus`, `unload_model`, and the watchdog's
  `restart_server`, `kill_model`, `nuke_all_models`, `reclaim_orphan_engines`, `rollback_update`,
  `set_config`) need `admin`. `pin_model` and `load_recommended` with `persist: true` write saved
  settings and need `admin` too. A refusal is `permission_denied`, never a silent no-op.
- **Audit.** Every non-read call is recorded, including the refused ones.
- **Protocol.** The handshake revision `2025-11-25` and the stateless `2026-07-28` revision both work
  and are tested through the SDK client; the policy is identical on both.
- **Agents.** Give an agent a scoped key, never the owner password. The panel's Integrations page
  shows a `--mcp-config` file and an Agent SDK `mcp_servers` block for it.

Tool names are a stable public API; see `docs/contracts/mcp-tools.json`.

## Secrets at rest

| Secret | Where | Protection |
| --- | --- | --- |
| `server.api_key`, `mcp.pin` | `config.yaml` (and its `.bak`) | written `0600` on POSIX, owner-only ACL on Windows (`icacls`) |
| `hf.token` | OS keyring when the optional `keyring` package has a real backend, else `config.yaml` | as above |
| Owner password hash | secret store: keyring, else `<data-dir>/secrets/` | argon2id; `0600` file fallback |
| API keys | `registry.sqlite3`, SHA-256 only | the token is never stored |
| Key snapshot for the watchdog | `<data-dir>/keys.snapshot.json` | hashes only; `0600` |
| TLS private key | `<data-dir>/tls/` | `0600` |
| Local admin key | `<data-dir>/cli.key` | `0600` |
| GitHub token (optional) | environment variable `GITHUB_TOKEN` or `GH_TOKEN` | never written by StudioForge |

`studioforge config --path` prints where `config.yaml` is; the data directory is its folder. The secrets the
server has to keep in usable form are listed in the panel under Settings > Accounts and keys > **Secrets this
server holds**, and by `studioforge secrets list`: set or not, where, and how the last test went, never a
value (D101). `studioforge secrets set <name>` asks for the value or reads it with `--stdin`; `secrets test`
tries it where it is used and says in words whether it works; `secrets remove` forgets it. The same is
`GET /api/secrets`, `PUT` and `DELETE /api/secrets/{name}` and `POST /api/secrets/{name}/test` (`admin`).
A change made there applies at once; one made by editing `config.yaml` needs a restart. The server renews
`cli.key` itself and cannot change its own environment, so the GitHub token is only shown and tested. The
key `sfctl` sends is on the machine it runs on: `sfctl keys where`.

Install the keyring extra with `pip install "studioforge[keyring]"`. `SF_SECRETS_BACKEND=file` forces
the file backend (containers, tests). `studioforge doctor` flags a credential file other accounts can
read. Credentials are also registered with the log redactor, never put in a URL, and removed from the
support bundle (config values by key name, literal secrets, credential-shaped strings, the home path).

## Audit log

`<data-dir>/logs/audit.jsonl`, one JSON object per line, append-only (rotation renames the file; it is
never edited):

```json
{"ts":"2026-10-18T09:30:00.123Z","actor":"key:3f9a1c2b4d5e","action":"api.PATCH /api/config","target":"models.default_ctx","result":"ok","surface":"api","peer":"192.168.1.20"}
```

`actor` is `key:<id>`, `legacy`, `pin`, `owner:<name>`, `panel`, `cli`, `server` (its own doing: this
machine's admin key, a `RESET_LOGIN`), `local` (this machine, no credential) or `anonymous`. `target`
never holds a secret: a configuration change lists the **keys** it touched, not their values. `result` is
`ok`, `error`, `denied`, or `started` for a panel action recorded as it begins.

It records every admin mutation over HTTP (one that crashed included), every non-read MCP call, every
box-changing panel action, the panel's sign-ins, the `keys` and `users` commands, the watchdog's restart,
and what was refused: a wrong, revoked or expired credential on any route, a key asking for more than its
scope, a locked-out address. A request that simply carried no credential is not recorded. One address may
write 30 refusals at once and then one every 10 seconds; the rest are counted as `suppressed` on its next
line, so refusals cannot push the older entries out.

`logging.audit_file_max_mb` and `audit_file_backups` bound its size. Read it with `studioforge audit`
(works with the server stopped), `GET /api/audit` or the panel, each with filters:

```
studioforge audit --since 24h --result denied
studioforge audit --actor key:3f9a --action /api/config -n 200
```

Nothing in StudioForge edits or deletes a line, but the file is not tamper-evident: whoever can write to
the data directory can change it. Copy it elsewhere if you need proof.

## A policy layer (optional)

What a key *counts as* (its tenants and priority) can be decided by a separate layer that registers itself
on `app.state.key_policy`. The interface, `KeyPolicyHook`, is documented in `src/studioforge/key_policy.py`:
`describe_key`, `get_policy`, `set_policy`, `key_rotated` and `key_revoked`, and `key_info(key_id)` in the
other direction. Only a key's public id is shared. A rotation keeps the id, so `key_rotated` receives the
same id twice and nothing has to be moved. `key_revoked` is for revocation only: an expired key can be
renewed under the same id and must then find its policy again. StudioForge stores no policy itself; with no layer installed
nothing about it is shown, and one that fails never stops a key from being created, rotated or revoked.

## Rate limiting

Wrong credentials are throttled per client address (three free failures, then 1, 2, 4 ... 300 s), on the
API, the panel login and the watchdog separately. Each key can also carry a requests-per-minute
limit. Inference traffic itself has no global limit; the model queue is the limit.

## The watchdog

The recovery sidecar is a separate process that never opens the database. It verifies scoped keys
against `keys.snapshot.json`, which the gateway rewrites on every key change. Its tools follow the same
scopes; `POST /restart` needs `admin`; with no credential configured it accepts this machine only, and a
request that a proxy forwarded, or whose `Host` is not this server's, is not this machine (D101).
A key below `admin` reads the logs (`tail_logs`) with absolute paths cut to file names, as on the gateway.

## Hardening checklist for a LAN or tailnet

1. `studioforge setup` (owner account), choose network exposure with TLS.
2. One key per client, the weakest scope that works, an expiry for anything temporary. Rotate with
   `keys rotate`; `studioforge doctor` names the keys that need attention.
3. Remove `server.api_key` and `mcp.pin` from `config.yaml` once clients use scoped keys
   (`studioforge doctor` keeps flagging both while they are set).
4. Keep `server.cors_origins` empty unless a browser app needs the API.
5. Pin the certificate fingerprint in clients that support it.
6. `studioforge doctor --strict` in your monitoring.

## Keys and auth: overview (moved from the README)

Every credential resolves to one of four scopes. A scope is enforced whenever a key is presented,
even on an install that does not require one.

| Scope | May |
| --- | --- |
| `read` | Look: `GET` routes, `/v1/models`, MCP read tools |
| `inference` | Everything in `read`, plus chat and completions, load, unload and test a model, and the tenant side of leases |
| `models` | Everything in `inference`, plus queueing, cancelling and listing downloads (and their leftovers) -- nothing else `admin` may do (D93) |
| `admin` | Change the box: config, engines, updates, downloads, delete, pin, keys, accounts, audit |

```mermaid
flowchart TD
  cred["Credential in the request"] --> kind{"Which kind?"}
  kind -- "sf-r-, sf-i-, sf-a- key" --> key["Key: hash lookup,<br/>expiry, rate limit"]
  kind -- "owner password (panel)" --> owner["Session cookie, admin"]
  kind -- "legacy server.api_key" --> legacy["Admin (deprecated)"]
  kind -- "MCP pairing PIN" --> pin["Admin, MCP path only<br/>(deprecated)"]
  kind -- "none" --> open{"Open install?<br/>Loopback only, no keys"}
  open -- "yes" --> local["Caller on this machine is admin;<br/>box changes from elsewhere<br/>are refused"]
  open -- "no" --> deny["401 key required"]
  key --> need["Scope the route needs"]
  owner --> need
  legacy --> need
  pin --> need
  need --> ok{"Scope enough?"}
  ok -- "yes" --> run["Run it"]
  ok -- "no" --> d403["403 permission_denied"]
```

- Keys look like `sf-<r|i|a>-<43 characters>`. Only a SHA-256 is stored, and the token is shown once.
- A server that would listen on the network refuses to start until an owner account or an admin key
  exists. Once one does, every request needs a credential except the liveness probes (`/health`,
  `/v2/health/live`, `/v2/health/ready`) and `GET /api/capabilities?brief=true` (turn that one off
  with `server.public_capabilities_brief: false`).
- Three wrong credentials from an address start a lockout that doubles up to five minutes.
- Everything an admin does goes to an append-only audit log.

The sections above have the full model: TLS, CORS, rate limits, secrets at rest and
a hardening checklist.

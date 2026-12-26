# Operator's runbook

What to do when something is wrong at 3 a.m. Every entry names the signal, the one command or
click that settles it, and the DECISIONS entry that explains why it behaves that way. Everything
here assumes the defaults: gateway `:1234`, control panel `:8080`, watchdog `:1235`, logs under
`<data dir>/logs/`.

## First: what state is it in?

```bash
curl -s http://127.0.0.1:1234/health
```

| Field | Meaning |
| --- | --- |
| connection refused | the process is not up, or is still binding: see *It will not start* |
| `boot.ready: false`, `boot.phase: ...` | the port is up and the slow half of startup is running (`scanning models`, `installing engine ...`, `starting model manager`). Wait; every other request queues behind the scan (D33) |
| `can_serve: false`, `cannot_serve_reason: ...` | up, but cannot load a model; the reason names the fix (engine, GPU/driver, `models.dir`). It clears by itself once the cause is gone: GPUs are looked for again every minute, an installed engine counts at once (D99) |
| `gpu_problems: [...]` | a card that was there stopped answering; nothing new is placed on it |
| `instance: secondary`, `instance_holder_pid` | another StudioForge owns this data directory; this one runs no downloads/TTL/auto-load (D24). Stop one of them |
| `draining: true` | a shutdown or restart is in progress |
| `restart_failed: {...}` | a restart was asked for and did not happen; the reason is in the object |
| `loaded_models: [...]` | what is resident right now |

The watchdog has its own open `/health` on `:1235` that keeps answering when the server does not:
`restart_in_progress` there means it is mid-restart.

## It will not start

* **`startup port conflict`** in the console / `launchers\Start StudioForge.bat` names the port and the
  holder ("LM Studio", "another StudioForge (pid N)"). Quit that, or change `server.port` on
  Settings > Network and access. Exit code 3; the tray waits up to 120 s for whoever holds the port to answer as a
  StudioForge server before saying so (D28).
* **`error: invalid configuration in .../config.yaml: <key> ...`** — one line, exit 2. The key is
  named, and `studioforge config check` lists every bad key without starting anything;
  `config.yaml.bak` next to it is the previous good file (D81). A YAML syntax error is reported,
  never overwritten; an *empty* file is treated as missing and regenerated with a warning (D31).
* **Nothing at all under `pythonw` / the tray** — logs are in `<data dir>/logs/studioforge.log`
  and `logs/tray-server.log`; a dead console cannot kill the server any more (D33), so if the log
  ends abruptly, look for a port conflict or a config error at the top of the next start.
* **Boot hangs at `installing engine`** on a fresh box: on Windows it is downloading ~600 MB
  from GitHub; on Linux + NVIDIA it is *compiling* the tag (upstream ships no Linux CUDA archive),
  which takes minutes and needs `git`, `cmake` and a CUDA toolkit with `nvcc` — a refusal names
  whichever is missing. `/health` shows the phase and percentage. Offline? `studioforge engine
  --list` says what it wants; Settings > Engines offers Install once the boot has given
  up.

## I cannot sign in to the panel

* **Forgot the password / need another login / remove an old one:** `studioforge users passwd <name>
  --password-stdin`, `users add`, `users delete` (README, "Accounts and lockout recovery"). The first
  line they print names the data directory and database they act on; if it is not the one the
  service uses, pass `--config <data dir>/config.yaml`.
* **No working shell for StudioForge:** create a file named `RESET_LOGIN` in the data directory
  (empty = generated owner password in `RESET_LOGIN.password`, or `name:password`) and restart; the
  start-up log says `RESET_LOGIN consumed: ...`. Docker: `docs/deploy/docker.md`.
* **Wrong password a few times:** the login shares the API's lockout (a doubling wait per client
  address, cleared by a restart or 15 quiet minutes); it is not the password being wrong forever.

## A model will not load

* **507 `insufficient_vram`** — the body carries `required_bytes`, `per_gpu_free`,
  `max_ctx_that_fits`, `max_parallel_that_fits`, `suggestions` and `vram_holders` (who has the
  memory, ComfyUI by name). Take the first suggestion; the offered context/slot count is one the
  next load accepts (D30).
* **502 `model_load_failed`** — the first line of the message says what happened, the usual cause
  and what to do next; under it are the engine's last lines. To find it again later: the panel's
  **Logs** page (failures are listed above the log), `sfctl logs <model>`, or
  `GET /api/logs/models/{id}` (`last_failure`). In `studioforge.log`, search for
  `model did not load`; `logs/models/<model>.log` has the engine's whole output, with the time
  each child started and the code it ended with.
  * `unknown argument` = a per-model `extra_flags`/setting the engine does not know (never
    retried). `CUDA error: out of memory` is retried once after evicting the LRU idle model.
  * A **crash** (`0xC0000409`, `SIGSEGV`, a failed `GGML_ASSERT`) is retried once by itself with
    the same settings and nothing evicted (D99); "StudioForge tried twice" means that failed too.
    `0xC0000409` is any `abort()` of the engine, not a buffer overrun.
  * `GGML_ASSERT(sched->context_buffer != NULL)`, `bad_alloc` or `0xC000012D` point at the
    computer's own memory (RAM plus page file), not the card: close something large, or make the
    page file bigger.
* **A model that was working stopped** — a crash while serving is restarted up to
  `gateway.max_restarts` times in a row, waiting 2, 4, 8 s; ten minutes of normal running starts
  the count again. Requests in flight get `upstream_error` saying the process crashed; requests
  that arrive meanwhile wait for the restart. After the last try the model shows as **failed** with
  the reason: send it a request, or press Load, and it starts fresh.
* **Unloading a model that is still loading** ends the load at once.
* **A forced reload was refused** — the model that was serving is still serving; nothing was
  unloaded (D30).
* **`no llama-server engine is installed`** — Settings > Engines → Install, or `studioforge engine
  --update`. A model pinning `engine_tag` that is not installed says which model pins it.

## A load was refused and the box looks half empty

Read the refusal's `busy_models` and `retry_after_s`. A model serving a request is never evicted to
make room for another one (D36), so a box that is *busy* rather than *full* refuses a load that
would have succeeded ten seconds earlier — and says which model and how many requests it has in
flight. `GET /health` carries the same picture cheaply as
`busy: {active_requests, busy_models, loading, testing}`. Wait, or re-issue the load with
`force=true` if you know what you are interrupting. `loaded_by` on each loaded model
(`/api/status`, `server_status`) names whoever asked for it — MCP, a JIT inference request, the
GUI, the autoloader.

`test_model` refuses on the same grounds and additionally refuses a second concurrent test; it
loads cold models small (one slot, the default context) and unloads them again, so it never leaves
the rig rearranged — and a pinned model it unloaded comes back by itself, because a test's or a
benchmark's unload is housekeeping, not the deliberate unload that suppresses a pin (D41). Both
benchmarks refuse a busy rig the same way. `load_recommended` on a model
that is itself serving is a **503** with `retry_after_s` rather than a reload under its clients;
`load_model(force=true)` is the only thing that interrupts a stream.

**A 503 with `error.code: priority_hold`.** Not a failure and not a busy model: a chat- or
agent-tier load (D46) is in flight, and until it settles, loads and inference for worse-tier models
are refused so they drain off the cards instead of competing with the upload. The action is the
`Retry-After` header — the hold lifts by itself, typically in the seconds-to-minutes a load takes.
Nothing is wrong with the model that was refused.

Who is holding it: `GET /health` (or `/api/health`, or `server_status`) carries
`busy.priority_hold` as `{model_id, priority}` while a hold stands, and `null` otherwise; the same
block is repeated in the refusal's own `details`. `GET /api/status` and `sfctl status` list every
loaded model with the tier it loaded at (`priority`, the `Prio` column), which is who wins the
cards once the hold clears. `GET /api/evictions` is where to look afterwards: the ring says what
the tier-1 load displaced and why (`reason: plan`), and the recently-active victims are reloaded
automatically once it settles.

Holds became far more common with D48, because a tier now survives a restart: a model whose
`settings.priority` is 1 or 2 loads at that tier for ever after, including on the just-in-time
reload after a TTL unload. A caller sending `priority: 3` on its own requests does not escape that:
the tier it names governs its own admission, but the load it triggers runs at the better of the
requested tier and the standing one, so the reload still comes up at tier 1 or 2 and still holds
worse-tier traffic off while it runs. If a background job is being held off more than you expect,
check that model's saved `priority` (Models tab, or `sfctl models settings <model>`) — and expect
`reserve_gpus` to refuse a lease whose cards hold an idle chat- or agent-tier model, which
`force=true` overrides exactly as it does for a pin.

**A device OOMs while the plan said it fits.** The `load observation` INFO line now carries
`per_device_mb`, and a card holding more than 15% over its planned share logs *"a device holds more
than its planned share"* with both numbers (D40). llama.cpp puts the output layer on the **last**
device of the list and the planner charges it there; a persistent overrun on one model means that
charge is too small for it -- raise `planner.headroom_fraction` a little, or pin `device_override`
with the roomier card last.

## The engine: updates, activation and drift

**"Check for update" finds nothing.** It now tells you which kind of nothing it is. Both the panel
and `studioforge engine --check` print a counted line under the answer — *"checked 100 releases; 74
filtered (71 prerelease non-build tags, 3 non-bNNNN tags)"* — and `check_update`'s payload carries
the same as `filter_summary` (plus the raw counts in `filtered`). Read it as:

| The line says | What it means | Action |
| --- | --- | --- |
| `checked N releases` with no `filtered` clause, and no newer tag | you really are on the newest build | none |
| most of `N` filtered as **non-bNNNN tags** | upstream's front page is version tags, not builds | none — the builds are further down; the walk pages up to 300 releases |
| `0 releases` checked | the list call itself came back empty | check network, then the rate-limit case below |
| a newer tag appears in `skipped` with *"no asset for win/x64 ... compatible with this driver"* | the build exists but ships nothing this driver can run | update the NVIDIA driver, or pin `engine.cuda_variant` lower |

Before D49 this was the *only* symptom of a real blackout: on 2026-08-28 upstream began flagging
every `bNNNN` build release as a prerelease, the filter dropped all of them, and every surface
reported "already on the newest release" while 120 newer builds existed. The prerelease flag is no
longer a filter, and the counts exist so the same failure cannot be silent twice.

**"Check for update" recommends an older build than the newest one, or says the stable channel
could not be read.** Both are the update channel (D62). `engine.update_channel` ships as `stable`:
the check recommends the build upstream's newest `vX.Y.Z` version release points at through its
`nightly-tag.txt` (`v0.4.0` → `b10809`) and reports the newest installable build beside it — *"set
engine.update_channel to 'latest' to be offered it"* is the panel's wording, and the Install
button, `engine --update` and `recommended_tag` all follow the channel. *"The stable channel could
not be read: …"* names the step that failed — GitHub unreachable, the rate limit below,
`releases/latest` not a `vX.Y.Z` release, no `nightly-tag.txt` asset, a pointer that is not a
`bNNNN` tag — and the channel then recommends **nothing** rather than quietly offering the newest
build; it retries after a minute (a good answer is cached for 15 minutes, and `GET /api/engine`
carries `stable` / `stable_error` between checks). Switch the channel on the Settings > Engines page
or in `config.yaml` to be offered the newest build regardless.

**`GitHub's API rate limit is exhausted`** — unauthenticated calls get 60 per hour per IP and one
update check spends about six. The message names the reset time. Set `GITHUB_TOKEN` or `GH_TOKEN` to
a personal access token (no scopes needed for a public repository) and restart; that raises it to
5000/hour.

**The pin and the active engine disagree** (`pin b10425 · active b10549` on the engine card, or
`drift` non-null in `GET /api/engine`). `active.json` is read **before** `engine.pinned_tag`, so the
active build is what every new load gets and editing the pin on its own — Settings > Engines, `PATCH
/api/config`, `config.yaml` — changes nothing at all. It is not an error state; it just means the
two were written separately. Settle it by activating the build you actually want, which writes
both:

* GUI: **activate + reload** on that tag (Settings > Engines);
* REST: `POST /api/engine/activate {"tag": "b10549"}`;
* CLI: `studioforge engine --activate b10549`.

**Rolling an engine back** is the same move onto an older installed tag — not "set the pinned tag
back", which does nothing (this corrects D3's original update procedure; see D49). The previous
directory is still under `engines/`; bare `studioforge engine`, `GET /api/engine` and the engine
card each list what is installed (`studioforge engine --list` is the other question — which tags
GitHub offers). Then **Settings > Engines → Restart engines** (`POST /api/restart/backend`), because every
`llama-server` child keeps the build it was launched with until it is reloaded.

**"Installed, but the engine did not change."** Since D49-4 that is correct: `POST
/api/engine/install`, the panel's **Install** button and `studioforge engine --install` unpack a
build and leave the live engine alone. Activate it as a second, deliberate step. `engine --update`
still does the whole thing — install, smoke-test, then activate and pin **only if the test passed**
— and its failure message ("`b10549` stays installed but unused") is now true, where it used to say
"keeping b10425" with `active.json` already pointing at the build that had just failed.

**A model's flags stopped working after an engine switch.** Activation re-validates every saved
`extra_flags` string against the new build and warns per model (`offenders` in the activate
response, a toast in the GUI, a WARNING from `engine --update`/`--activate`). llama.cpp renames and
removes flags between builds and llama-server *ignores* what it does not recognise, so this is
otherwise invisible — the model loads, just without the setting (D2, D49-6). Fix them in the Models
tab; `POST /api/engine/validate-flags` checks a string or a list against any tag and needs no
credential.

**An install refuses with "in use" or "not enough disk space".** Both are new refusals, and both are
conservative. A re-download over a tag whose binary a loaded model is executing is refused naming
those models — unload them (or restart the backend) first; `force=true` does not override it,
because the failure it prevents is a half-overwritten live engine directory. The disk precheck wants
roughly 2.5× the asset (~1.5 GB free for a ~600 MB zip) and stays silent when the volume cannot be
measured rather than blocking on an unknown.

**`launchers\Update StudioForge.bat` skipped the engine step.** By design: it probes
`http://127.0.0.1:1234/health` and refuses to rewrite `engines/` under a running server. Use the GUI
or the REST pair, or stop the server and re-run it. It probes the **default** port only — a server
moved off `1234` is not detected, so stop it yourself.

## VRAM is held and nothing is loaded

`GET /api/vram/holders` (or the VRAM holders panel under Settings > Graphics cards) names every process on every
GPU. Ours are marked; an `orphan` is a `llama-server` from a dead StudioForge — `POST
/api/vram/reclaim` (or the watchdog's `reclaim_orphan_engines`, or restart) kills only those. A
`child-of-live-process` belongs to something running (another instance, a test) and is left alone
(D23). On Linux, children die with a killed server (PDEATHSIG shim); on Windows the job object does
it.

**Which GPU is it actually on.** Each holder carries `per_gpu_bytes` (`{"0": 16663000000, "1":
15547000000}`) and a `gpu_indices` list of the devices holding at least 512 MiB, so a row reads
`llama-server.exe (pid 32188) · 30.44 GiB · CUDA0 15.5 GiB, CUDA1 14.5 GiB`. Check
`gpu_indices_source` before trusting it: `pdh` is a measurement, `nvml-context` means only NVML
could answer and the devices listed are the ones the process has a CUDA *context* on — llama.cpp
opens one on every visible card, so a two-GPU model looks like a four-GPU one (D39). A holder
classified `other-instance` is a `llama-server` from a different install; its `detail` gives the
`--alias`, `--port` and directory to go and stop it, and nothing here will ever kill it for you.

## A tenant is missing, unhealthy, or holding a card

The Tenants card (Settings > Graphics cards), `GET /api/tenants`, `sfctl tenants list` and the MCP `gpu_tenants`
tool list every other program that shares the GPUs: the ones declared in `tenants.registry` and the
ones that registered themselves (D77, [TENANTS.md](TENANTS.md)).

| Signal | Meaning | Do |
| --- | --- | --- |
| `health.state: unreachable` | its health URL did not answer; the program is down or on another port | start it yourself — StudioForge never launches a tenant (D79); check its own logs |
| `health.state: unhealthy` with a `status_code` | it answered, not 2xx; `302` means its URL moved (redirects are never followed) | fix the tenant or its `health_url` |
| `registered: false` on a declared row | the program has not announced itself since this server started (it may still be fine: registration is optional) | nothing, unless its leases look stale |
| `leases[]` standing with `state: idle` for long | the program crashed holding a card; the idle TTL will release it | `sfctl leases release <id>` if you know it is gone; a well-behaved tenant releases its own stale leases at boot |
| a `module` you want warm | its models are not loaded yet | the **Warm** button, `sfctl tenants warm <name>` or `POST /api/tenants/<name>/warm` — one relayed POST to the module's own endpoint; `tenant_unreachable` means it is not running |
| `400 tenant_url_refused` on register | the URL names a host this server will not call | loopback, a tailnet address, or add the host to `tenants.allowed_hosts` |

## The server is up but wedged

The watchdog on `:1235` answers when the server does not: `sfctl recover --restart` (or `POST
http://127.0.0.1:1235/restart` with the API key or PIN) kills the process tree and — unless a live
tray launched the server, in which case the tray does it — spawns the replacement. Exactly one
process respawns (D28). The watchdog's read-only diagnostics are on the same command and
are the right first move: `sfctl recover --gpus`, `--logs <n>` (add `--log-model <id>` for
one model's log) and `--config`. Then `--kill <model>` or `--nuke` to free VRAM without a
full restart.

The watchdog's `/mcp` and `POST /restart` demand a credential whenever **either** the API key
or the MCP PIN is set — the shipped default (PIN only, no key) included — with the same
wrong-credential lockout as the main app (D44) and `?pin=` refused. Only `GET /health` is open.
Verified 2026-08-26: an unauthenticated call to a destructive watchdog tool from off the box is
a 401, and `tests/unit/test_watchdog.py` pins it.

Re-verified 2026-09-04 against the code as it stands, so this is no longer a claim resting on a
one-off probe. Both `X-MCP-Pin` and `X-StudioForge-Pin` are accepted, credentials are compared in
constant time, a PIN in the query string is refused outright (D44), a non-ASCII credential byte is
a 401 and not a 500, and a rotated key takes effect without a restart. Pinned by
`tests/unit/test_watchdog.py` (unauthenticated 401, wrong key 401, key rotation, both PIN headers,
`?pin=` refused) and `tests/unit/test_api_hardening.py::test_the_watchdog_also_refuses_a_pin_in_the_query_string`.
No code change was needed.

## Restarts and who brings it back

| You started it with | Restart from GUI/API/MCP does | Crash does |
| --- | --- | --- |
| the tray (`launchers\StudioForge Tray.bat`, autostart) | server exits 75, tray respawns, no crash counted | tray respawns (3 attempts within 60 s, then "Crashed — see the logs folder") |
| `studioforge serve` / `launchers\Start StudioForge.bat` | watchdog kills and respawns | watchdog does **not** auto-respawn (by design); relaunch |
| systemd | watchdog kills and respawns | `Restart=on-failure` in the unit |

## Downloads

* **`failed` with `gated or private`** — open the model page, accept the licence, set `hf.token`
  (Settings > Downloads), Resume. Not retried on its own.
* **`not enough disk space on <drive>`** — refused up front with the shortfall; free space or move
  `models.dir`, then Resume. A transfer that hits ENOSPC keeps its `.part` and says the same.
* **`could not be moved into place`** — the file is complete and verified; a loaded model has the
  destination open (Windows). Unload it, Resume: it is published without re-downloading.
* **Resume after a crash** re-verifies the `.part` and continues from where it stopped; a complete
  `.part` is published without a request (D24).
* **`downloads cannot start from this process`** — this is a secondary instance; queue it on the
  primary (`instance_holder_pid` in `/health`).

## Security

* The defaults bind `127.0.0.1`, so nothing off the machine can reach the gateway. To serve other
  machines, create an owner account and scoped keys on Settings > Accounts and keys (or
  `studioforge keys create`); the *Sign-in for other computers* row of the checklist in Settings > About and updates is red while a
  network bind has neither. `server.api_key` and the MCP PIN are deprecated.
* Without a key, routes that change the box are only accepted from the machine itself, or, for an
  existing pairing, with the legacy MCP PIN (`403 remote_admin_requires_credential` otherwise) — D32. "The machine itself" means a
  loopback peer whose browser `Origin`, if any, is this server's own host and port: a page from
  another site or another local app is refused even from `127.0.0.1`, and so is the panel on
  `:8080` for a LAN viewer. A `403` on a loopback request is therefore a cross-site page, or a
  reverse proxy rewriting `Host` — the log line names which.
* The MCP path is under the same rule: with no key, every tool call from off the box needs a key (or
  the legacy PIN) even with `mcp.pin_required: false`; `GET /api/mcp/info` reports the `pin_required` a caller is
  really held to.
* If you still use the legacy PIN, it is in the startup banner and `studioforge config` on the box;
  **Make a new PIN** in Settings > Accounts and keys rotates it after a leak. Prefer a scoped key
  per agent. Send either as `X-MCP-Pin` or the bearer token. `?pin=` in the URL
  is refused: a URL lands in proxy logs, browser history and shell history.
* Wrong credentials are rate-limited. Three free attempts per client address, then a doubling
  lockout (1s, 2s, 4s … capped at 5 minutes) that clears after 15 quiet minutes or on any
  success. A locked-out caller gets `429` with `Retry-After`. The main server and the watchdog
  count separately, so neither door can lock the other.
* Vision requests never fetch an image from loopback, link-local, private, ULA or CGNAT space
  (`100.64.0.0/10`, the tailnet) unless `gateway.allow_private_image_hosts` is on.
* **A model a GPU lease holds is not a stranger's to unload** (D55). `POST /api/models/{id}/unload`,
  `unload-all` and `/restart` answer `409 lease_conflict` naming the lease when it names the model or
  the model sits on its cards, unless the caller is an admin (this machine, the PIN, or a key-bearing
  request) or the holder with proof: `X-SF-Client` matching the lease's `holder_family` **and** either
  the request comes from the address the lease was registered from, or it carries the lease's own
  `vacate_token` in `X-SF-Vacate-Token`. The label alone is not enough -- a LAN peer that merely
  spells the holder's name is a stranger. The panel and `sfctl unload` are the operator's and pass.
  Release the lease (`DELETE /api/leases/{id}`) or wait for it to idle out; the sweep's own unloads
  are never refused.
* **What an open install shows a remote reader is shaped, not closed** (D55). `GET /api/logs`,
  `/api/logs/models/{id}` and `/api/vram/holders` answer a caller that is not an admin with paths
  reduced to basenames and every foreign command line removed, and say `redacted: true`; the same
  request from the box, or with the PIN/key, is verbatim. The panel's Settings > Notices and logs page is local-only on an
  open install. The child's launch line is redacted wherever it is written, so a key in
  `extra_flags` never reaches a log. An unhandled 500 hands the caller `ref=<8 hex>`; grep the
  server log for that reference to find the exception text.
* **The watchdog fails closed** (D55). With neither `server.api_key` nor a PIN configured, `:1235`
  accepts management requests (and `POST /restart`) only from the machine it runs on -- a LAN peer
  gets `403 remote_admin_requires_credential`. `GET /health` stays open for liveness, but a remote
  poller with no credential sees the verdict fields only (`redacted: true`); send the PIN or key to
  see `config_path` and the children. `kill_model` refuses an ambiguous name (`ambiguous_model`)
  rather than killing every match.
* The control panel refuses to be framed (`X-Frame-Options: DENY`, `frame-ancestors 'none'`) and its
  socket.io control channel refuses a foreign `Origin` over long-polling as well as WebSocket (D55).
  A `403 cross_site_control_channel` in the log is a page on another site trying to drive the panel,
  or a reverse proxy rewriting `Host`. The panel's session cookie is signed with a random secret
  persisted at `<data_dir>/gui_secret`; delete the file to invalidate every session.

## Where the logs are

`<data dir>/logs/studioforge.log` (server), `logs/models/<model>.log` (each child's stdout/stderr,
the engine's own words), `logs/watchdog.log`, `logs/tray-server.log` (a tray-launched
server's console). `GET /api/logs?n=500` tails the in-memory ring buffer; the watchdog's
`tail_logs` reads the files even when the server is down. Secrets (`server.api_key`, `hf.token`,
`mcp.pin`) are redacted in every log line and every config dump.

The three files rotate at `logging.file_max_mb` (20 MiB) and keep `logging.file_backups` (5)
copies, named with the rotation time: `studioforge.20260923-210507.log` (D69). The server rotates
`studioforge.log` and the watchdog rotates `watchdog.log`. The tray, the CLI commands and the stdio
MCP server append a record at a time to `studioforge.log` and never hold it open. The tray rotates
`tray-server.log` only when it starts a server, because the running child writes it through an
inherited handle. On Windows, a file another process holds cannot be renamed. The rotation then waits
(`log rotation deferred ...` in the file itself, retried every 5 min), and nothing is lost.
A model's log follows the same two settings, but rotates only when the model is next started (D99).
`tail_logs` reaches into the newest copy when the live file is short. `file_max_mb: 0` never
rotates. Both keys take effect at the next restart.

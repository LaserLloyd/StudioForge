# Changelog

StudioForge is semantically versioned since 2.0.0 (see [`docs/RELEASING.md`](docs/RELEASING.md));
releases before that were calendar-versioned (a major, then the release date: `1.26-09-23`,
`1.26.9.23` in the wheel metadata). Every change of substance is a numbered decision in
[`DECISIONS.md`](DECISIONS.md), with the measurement behind it, so this file lists the releases and
the decisions each one carries rather than repeating them.

To see what a running server includes, ask it: `GET /api/capabilities` lists every decision number
the build implements, and the `build` field on `/health` names the exact commit.

## Unreleased

### Fixed

- **The monitor reports a model that crashed and was started again,** and checks one whose `/slots` has never answered.
- **Planning ahead, after a review (D116).** A pause that names no cards counts for all of them in automatic placement and `move_to`. Extending a
  booking that has not begun counts from its start. Infinite numbers are refused instead of breaking the next reply. `sfctl reservations set`
  repeated with another `--class`, `--min-free`, `--memory` or `--in` makes another booking. Zero memory or duration is accepted.
- **Windows: a fault of the accept that lasts no longer takes a processor for itself,** and clients that vanish no longer log a traceback each (D117).
- **A stop closes the broker's database also while programs keep calling on a slow disk.** Once the server stops, later callers are turned
  away at once instead of queueing for the lock that the stop needs.
- **Windows: one connection that broke off at the wrong moment closed the API port until a restart (D117).** The process, the panel and the
  watchdog went on, and every program was refused. The server and the watchdog now go on listening.

### Added

- **One plan for the GPUs (D116).** `sfctl plan` and `GET /api/broker/v1/plan` show, card by card, who has it until when, what is booked
  next, which program is on a card without a lease, who waits, and the system memory that is promised. A program can ask for what it
  needs (`class_keys`, `count`, `min_free_gib`) and say how long it will take; a reservation can start later and name a number of cards
  instead of card numbers. With the new setting `leases.plan_ahead` (off by default) automatic placement keeps away from booked cards
  while others are free, and a program that is asked to leave a card is told which free card fits it (`move_to`).
  The Status page shows the same plan, agents read it with the MCP tool `gpu_plan`, and the tenant package's fake broker serves it.
- **Programs learn that a disk is almost full (D116).** Below 20 GiB (`disk_low_gib` of the broker's policy) every reply about a lease
  says so (`disk_low`), the event `disk.low` goes out and the plan marks the disk. Nothing is refused because of it.
- **Curated model defaults (D115).** A model without saved settings starts with the default for it, if there is one: the
  maker's recommended samplers and context, and a cache, slot count and micro-batch chosen to fit the cards. They
  can be made for certain cards (`2x RTX 5090`), one for each set. The first: Qwen3.8-Flash-Next IQ3_XXS on two RTX 5090s, and
  Muse-Glimmer 1.5 30B on a pair (Q8_0) or on one card (INT4), each with 262,144 tokens. Agents can read, check, measure and add defaults with
  `model_defaults`, `set_model_default` and `verify_model_default` (`/api/model-defaults` in the API). Saved settings always win.
- **Tested configurations (D114).** The Models page has a second list, **Tested**: every setup that was benchmarked here,
  with its context, slots, cache type, cards, memory use, prompt and generation speed and time to first token. It follows the
  library: a run adds to it, and a removed or replaced model leaves it. The same list is `GET /api/tested-configs`.

### Changed

- **The panel's Advanced tab is now Settings, and the whole panel is calmer (D113).** Twelve sections named after what you
  want to do, a search that finds a setting by its label, its config key or its old name, rare settings in named
  drop-downs, and one control per setting. A switch or a menu saves when you change it and says Saved; typed values wait
  in one **Unsaved changes** bar with Discard and Save, are kept while you look elsewhere, and a value that cannot be used is
  explained beside its field. Settings that need a restart say so, with **Restart now**. Clear and Make a new PIN first
  say what stops working. Status shows what needs attention first, a model's Load button stays in view, theme and
  language moved to Settings > Appearance, and the panel fits a phone. No setting, default, config key or route changed; old links
  and names still open the right place. [`docs/panel.md`](docs/panel.md) maps every old control to its new place.
- **Test chat draws its text in the browser.** Replies come in steadily: selected text stays selected, code has its colours, a
  Wrap and a Copy button from its first line, tables sort and their columns can be pulled wider. The thinking is one line with its time,
  closed until you open it. A **View** button chooses the text style (Standard or Role play) and how the thinking shows (Collapsed,
  Open or Hidden), and this browser remembers it. A page that is loaded again shows its conversation, and the rest of a reply
  that was still coming. Reasoning in a field named `reasoning` is shown too. The Markdown renderer in Python is gone.
- **The shared look is ThemeForge 2.4.3, updated by one command.** Switches show a tick or a cross, so on and off are clear
  without colour. The copy in this repository holds only the files the panel uses, is checked offline by
  `scripts/themeforge/check.py`, and [`docs/UI.md`](docs/UI.md) says how to change the panel, update the copy and undo it.

### Fixed

- **Copying in the Test chat and pasting a picture there** did nothing when the tab was opened by a click: their page script was added to a page that was there already, and such a script never runs.
- **Models in the Q2_0, Q1_0, PTQ1_0, NVFP4 and F8_E4M3 formats are planned at their real size (D114).** Their tensors
  counted 4.5 bits per weight, so a file that mixes in Q2_0 could be refused although it fits.
- **A restart no longer looks like "no leases" (D111).** Leases come back before anything is answered; until then the lease routes
  and `/api/status` say `503 server_starting`. A lease that ran out while the server was down is kept for 45 s, for its holder to renew. While the lease
  table cannot be read every GPU counts as leased: nothing loads (`503 leases_unreadable`), loaded models serve, and it recovers by
  itself. A damaged lease row keeps its GPUs leased.
  `sfctl leases declare-empty` is the owner's way out.
- **A model load can no longer use up the system's memory (D111).** One that would leave less than `planner.min_commit_free_gb` (4 GiB)
  of commit charge is refused with `507 insufficient_memory`, before anything is evicted.
- **A second instance can no longer share a port on Windows.** Startup now refuses when anything is
  listening on the server, panel or watchdog port on any local address, names the address and process, and
  the listening sockets ask Windows for exclusive use.
- **A lease asked for "until released" is one again.** `idle_ttl_s: null` was replaced by the default, so it ended after an idle hour.
- **Keys and settings can be saved under a folder with an integrity label (Windows).** A mandatory label such as "Low Mandatory
  Level" was read as another account's access, so `config.yaml`, `cli.key` and the watchdog's key list were not written there.

### Added

- **The GPU broker decides (D112).** `broker.mode: enforce`: programs can wait in a queue, and work of a lower priority gives way to a
  higher one: asked first, given its grace, then unloaded, and brought back. Answers to a person are never cut, chat models keep their
  half hour, pinned models stay, and what a benchmark holds or loaded is moved by nobody but the owner unless its client opted in. Old clients keep their
  answers; when they outrank what is in their way, asking again now works. A tenant's memory need counts beside cards. Switched on and
  off at run time (panel, `sfctl queue mode`, API), every decision on record (`/api/broker/v1/decisions`, `sfctl queue why`), a rehearsal
  beforehand (`sfctl queue rehearse`). Contract rc6.
- **A GPU broker, first only watching (D110).** `broker.mode: observe` runs it beside today's lease logic: it decides nothing,
  shows cards (also memory no lease explains), leases, idle models, commit memory and disks under `/api/broker/v1`, and logs what it
  would have done. Off by default. `docs/BROKER.md` is the contract (`vt.2`: priorities, a queue, notices with grace, reservations), with
  OpenAPI, schemas, a fake broker and a conformance suite; `packages/studioforge-tenant` has its client, `BrokerSession`, which
  speaks today's protocol to a server without it.
- **Several engines side by side (D98).** Keep any number of llama.cpp builds installed, official or custom
  (a fork's release, an archive with its sha256, a build on this machine), with one default. A model uses
  its pin, else a rule, else the default; only a model whose architecture the default certainly lacks may
  use another installed build by itself. Health checks with per-file checksums, removal with reasons,
  pruning, rollback to the previous default. `/api/engines`, `GET|PUT /api/models/{id}/engine`,
  `sfctl engine`, Settings > Engines. `/api/engine/*` is unchanged. New settings `engine.auto_select` (on)
  and `engine.custom_engines` (`local`: only from this machine).
- **A model server that crashes while loading is started once more (D99)**, evicting nothing, and a failure
  says in words what the exit code means, the usual cause and the next step: Logs page, `sfctl logs`,
  `last_failure` on `GET /api/logs/models/{id}`.
- **Verify, tags and notes, disk use (D100).** `sfctl models verify|tag|note|disk` and the model's details.
- **Keys you can replace without breaking a client (D101).** Rotate with an overlap, renew, rename, a notice
  before a key lapses, `GET /api/whoami`, `sfctl keys`, audit filters, a list of locked-out addresses.
- **Notices (D104).** An inbox on the Status page, `GET /api/notices` and `sfctl notices` for things nobody would
  otherwise see in time: a model given up on, a drive gone, low disk space, a key about to lapse, a failed
  check, download or backup. Optionally one webhook.
- **The Keys page (D101)** tests, renews, rotates and revokes, and lists the secrets the server itself holds with
  where they live. `studioforge secrets`, `sfctl keys`.
- **Clean up old engines (D98)** from the panel or with `sfctl engine prune`; it shows first what would go.
- **Usage per key, model and day; settings backup and restore (D102).** `GET /api/usage`, `sfctl usage`,
  `studioforge backup create|inspect|restore`.
- **Notices (D104).** A model given up on, a model drive gone or back, a disk nearly full, a key about to
  lapse, a failed engine check, download or backup, and damaged files: once each, with what to do, on
  Status, `sfctl notices` and `GET /api/notices`, and optionally to one webhook (`notices.webhook_url`).

### Fixed

- Settings backup (D102): one unreadable stored value no longer drops that model's whole row (a
  `replace` restore then deleted it); tags, notes and engine rules are included (format 2, format 1
  still reads); a numeric MCP PIN no longer corrupts the file; a setting changed while a restore was
  previewed is no longer reverted; and an emptied nested config section no longer blocks every
  later settings change.
- An activated engine ran with the previous build's option set until the server restarted (D98).
- Removing an engine compares tags the way Windows does, so `B100` cannot delete the default `b100` (D98).
- Engines are no longer given the credentials in the server's environment (D98).
- A library drive that disappeared emptied the whole model list (D100).
- Deleting a model whose file had just moved to another library drive reported success and dropped its settings;
  it is now refused with `409 model_files_moved` (D100).
- A forced download could delete the old file and then refuse for lack of space (D100).
- The watchdog's `/health` told a right MCP PIN from a wrong one without a lockout (D101).
- Stopping the server during a library scan could end the process with an access violation (D99).
- The audit log's readers stopped at the first rotation, and several changes left no line (D101).
- Three ways of saving the configuration lost settings (D102).
- "No GPU" was decided once per process; model logs never rotated; an unload during a load waited for the
  load (D99).

### Changed

- Deleting a model that is another model's draft, or an adapter in use, is refused with a 409 unless forced.
- A model whose drive is away is `503 model_files_unavailable` before anything is evicted.
- On an install with no credentials, everything a key would need `admin` or `models` for takes a caller on
  this machine, except the residency routes that were open for LM Studio parity (D101).
- A section-shaped `PATCH /api/config` merges into the section instead of replacing it (D102).
- `engine.repo` and `engine.custom_engines` can be changed only from the server's own machine (D98).

### Added earlier in this cycle

- **Monitor catches a run that slowed before it attached; `restart` fix (D97).** On attach the monitor
  reads the run's lifetime speed from llama.cpp (`pre_monitor`, `history_tps`) and raises
  `slow_generation` when a stream runs under half of it with no more streams busy than before. Each
  `slow_generation` says whether memory was fine (`memory_ok`); the new opt-in fix `restart` reloads
  at the same shape for that case, once per run. Found on a live run whose engine stopped reusing
  its compute graph: 15 -> 6 tok/s a stream with both cards mostly idle and nothing raised.
- **Live run monitor (D95), opt-in per load.** `monitor` on a load (`true`, a list of fixes, or an
  object), or `PUT /api/models/{id}/monitor` on a loaded model. Every 5 minutes it reports the live
  total tok/s over all streams and per stream (from `/slots`), VRAM per card against the plan with a
  verdict on the planner for the architecture, how many more slots or how much more context would
  fit, and issues (a full card, an overrun, a lopsided split, collapsed generation, a restart).
  `drop_slots` / `drop_context` / `add_devices` fix an over-burdened run on their own, each only when
  named. `GET /api/monitor`, `GET /api/models/{id}/monitor`, MCP `monitor_status` / `set_monitor`,
  `monitor_issues` on `/health`, every check in `logs/monitor.jsonl`.
- **Looped models split correctly (D95).** `inkling2_loop` models put every layer on the first card
  under a 50/50 split (llama.cpp splits against the unrolled layer count); the split is now rescaled
  so weights and cache really land where the planner put them. Running the whole loop on one card is
  faster again but opt-in (`planner.loop_contained_split`) until its compute buffer is budgeted.
- **`sfctl` reads and steers the GPU queue** of a server with the broker (`vt.2`): `queue`,
  `reservations`, `priorities`, `whoami` and `audit`, and a queue section in `sfctl status`. Against a
  server without `broker_v1` in `/api/capabilities` the old commands are unchanged and the new ones say
  that there is no queue.
- **GPU vs host bytes per model (D94).** `GET /api/models` rows and the plan answer carry
  `gpu_bytes` / `cpu_bytes`, so a client sizes placement from what reaches the GPUs instead of the
  file size (the n-gram lookup table of a Qwen4-35B-A3B is 20 GiB of host memory). Capability
  `resident_weight_bytes`.
- **Pick a download exactly.** `POST /api/downloads`, `POST /api/v1/models/download`, the MCP
  `download_model` tool and `sfctl download` take `file` (a repo path, or a unique basename) or
  `group_id` as an alternative to `quant`. The answer names the registry id the finished model will
  have (`model_id`) and the file names it will be stored under (`dest_files`).
- **GGUFs in a folder of their repo can be downloaded.** A single file, or one complete shard set in
  one folder, is stored flat in `publisher/repo/` under its basename; every path segment is
  validated and the destination must stay inside the model directory. The repo listing reports
  `in_subfolder`, `dest_files` and the reason for a refused layout, and the panel offers the allowed
  ones instead of greying them out.
- **Leftover download files can be listed and removed remotely** (admin):
  `GET /api/downloads/leftovers` and `DELETE /api/downloads/leftovers?confirm=true` (stale
  `<name>.gguf.part` and `<name>.gguf.corrupt-<timestamp>` files no download row owns), and
  `sfctl downloads leftovers [--delete --yes]`. Refused with `503 leftovers_unavailable` on a
  secondary instance and before the queue has loaded.
- `sfctl downloads list|pause|resume|cancel`, `sfctl download --wait [--timeout S]` (with `--json`:
  block until the files are finished or paused, print the final state; exit 7 when it did not
  complete, 8 on timeout, 9 when the server could not be polled after retries), and the MCP tools
  `list_downloads` and `cancel_download`.
- `studioforge get` takes `--file` and `--group-id` too, and stops waiting on a paused download.
- Download progress rows carry `sha256` and `verified` (`"sha256"`, `"length-only"`, or `null` until
  the file is finished), so a remote caller can see whether a file was hash-checked. `verified` is
  stored with the row (database migration 014) and survives a restart.
- **`server.min_password_length`** (default 10, range 4 to 128): the shortest password a new
  account password may have, read by account creation and password changes everywhere (API, CLI
  `users create|passwd`, the panel's Accounts & keys page, the setup wizard, `RESET_LOGIN`) and in
  their prompts and messages. Existing passwords are not re-checked and API keys keep their
  16-character minimum. Below 10 is meant only for a server nobody outside a trusted network can
  reach: `studioforge doctor` warns (`auth.short_password_minimum`), and a running server accepts a
  change only from this machine with an admin credential; the MCP `set_config` tools, the watchdog
  and the MCP PIN get `403 local_only_setting`. Unchanged behaviour at the default.

### Changed

- **A quant label two download options share is refused** with `400 ambiguous_quant`, listing each
  option, instead of silently taking the first, which could fetch the wrong model. Pass `file` or
  `group_id`.
- **Deleting a model's files reports what really happened.** `DELETE /api/models/{id}` answers 200
  only when every path went, and `500 delete_incomplete` with `removed[]` and `failed[]` (path and
  reason) otherwise; a file the OS kept locked was logged and still reported as removed before.
  `sfctl models delete` exits non-zero in that case. With `delete_files` the model's leftover
  `.part`/`.corrupt-*` files, its finished download rows and its emptied `publisher/repo` and
  `publisher` folders are removed too.
- Deleting a model that a standing GPU lease names is refused with `409 model_leased`.
- A download whose destination is already taken (two of its files share a name once stored flat,
  another live download writes it, or a repo-folder file finds a file there that no hash proves to
  be the same) is refused with `409 dest_collision` before anything is queued or moved. Repository
  paths that would share a stored name without a matching published sha256 are refused in the repo
  listing. Concurrent download requests are checked one at a time.
- **A download may land in any configured model directory.** The resolved destination must be
  inside `models.dir` or one of `models.extra_dirs`; before, a publisher folder linked into an
  `extra_dirs` library was refused like a link to anywhere else.
- Deleting a model's files while a queued, running or paused download writes one of them (or
  another shard of its set) is refused with `409 download_active`. The panel's delete now takes
  the same path as the API, so it refuses leased models too and removes the finished download rows.
- A `group_id` two download options share is refused with `400 ambiguous_group_id`, and a download
  can no longer be queued under a group id that holds another download's rows
  (`409 download_group_conflict`).
- **Security hardening (D93).** `POST /api/downloads` fetches a vision projector only with
  `include_mmproj: true` (the CLI, sfctl, the setup wizards and the LM Studio route ask for it, so
  they behave as before); `revision` (a 40-hex commit or `main`; `studioforge get --revision`,
  `sfctl download --revision`) pins the commit, and every download now fetches its files from the
  commit its listing named (`revision` on the answer and the rows; migration 015). `GET /api/models`
  rows carry `file_integrity[{file, role, sha256, verified, revision}]`. A queue must leave the
  larger of 10 GiB and the new `models.download_min_free_gb` free (`insufficient_disk`). A model
  whose embedded chat template exceeds 256 KiB is refused at load (`400 chat_template_too_large`)
  unless it has a template override; the GGUF reader caps metadata at 65,536 keys and 16 MiB per
  string; override templates are parsed in Jinja's immutable sandbox. A new `models` key scope
  (`keys create --scope models`, tokens `sf-m-`) is `inference` plus the download queue and nothing
  else `admin` may do (migration 016 widens the key table; existing keys are unchanged).

### Fixed

- **Qwen4 (qwen4exp) loads planned at their real size (D96).** The planner now counts the MTP layer's
  cache, the indexer key in every cache cell, and the indexer's score buffers, which grow with the total
  context on every card. 1M context x 8 slots on the 5090 pair was planned at 48.8 GiB and needed about
  60; it now plans 61.9.

## 2.4.0

### Fixed

- **A load that runs over its plan into a card's headroom is stopped, not served (D92).** When the
  measured VRAM exceeds the plan by more than the 5% bar and leaves a planned card below its
  headroom, the load is unloaded and answered `507 insufficient_vram` (`details.reason:
  post_load_overrun`) with the numbers and a hint to drop one parallel slot. Before, it was served and an over-full card
  could slow it to a crawl without any error. `planner.post_load_headroom_check: false` restores the
  old warn-and-serve behaviour.
- A GGUF file is labelled by its last quant token, so a model whose name carries its own precision
  (`...-BF16-...Q8_0.gguf`) is labelled `Q8_0` and `--quant Q8_0` finds it.
- **A fresh install resolves dependency versions the server is tested with.** `nicegui` is capped
  below 4 and `typer` below 0.29: with the newest releases a fresh `pip install -e .` got a panel
  whose pages no longer render as tested and a CLI-docs generator that fails
  (`'TyperArgument' object has no attribute 'type'`).
- **gpt-oss multi-turn chats no longer end in HTTP 500 "does not match the expected peg-native
  format" (D82).**
  - **Cause:** under the `--reasoning-format none` default, the engine returned harmony channel
    markup in `content`. Clients sent it back as history, and a few turns in the model wrote replies
    the engine's parser rejects.
  - **Fix:** harmony models now extract their analysis by default (`deepseek`), and harmony markup
    in assistant history is cut back to the answer before it reaches the engine.
- An `array` tool parameter with no `items` no longer crashes chat templates that index
  `param_spec['items']` (gpt-oss's did, before any token). It is sent on as `items: {}`.
- gpt-oss is planned as the engine runs it, with every other layer sliding-window: its KV estimate
  is about halved (the old one was 27-33% too high), and it no longer gets a `--cache-reuse` the
  engine refuses.
- **Review fixes for 2.3.0 and D82** (an independent code review of the deployed build):
  - `server.behind_proxy` and `server.allowed_hosts` now take effect as soon as they are saved
    (before, the reply said no restart was needed but the running server kept the old values).
  - A redacted placeholder (`redacted:...`) can no longer be saved back as a secret. Sending a whole
    section from `GET /api/config` back unchanged is refused with a message naming the field.
  - Behind a proxy with an owner account but no keys, the panel now asks for the owner's sign-in
    instead of becoming read-only for everyone; the doctor's advice says so.
  - The non-loopback bind rule and the 16-character key minimum now apply to every config edit
    (section form, MCP, watchdog, setup wizard), not only to dotted `PATCH` keys.
  - The watchdog's detailed `/health` follows the same Host and `behind_proxy` rule as the gateway.
  - The self-signed certificate and key are read while the folder lock is held, so a concurrent
    regeneration cannot pair a new key with an old certificate.
  - An `allowed_hosts` entry written with a scheme and no port (`http://name`) matches any port.
  - Support bundles mask Windows home paths regardless of case; owner-only secret files are
    verified after every permission change; legacy key prefixes from before 2.3.0 are scrubbed.
  - MCP `update_engine` refuses a tag with no prebuilt download before installing anything (it
    could start a full source build), and smoke-tests and activates the build it actually installed.
  - The companion finds the watchdog on its configured port (1235 by default, or what the server
    reports), not at the gateway port + 1.
  - `/v1/messages` and `/v1/responses` stream sequential tool calls live again; only genuinely
    interleaved calls are buffered.
  - The gpt-oss history repair only touches real harmony structure; prose that mentions the control
    tokens is kept as written.
  - Chat-template overrides accept `{% break %}`, `{% continue %}` and `{% generation %}` like
    Hugging Face, and are written only after every check passes.
  - The panel's reasoning-format hint shows the gpt-oss default.

### Added

- MCP `get_model_template` / `set_model_template` (admin): read a model's chat template with
  diagnostics for known failures, upload an override, set or clear its reasoning format.
- MCP `check_updates` / `update_engine` (admin, `confirm=true`): ask for a newer official prebuilt
  llama.cpp build to be installed and smoke-tested, and with `activate=true` used for new loads.
- 29 management MCP tools (39 with the watchdog's): `renew_lease` and `touch_lease` (D87).
- D90: StudioForge answers as a superset of stock `llama-server` b12110: `GET /models`,
  `POST /models/load` (`?dryRun=true`) / `/models/unload`, the native `/props`, `/slots`,
  `/tokenize`, `/detokenize`, `/apply-template`, `/completion`, `/infill`, `/embedding`,
  `/reranking` (model chosen by body `model`, `?model=` or `X-SF-Model`), KServe `/v2/health/*`,
  `/health.product`, a public `GET /api/capabilities?brief=true`, `Server` / `X-Request-Id` /
  `X-SF-Model` / `X-SF-Engine` headers (`server.identity_headers`), and RFC 9457
  `application/problem+json` on management routes when asked for by `Accept`.
- D89: GPU records carry the NVIDIA GPU Feature Discovery names (`uuid`, `product`, `memory_mib`,
  `compute_major`, `family`, `pci_bus_id`, ...) and `studioforge.class_key` (`sm_120-32g`); group
  cards by `class_key`, never by name. `/metrics` adds `hw_gpu_memory_*`.
- D88: plan and fit bodies say how much room a load leaves (`needs_bytes`, `usable_bytes`,
  `margin_bytes`, `alternatives`, `max_parallel_that_fits`).
- D87: lease records carry the Kubernetes Lease names beside the old ones; `PATCH
  /api/leases/{id}` renews; `lease_id` on the load routes binds a load to a lease you hold;
  `devices: "auto"` takes `count`.
- D85: a no-GPU staging mode for development (`engine.stub` with the fake GPU probe).
- D91: several instances of one model under GPU leases (`X:2`, `X:3`, or `X@<tag>`), each on its own
  cards with its own context and slots; leases record the `X-SF-Client` label they were taken with.
  See [`docs/MULTI-INSTANCE.md`](docs/MULTI-INSTANCE.md).
- Every 401, 403 or 429 from the auth layer is logged as `auth refused` with the code, peer, path and
  client label (never the credential), at most one line per address and code every 10 s.

### Changed

- D87: **releasing or expiring a lease unloads the idle models it names.** Send
  `DELETE /api/leases/{id}?unload=false` (MCP `release_gpus(unload=false)`) to keep them. A grant
  keeps a resident copy of a named base instead of evicting it and lists `evicted` and `adopted`;
  no other load may evict a model a lease names. 409 lease refusals keep `error.code:
  lease_conflict` and their words and add `error.studioforge.code`. `POST
  /api/leases/{id}/touch` is a deprecated alias (`Deprecation` header). The deprecated routes,
  lease fields and error envelope, each with its replacement, are listed in
  [`docs/MIGRATION.md`](docs/MIGRATION.md); none has a removal date yet.
- The tenant SDK (`studioforge-tenant`) renews with `PATCH /api/leases/{id}` and falls back to the
  touch route when a pre-2.4 server answers 405.
- D88: load-recommended prices the walk with the same measured (D51) correction as the load, and
  steps down one slot once when the real load is refused. `estimate_bytes.total` from
  plan-recommended is now the corrected total (`formula_bytes` is the old figure). Schema 11 adds
  the card class, split mode and file size to the D51 observation key; older rows still match.
- D86: a virtual copy no longer takes its base's short aliases; a virtual id that collides with any
  id or alias is refused (409 `model_id_conflict`); deleting or re-creating a resident copy, or its
  base, is refused (409 `model_loaded`); `POST /api/virtual-models` takes every launch setting.
- D89: the speed estimate of a card the name table does not know uses its measured bandwidth, then
  its class; a 48 GB card is no longer priced as a 5090. `hardware_modes` adds a mode per card
  class.
- D90: the old `/api/models/{id}/load|load-recommended|unload|plan|plan-recommended` routes carry
  `Deprecation` and `Link` headers; they keep working.
- D91: **a second holder never replaces the first.** Leasing, or binding a load to, a model another
  holder already holds gives you your own copy on your cards; theirs is never moved or unloaded.

## 2.3.0

### Changed

- **Licence: MIT-0 (MIT No Attribution), author Laser Lloyd.** Repository, both packages, SPDX
  metadata, image label and winget manifest.

### Security

- Same-machine admin trust now requires a loopback `Host` (or `server.allowed_hosts` / a configured
  CORS origin), closing the DNS-rebinding shape (#4). New `server.behind_proxy` turns the shortcut
  off for proxied deployments, with a `doctor` warning (#5).
- Legacy `server.api_key`: redaction no longer shows plaintext characters, a 16-character minimum
  applies on write, and legacy-key adoption is cached (#7, #34).
- MCP policy fails closed when an HTTP call carries no readable headers (#33). `PATCH /api/config`
  refuses a non-loopback bind without an admin credential (#35). `GET /logout` no longer signs out;
  unknown mutating `/api/v1/*` routes need admin (#17).
- Self-signed TLS: SANs are loopback plus configured bind hosts, regeneration only on expiry,
  missing bind host or key mismatch, under a cross-process lock with an atomic pair write (#6, #37).
- STRICT_GPU normalises quoted and Unicode-dash flags and strips the HIP/ROCR/Vulkan visible-device
  variables (#8). Support bundles mask escaped home paths, peer addresses and `owner:` actors, and
  Windows secret files are restricted before they are written (#9).

### Fixed

- Interleaved streamed tool arguments are buffered per index, not dropped (#32). Route labels use the
  matched route template (#36). `fix`/`docs` now ride on framework 404/405, MCP, watchdog and SSE
  errors (#14). Capability registry covers every route, with cross-checks (#15). Dead settings
  removed or wired, ranges added (#16). `sfctl` derives the watchdog URL from the gateway port (#11).

### Panel

- Enter-to-submit, `aria-live` status text and contrast fixes (#12); en/ja catalogue wired for the
  navigation chrome with a language switch (#13). Docs swept for the four-tab panel and scoped keys (#10).

## 2.2.0

### Changed

- **The control panel has four top-level tabs: Status, Models, Test Chat and Advanced.** The eleven
  sections of 2.0.x are folded into them; nothing was removed, every control is reachable
  (`docs/panel.md` has the control-by-control map, with screenshots). Presentation only: no
  API, MCP tool, CLI command or setting changed, and every button calls the function it called before.

  | 2.0.x | 2.2.0 |
  |---|---|
  | Overview | **Status**: health and boot phase, every GPU with what is on it, loaded models (busy or idle, tok/s), active requests, engine, version and build, uptime. Quick actions: Unload, Open in Models, Open logs |
  | Models > Library | **Models**: one searchable table with All / Loaded / Downloads chips, per-row state (idle, loading with progress, loaded, error with its code), and a details drawer per model |
  | Models > Download | **Models**: the Downloads chip (queue, disk line) and Add model (Hugging Face repo id, link or search) |
  | Models > Chat | **Test Chat**: unchanged chat, plus Copy as curl and Load options (the same drawer) |
  | Serving | Advanced > Serving & network |
  | Placement | Advanced > GPUs & placement (and Peers) |
  | Users & Keys | Advanced > Accounts & keys |
  | Engines | Advanced > Engines (now with Restart engines) |
  | Integrations | Advanced > Integrations |
  | Logs & Metrics | Advanced > Logs & metrics |
  | Diagnostics | Advanced > Diagnostics (now with the readiness checklist) |
  | Updates | Advanced > About & updates |
  | Advanced | Advanced > Config |
  | Overview buttons Restart server, Unload all | Advanced > Watchdog & recovery (new page, with the watchdog's settings) |
  | Library row buttons (load, unload, pin, test, benchmark, delete, edit) | The model's drawer |

- **The Models drawer loads with the planner's recommendation.** GPUs, context and KV type are
  pre-filled from the catalog's recommended `load_args`; the per-GPU VRAM bars and the fit verdict
  (`plan_preview`) are drawn before the Load button is pressed and update as the fields change, so
  nothing is loaded to find out. An "Advanced options" expander and "All settings…" keep the full
  three-tier dialog one click away.
- Old links keep working: every `?tab=` and `?section=` name from 2.0 and 2.0.x answers with a `307`
  to its new place (`/?section=Advanced&page=serving`), keeping `repo`, `quant` and `model`. The
  Hugging Face button's `?tab=download&repo=owner/repo` still opens the quant picker. Tabs and Advanced
  pages are built the first time they are opened, so a closed page no longer runs polling timers.
- `docs/panel.md`; README screenshots regenerated on the Glacier theme from a scratch rig
  (`scripts/panel_demo.py`, `scripts/capture_panel.py`: fake GPUs and models on ports 18080-18199, no
  GPU, no live data). The capability registry names the new panel locations.

## 2.1.0

New commands, so a minor version. Nothing is removed or renamed; no route changed.

### Added

- D81: **account management from the CLI.** `studioforge users list | add <name> | passwd <name> |
  delete <name>` (`add` is the old `create`). Passwords come from `--password-stdin`,
  `--password-env VAR` or a hidden prompt, never from an argument. `delete` asks first (`--yes`
  skips it), ends that account's panel sessions, keeps API keys, refuses a deletion that would
  leave no enabled account and no active admin key unless `--force` (new error code
  `last_account`; even forced, a running network-bound server keeps requiring a credential,
  remembered in `<data>/.had-owner`) and promotes the oldest enabled account when the owner is
  deleted.
- D81: **lockout recovery without a working login.** Put a file named `RESET_LOGIN` in the data
  directory and start the server: empty = a generated password for the owner, `name` = a generated
  password for that account, `name:password` = that password. The account is created if missing. The
  file is deleted before anything changes, so it can never replay; a generated password is written
  to `RESET_LOGIN.password` (owner-only) and never logged. Read once, by `serve`, at start: no route
  or tool can trigger it. README "Accounts and lockout recovery" has the commands for Windows, macOS,
  Linux and Docker.
- D81: `studioforge config check` validates `config.yaml` exactly as `serve` will load it, names every
  key that is wrong (and `config.yaml.bak` when one exists), writes nothing, exits 1 on a problem.
  `studioforge config` and `config --path` are unchanged.

### Fixed

- D81: **the CLI acted on the wrong data directory.** With no `--config`, `SF_CONFIG` or `SF_DATA_DIR`,
  `users`, `keys`, `doctor`, `migrate`, `support-bundle` and the other CLI commands silently used
  `<checkout>/data` (or the platform directory) even when the installed service ran from a data
  directory named only by its Startup launcher, systemd unit or `local-env.bat`: a password reset
  "worked" on an empty database. They now find the installed launcher's data directory (a running
  instance's wins), and every command that manages credentials or touches the database prints
  `studioforge: acting on <dir> (from <source>); database <path>` on stderr first. A launcher for a
  different Python environment, or a data directory owned by another user, is never adopted: the
  command prints where it is (with the `sudo -u <owner> env SF_DATA_DIR=...` form) and asks for
  `--config`. `server`, `setup` and the model commands, the server, the tray and library callers
  resolve the directory as before; `SF_NO_INSTALL_DISCOVERY=1` turns the lookup off. Scripts that parse `--json` output must read stdout only (the line is on stderr).
- D81: **the panel could save a configuration `serve` refuses to start on** (`server.cors_allow_credentials:
  true` with `server.cors_origins: ['*']`). `Config.save()` now validates the whole configuration
  before writing and rejects with the validator's own message and writes nothing; the same wording
  reaches the panel's notification, `PATCH /api/config`, the MCP `set_config` tool and the watchdog
  editor. When a saved file is invalid, `serve` exits 2 naming the key and `studioforge config check`.
- Known and not fixed here: a restart-required key saved to `config.yaml` is not applied to the running
  config, so a later unrelated save from the panel writes the old value back (D81, "Not done").

## 2.0.1

### Fixed

- D80: the tenant side of the VRAM protocol no longer needs an `admin` key. `POST /api/leases`,
  `POST /api/leases/{id}/touch`, `DELETE /api/leases/{id}`, `POST /api/tenants/register` and
  `DELETE /api/tenants/{name}` are `inference` scope (were `admin`, so SpeechForge and an image-generation tenant,
  which hold `inference` keys, got `403` taking a lease). Each lease and registration is bound to the
  key that created it: another `inference` key cannot renew, release, re-register or deregister it
  (`403 permission_denied`); an `admin` key still can. Warming a tenant stays `admin`. Schema 10 adds
  `gpu_leases.holder_key` (migration 010, backed up first by `studioforge migrate`); a lease taken
  before the upgrade, or with no scoped key, has no key owner: an `admin` caller, or its holder's D55
  proof (its `X-SF-Client` label from the address it was taken from, or its own vacate token), may
  release it -- so a tenant's boot-time `release_stale` still frees its own pre-upgrade lease. A lease
  whose key was since revoked falls back to the same proof, and so does re-registering a tenant
  whose registering key was revoked.
- D80 (review): the MCP `release_gpus` tool (`inference` scope) applies the same ownership rule as
  `DELETE /api/leases/{id}`; the D55 unload waiver no longer accepts "same peer + label" for a lease
  a live key owns (every tenant on the rig is a loopback peer); and a lease `vacate_url` sent by a
  non-admin caller must name a loopback, tailnet or `tenants.allowed_hosts` host
  (`400 tenant_url_refused`), like a tenant URL.

## 2.0.0 (unreleased; branch `refactor/prosumer-2026`)

The first release on the new version scheme: `2.0.0` follows `1.26-09-23`, and the updater orders
the two schemes correctly (`tests/unit/test_version.py`). The `build` field tells commits apart.

- D71: a MoE's compute term is sized from the weights that run.
- D72: two slots over one KV pool; context checkpoints become settings.
- D73: host-resident tensors are not charged to a GPU.
- D74: an MTP draft head can be attached by file.
- D75: one auto-unload timer for every model whose duration nobody stated.
- D76: `load-recommended` honours the saved placement; a refusal walks down to a window that fits.
- D77 to D79: the VRAM Tenant Protocol (`vt.1`), the tenant registry, `devices: "auto"`, and the
  `studioforge-tenant` SDK ([`docs/TENANTS.md`](docs/TENANTS.md)). StudioForge never starts or
  stops a tenant.
- LM Studio compatibility ([`docs/API.md`](docs/API.md)): the native v1 REST API under `/api/v1`
  (`GET /models`, `POST /models/load` and `/unload`, `POST /models/download` with
  `GET /models/download/status`; `POST /chat` answers `501 not_implemented`), Anthropic-compatible
  `POST /v1/messages` (streaming, tools, images; `x-api-key` and bearer both work), and a stateless
  OpenAI `POST /v1/responses`. Per-request `ttl` and `priority` behave identically on all of them.
  New error codes: `not_implemented`, `unsupported_parameter`, `instance_not_found`,
  `download_not_found`. Wire fixtures in `tests/fixtures/lmstudio/` (derived from LM Studio's docs,
  not captured), an offline suite in `tests/unit/compat/`, and an opt-in `tests/compat/` suite for a
  running test instance.

- GUI theme: ForgeUI 1.2.0 (the ThemeForge bundle; was a ThemeForge-labelled UnifyingTheme 1.0.0
  copy). The panel now offers the new Slate, High Contrast and High Contrast Light themes beside
  the existing seven (Night Red stays, the other opt-in themes stay out). `gui/theme/` is vendored
  whole by `python -m forgeui vendor` from a per-repo manifest, `forgeui.json`, which is now the
  single place for the picker's themes, the default (`glacier`) and the storage key
  (`studioforge.theme`); the wheel ships a copy beside `gui/app.py`. The `sf-*` helper classes that
  used to be appended into `adapters/quasar.css` moved to an app-owned overlay,
  `gui/overlays/studioforge-extra.css`, vendored as `adapters/studioforge-extra.css` and loaded
  after the Quasar adapter, so `files.json` proves the bundle again. `tests/unit/test_forgeui_vendor.py`
  and a CI step run `forgeui vendor --check`, so the bundle cannot drift. The owner-machine
  registry (`sync_theme.py install studioforge`) is retired; see
  [`docs/DEVELOPMENT.md`](docs/DEVELOPMENT.md#gui-theming). The tailwind adapters are no longer
  shipped (the panel uses Quasar).

Security, MCP hardening, CLI and first-run wizard (refactor workstream W3-SF; the security release
that 2.0.0 carries). Read **BREAKING** first.

### BREAKING

- **All three services bind `127.0.0.1` by default** (`server.host`, `gui.host`, `watchdog.host`; they
  were `0.0.0.0`). A `config.yaml` that already names a host keeps it: `save()` has always written
  every key, so an existing install is unchanged by the new default.
- **A network bind needs a credential.** If any enabled service listens on a non-loopback address and
  no owner account, admin API key or `server.api_key` exists, `studioforge serve` refuses to start
  with `auth_required_for_remote_bind` and exit code 4 (the tray shows "needs setup" and does not
  respawn). With a credential in place every request needs one (`/health` stays public).
- **`server.cors_origins` defaults to `[]`** (was `["*"]`); credentials stay off. A saved `["*"]` is
  kept (and warned about at start), but it no longer lets a web page reach the MCP endpoints, which
  now check `Origin` against loopback plus `cors_origins` and answer `403 origin_not_allowed`.
- **Scopes are enforced.** `read` < `inference` < `admin` per route, by prefix (`/v1/`, `/api/v0/`,
  `/api/v1/` need `inference` to write; the old D32 admin prefix list and every unclassified mutating
  route need `admin`). MCP tools are annotated, and destructive tools need an `admin` key
  (`permission_denied` otherwise).
- **Deprecated, still working:** `server.api_key` (mirrored into the key table as the admin key
  `legacy`; `keys revoke legacy` disables it) and `mcp.pin` (admin on the MCP endpoints only, with a
  logged warning; once any scoped key exists it no longer opens the plain HTTP routes). Both warn in
  `studioforge doctor`. Removal is planned no earlier than the next major.

Migration for an existing user, exactly:

1. Upgrade. Nothing changes if `server.host` was already `127.0.0.1`.
2. If your `config.yaml` has `host: 0.0.0.0` for the gateway, panel or watchdog, the server stops
   with the message above. Either run `studioforge setup` (creates the owner account; choose "my
   local network" to get HTTPS and an admin key), or `studioforge keys create --name admin --scope
   admin`, or set the three hosts to `127.0.0.1` to stay local.
3. If you set `server.api_key`, you can leave everything as it is. When ready, create one key per
   client (`studioforge keys create --name openclaw --scope inference`), switch the clients over, then
   clear `server.api_key` and `mcp.pin`.
4. Clients that call the API without a credential from another machine now get `401`. Give them a key.
5. The database migrates to schema 9 on start (`studioforge migrate --dry-run` previews it; `migrate`
   backs the database up first).

### Added

- Accounts and keys: owner account (argon2id; the hash lives in the secret store, not the database),
  API keys `sf-<r|i|a>-...` (hashed at rest, optional expiry, per-key requests/min, last-used,
  revocation), migration `009_accounts_keys.sql`, `studioforge keys|users ...`, `GET|POST /api/keys`,
  `DELETE /api/keys/{key_id}`, `GET|POST /api/users`, `POST /api/users/password`,
  `GET /api/auth/status`. New error codes `permission_denied`, `api_key_revoked`, `api_key_expired`,
  `key_rate_limited`, `origin_not_allowed`, `auth_required_for_remote_bind`, `invalid_tls_config`.
- TLS: `server.tls.mode` (`off` | `self_signed` | `cert`) with `cert_file` and `key_file`, for all three
  listeners; the self-signed certificate's SHA-256 fingerprint is in `GET /api/status` and the panel.
  New dependency `cryptography` (declared; it was already installed transitively).
- Secrets at rest: `config.yaml` and its `.bak` are `0600` (owner-only ACL on Windows); `hf.token` and
  the owner password hash use the OS keyring when the optional `keyring` extra is installed, else
  owner-only files. New dependency `argon2-cffi`.
- Audit log `logs/audit.jsonl` (append-only JSONL, rotated; `logging.audit_file_max_mb`,
  `audit_file_backups`), `GET /api/audit`.
- MCP: `readOnlyHint` / `destructiveHint` / `idempotentHint` on every tool, per-tool scopes, Origin
  validation on `/mcp` and the watchdog, audit of every mutating call, both protocol revisions
  (`2025-11-25` handshake and `2026-07-28` stateless) covered by tests.
- Operations: `studioforge doctor [--json] [--strict]` and `GET /api/doctor`; `studioforge
  support-bundle` and `POST /api/support-bundle` (credentials removed, grep-tested); Prometheus
  `GET /metrics` (gateway counters plus every loaded model's own metrics); `studioforge migrate
  [--dry-run]`; `POST /api/server/stop`.
- CLI: `setup`, `ls`, `ps`, `load [--ttl --context-length --gpu --preset]`, `unload [--all]`, `get`,
  `server start|stop|status`, `log stream`, `keys`, `users`, `update check|apply|rollback`
  (reference: [`docs/CLI.md`](docs/CLI.md), generated).
- First-run wizard: `studioforge setup` (interactive or fully flag-driven for CI) and the panel's
  `/setup` page: account, hardware, engine, model libraries (offers LM Studio's), starter model, test
  chat, snippets, exposure.
- Panel: 11 sections (Overview, Models, Serving, Engines, Placement, Integrations, Users & Keys,
  Updates, Logs & Metrics, Diagnostics, Advanced), owner-password sign-in, settings labels read from
  the settings schema.
- Docs: [`docs/SECURITY.md`](docs/SECURITY.md) (threat model, bind rules, keys, TLS, MCP),
  [`SECURITY.md`](SECURITY.md) (disclosure contact placeholder), the capability registry gains a `cli`
  column.

Contracts foundation (refactor workstream W0-SF). All additive; no serving behaviour changes.

- feat(errors): `studioforge.error_catalog` lists every `error.code` with its HTTP status, message
  template, fix and docs slug (`errors/<code>`). The error envelope gains `fix` and `docs` for
  catalogued codes; `message`, `type`, `code` and `param` are unchanged and no code was renamed. A
  unit test scans `src/` and fails on an uncatalogued or dead code.
- feat(config): `studioforge.settings_schema` walks the config model into a registry (type,
  default, description, range or choices, basic or advanced, `SF_` env name, restart required,
  secret). `config.yaml` gains `schema: 1`; files without it load unchanged.
  `GET /api/settings/schema` serves the registry read-only.
- feat(contracts): `studioforge.capability_registry` maps each capability to its REST route, MCP
  tool, `sfctl` command and panel control (`null` where a surface does not exist). A parity test
  checks every declared surface exists and reports the gaps.
- feat(contracts): `docs/contracts/` freezes `openapi.json`, `mcp-tools.json`, `errors.json`,
  `settings-schema.json` and `capabilities.json`; `docs/reference/settings.md` and
  `docs/reference/errors.md` are generated. `scripts/gen_docs.py` rewrites them, and
  `scripts/gen_docs.py --check` (a CI step, and `tests/unit/test_contracts_drift.py`) fails when
  they are stale.
- feat(api): `GET /api/version` also returns `product` and `api_versions`
  (`openai: v1`, `lmstudio_v0: v0`, `studioforge_api: v1`); `version` and `build` are unchanged.
- chore(agents): `.claude/agents/` holds review subagents for contracts, security, migrations,
  docs drift and accessibility.

Prosumer refactor, W1 (engines and hardware detection) -- see [`docs/ENGINES.md`](docs/ENGINES.md):

- Hardware detection beyond NVIDIA: `RocmGpuProbe` (amd-smi / rocm-smi / rocminfo),
  `VulkanGpuProbe` (vulkaninfo), `MetalGpuProbe` (system_profiler) and an `AutoGpuProbe`
  (NVML, ROCm, Vulkan, Metal) that records why each skipped backend failed. New config
  `gpu.backend` (default `auto`; NVIDIA boxes still get NVML). `GET /api/gpus` gains `probe`; GPU
  records gain `backend`, `vendor`, `gfx_target` and `unified_memory`.
- The engine manager is backend-aware: CUDA, `rocm`/`hip`, `vulkan` and Metal archives are chosen
  from the detected backend, and source builds take per-backend CMake flags (`-DGGML_HIP=ON
  -DAMDGPU_TARGETS=<detected gfx>` etc.).
- Engine archives are checksum-verified (GitHub digest, `.sha256` sidecar or `SHA256SUMS`); with
  no published checksum the install is recorded `verified: false` and warned about, and
  `engine.require_verified` refuses it. `engine.json` now records backend, verification, smoke
  result and warnings.
- `studioforge engine list|install|update|select|benchmark`; the single-command flags still work.
- `engine.strict_gpu` (default true) and a per-model, off-by-default `allow_partial_cpu_offload`:
  only with both set are `--n-cpu-moe` / `--no-kv-offload` legal. `-ngl 999 --fit off` are always
  passed.
- `engine.preference` (`balanced`, `fastest_replies`, `fastest_long_prompts`) and a cached
  `pp512`/`tg128` backend benchmark (`engine benchmark --yes` is the only thing that runs it).
- New error codes: `engine_checksum_mismatch`, `engine_unverified_refused`,
  `engine_benchmark_unconfirmed`.

### Fixed

- Engine archives keep their symlinks. The prebuilt Linux llama.cpp tarballs ship
  `libllama.so -> libllama.so.0` style links; the extractor skipped every link member, so the
  downloaded engine failed its own smoke test and `studioforge engine --update` was unusable on
  Linux. Relative links that stay inside the engine directory are recreated (hard links and unix-zip
  symlinks too; Windows copies the target); absolute and escaping targets are still refused.
- `studioforge engine --update` / `engine update` no longer exit 1 on an empty model library. With no
  GGUF to micro-load the smoke test runs `llama-server --version` and `--list-devices` only, records
  `smoke_result: "binary-only (no model available)"` (was `partial`) and the build is activated; a
  later check with a model present runs the full micro-load. A binary that does not run, or a model
  that will not load, still fails. `POST /api/engine/smoke-test` gains `smoke_result`.
- The Linux systemd units (`deploy/linux/install.sh` and `deploy/*.service`) carry
  `SuccessExitStatus=130 143`, so a clean stop no longer leaves them `failed`. `install.sh
  --uninstall` runs `systemctl reset-failed` before disabling (and again once the files are gone),
  and a re-run over a live install stops the running units before replacing the venv, writes the
  units atomically and restarts them from a cleared state.

## 1.26-09-23 (2026-09-23)

- D58: the `loaded` model alias.
- D59: `devices` places, `allowed_devices` chooses.
- D60 to D65: review rounds: same-generation pools, the GPU-only policy enforced, leases that
  survive a restart, the engine's stable channel, the planner's prediction error measured,
  on-demand loading as the default.
- D66 to D69: models the engine cannot load are refused up front; the quant picker shows MTP
  heads; the Chat tab as an ops bench; log hygiene.
- D70: identity and attribution, and the `build` field beside `version`.

## 1.26-09-04-3 (2026-09-04)

- D57: the proxy forwards the server's own guidance, bounded. Relative lease states, undeliverable
  vacate requests, holder-waiver proof.

## 1.26-09-04-2 (2026-09-04)

- D55: hardening round; an open install is open for inference, not for changing the box.
- D56: the vacate protocol, a better priority class may ask a tenant to leave.

## 1.26-09-04 (2026-09-04)

- D53: a lease refusal names the lease (`gpu_leased`, lease holder family, `context_exceeded`).
- D54: the effective launch flags of each child, and prompt-cache counters.

## 1.26-08-31 (2026-08-31)

- D52: the local-model gate (`check_loaded_model`, `/api/model-gate`).

## 1.26-08-30 (2026-08-30)

- D49 to D51: engine truth and idempotent activation; planning from observed footprints.

## 1.26-08-28 (2026-08-28)

- D44 to D48: PIN rate limiting, the three load-priority tiers, and a tier that survives a restart.

## 1.26-08-23 (2026-08-23)

- The first distributable package: release workflow, updater, and the `sfctl` companion carrying
  the server's version. Decisions D1 to D43.

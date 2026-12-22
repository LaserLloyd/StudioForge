# First run

Everything StudioForge needs to be told is on the control panel's **Advanced** tab (the layout is in
[`panel.md`](panel.md)). This page walks through it once, and then gives the equivalent YAML and CLI for a box with no browser.

You should not have to edit `config.yaml` by hand. If you find yourself doing it, that is a gap
worth reporting — the Advanced tab is generated from the configuration model itself, so every key it
has is reachable from a form (DECISIONS.md D26).

---

## 1. Start it

On Linux install `git`, `curl`, `ca-certificates`, `cmake` and a C++ toolchain first (Debian and Ubuntu:
`sudo apt-get install -y git curl ca-certificates cmake build-essential`); `curl` is what the installer
and the health checks below use. `deploy/linux/install.sh` does the rest.

```bash
git clone <repo> studioforge && cd studioforge
uv venv --python 3.12 .venv
uv pip install --python .venv/Scripts/python.exe -e ".[dev]"     # Linux: .venv/bin/python
studioforge serve --open
```

On Windows, **launchers\Start StudioForge.bat** does the same thing without a terminal.

The panel opens on `http://localhost:8080`. On a fresh install it lands on **Status** with a *Finish setup* banner, because a box with no
engine and no model library has nothing else to show.

---

## 2. Work down the checklist

The **Readiness checklist** (Advanced > Diagnostics) is computed live every time you open the page or press **Re-check**. Each line
is either green (done), amber (**required** — the server cannot load a model until it passes) or
grey (**optional** — it changes what you can do, not whether the thing works). Unmet lines carry
the one button that fixes them.

| Check | What it means | Fix |
| --- | --- | --- |
| **Data directory** | `config.yaml`, `registry.sqlite3`, `engines/` and `logs/` all live here, and it must be writable. Proved by writing a probe file, not by asking the OS. | Point `SF_DATA_DIR` somewhere writable — see [Where things live](#7-startup--service) |
| **Model library** | `models.dir` exists and has at least one `.gguf` in it | **Detect LM Studio library**, or type a path |
| **Models indexed** | The registry has scanned that library. It is what `/v1/models`, the catalog and the planner read | **Rescan now** |
| **GPUs** | NVML sees at least one card. StudioForge is GPU-only: no GPU, no inference | Check the driver, then **Re-probe** |
| **llama.cpp engine** | A versioned engine is installed under `engines/<tag>/` and active | **Install engine `<the pinned tag>`** — the button names whatever `engine.pinned_tag` is set to |
| **Gateway port** | Something is listening on `server.port`, and that something is us rather than LM Studio or a second copy of StudioForge | Quit the other one, or change the port |
| **MCP pairing PIN** | Legacy. Only shown while `mcp.pin_required` is on. The normal way to pair an agent is a scoped key (Advanced > Accounts & keys); the PIN still works on the MCP endpoints, and with no key it is what a caller off this machine needs (D32) | **Create a key** instead, or **Generate PIN** for an existing pairing |
| *HuggingFace token* | Optional. Only gated or private repositories need one | Paste one into **Advanced > Catalog & downloads** |
| *Start at login* | Optional | **Enable** in **Advanced > Config** |

When every required line is green the card's headline reads **Ready to serve**.

---

## 3. Model library

*Advanced > Catalog & downloads.*

`models.dir` is the root of your GGUF library. It is scanned **in place** — nothing is copied,
moved or renamed, so an existing LM Studio library keeps working in LM Studio.

**Detect LM Studio library** reuses the same probe order the app uses on first run:

1. the `downloadsFolder` recorded in `~/.lmstudio/settings.json` — this is where a relocated
   library actually lives, and it is the common case;
2. `~/.lmstudio/models`;
3. `~/.cache/lm-studio/models`;
4. `%USERPROFILE%\.lmstudio\models` on Windows.

**Show what was probed** lists all of them with what was found at each, so "detect found nothing"
can be told apart from "the drive that library was on is not mounted".

The line under the field validates as you go: whether the directory exists, how many `.gguf` files
are under it (counted up to 2000, then reported as a floor), and how much room is left on that
volume.

### The context ladder

Three fields, and they are the ones most worth understanding (DECISIONS.md D14):

- **`models.target_ctx`** — what every load *aims* for. Default `1048576`.
- **`models.default_ctx`** — the **floor**. The planner halves down from the target to the largest
  window that fits in VRAM and never goes below this. Default `8192`, raised on first run if your
  smallest card is big enough.
- **`models.thinking_default_ctx`** — the floor for reasoning models, which spend their budget
  thinking before they answer.

An explicit context — per model, or in the request — is always honoured verbatim.

**`planner.preference`** decides what the catalog's one *recommended* load per model optimises
for (D36): `quality` (the default) keeps the best KV cache type that reaches the floor and then
takes the largest window at that quality; `throughput` takes the largest window at or above the
floor, and a second slot if it fits, even with a quantized cache. [`CATALOG.md`](CATALOG.md) has
the measurements behind the default.

**`models.default_parallel`** is `auto` by default: the slot count is estimated per model and per
placement (D17). `llama-server`'s `--ctx-size` is the *total* budget shared by the slots, so
StudioForge multiplies the per-conversation window by the slot count when it launches the child.

### Never naming a model

Set **Default model** (and optionally **Preload that default at startup**) and any request that
omits `model` — or names `local-model`, `default`, `auto`, `current` — is served by it. The field
becomes a dropdown of the models actually in your registry once a scan has run.

A request naming `loaded` instead resolves to the largest resident model that can serve *this
route's kind* of request — live server state, no default model required. Chat/completions and
tokenize want a chat model, `/v1/embeddings` wants an embedding model, `/v1/rerank` wants a rerank
model; `loaded` picks per route, never a resident of the wrong kind. Nothing qualifying is a 404
`no_loaded_model` naming the kind and the remedy — load a model, or name one explicitly — rather
than a 503, because nothing about it is transient. If one of that kind is still loading, that *is*
transient and you get a 503 `model_busy` with a `Retry-After` instead (D58).

---

## 4. GPUs & memory

*Advanced > GPUs & placement.*

The table is live: index, name, free/total VRAM, compute capability, and — where the platform can
tell us — the processes currently holding memory on that card.

Devices are referred to **by CUDA ordinal** (CUDA0, CUDA1, …) everywhere in StudioForge: in
`excluded_devices`, in `reserved_mb`, in every per-model device override and in every plan. Those
ordinals come from the driver and are **not stable across a hardware change** — adding, removing or
re-slotting a card can renumber the rest, and `CUDA_VISIBLE_DEVICES` renumbers them for one process.
After any of those, re-probe and re-read the exclusions: they are indices, not names.

Two per-GPU controls implement DECISIONS.md D19, for a box that shares its GPUs with something else:

- **never place models here** (`planner.excluded_devices`) — the planner will not use that card at
  all. Use it to hand a whole GPU to ComfyUI or a training job.
- **reserve (MiB)** (`planner.reserved_mb`) — hold back that much memory on that card and use the
  rest. The softer half of the same knob: *"leave ComfyUI 8 GB on CUDA3"* rather than *"never touch
  CUDA3"*.

Both default to empty, because reserving hardware is a decision about one specific machine and a
shipped default must not make it. A per-model `device_override` naming an excluded device still
wins, with a warning — the user naming a device is the user deciding. A reservation applies even to
a forced placement, because it describes the *neighbour's* memory.

`planner.headroom_fraction` is different again: it is a percentage held back from **every** card,
which is exactly why the two knobs above had to exist.

**`planner.rebalance`** (`auto` | `suggest` | `off`, default `auto`) is the D42 housekeeping pass:
once a minute, on a quiet box, a model idle for five minutes or more whose exact current settings
would now fit on fewer cards — or off a card it shares with another model — is reloaded there. It
evicts nothing, never touches a model that is serving, a persisted `device_override`, or a model
holding a GPU lease (D43), and moves each model at most once per half hour. `suggest` only logs
what it would do.

---

## 5. Engine

*Advanced > Engines.*

Engines are versioned artifacts under `engines/<tag>/`, never "whatever `llama-server` is on PATH"
(D3). The panel shows the active tag, every installed tag, and offers **smoke test** and
**activate + reload** per tag.

**Installing is not activating (D49).** **Install** unpacks a build into `engines/<tag>/` and leaves
the live engine exactly where it was; **activate + reload** is what makes a build the one new loads
use. Activating writes both halves at once — `active.json`, which the next load reads, *and*
`engine.pinned_tag`, which survives a restart — because writing one without the other is drift, and
`active.json` wins. That is also why editing the pinned tag in the form below on its own changes
nothing: the card shows a **pin b10425 · active b10549** badge when the two disagree, and the fix is
to activate the build you want. Rollback is the same move in the other direction, onto a tag that is
still installed.

Activating does not disturb running models: each `llama-server` child keeps the build it was
launched with until it is reloaded. **Advanced > Engines → Restart engines** is what moves the resident
models onto the new build. Activating also re-validates every model's saved expert `extra_flags`
against the new engine and warns about the ones it no longer accepts — llama-server *ignores* flags
it does not recognise, so an engine switch can otherwise drop a setting silently (D2, D49-6).

**`engine.cuda_variant`** is `auto`, which picks the highest CUDA build this driver can actually
run. The rule runs one way only: a build compiled against CUDA *X.Y* needs a driver advertising
*X.Y or newer* — CUDA compatibility runs forward, not back. Blackwell (sm_120) cards therefore need
a 13.x build; the 12.4 archives carry no sm_120 kernels at all (D2/D3). Pin it explicitly only when
auto-detection picks wrong; the panel prints your driver's CUDA level next to the field so you can
see what it had to work with.

**Check for update** asks GitHub for the newest release that has an asset *this* box can install —
verified by reading the asset list, not by taking whatever tag sorts first — and never calls a
downgrade an update.

**Two channels (D62).** Upstream publishes two kinds of release: a `bNNNN` build for nearly every
merge, and every few weeks a `vX.Y.Z` version release whose only asset is `nightly-tag.txt`, a
one-line pointer to the build it blesses (`v0.4.0` → `b10809`, `v0.3.0` → `b10621`).
`engine.update_channel` decides which one **Check for update**, the Install button and
`engine --update` act on: `stable` (the default) recommends the blessed build, `latest` the newest
`bNNNN` with an asset this box can install. Both are always reported — the panel,
`engine --check` and `GET /api/engine` name the stable build beside the newest one — and the
recommendation is never a downgrade. When the pointer cannot be read (offline, rate-limited, or
upstream has published no version release yet) the stable channel says why and recommends
nothing, rather than quietly turning into `latest`. The setting lives on this card and in
`config.yaml`; `/api/capabilities?check_update=true` carries the whole verdict.

**What the release list is filtered by, and what an empty answer means.** Only `bNNNN` build tags
are offered: a draft release has no downloadable assets, and a version tag (`vX.Y.Z`) is not an
engine build under any option. GitHub's **prerelease flag is not a filter** — upstream marks
ordinary builds with it, and for ten days in August 2026 honouring it hid every build newer than the
one installed (D49-1). So an empty result means *no release carried an asset for this OS, arch and
CUDA variant*, not that no build exists — and both **Check for update** and **List releases** say
which it was, counted: *"checked 100 releases; 74 filtered (71 prerelease non-build tags, 3
non-bNNNN tags)"*. `studioforge engine --check` and `--list` print the same sentence.

**Who may press these buttons.** Install, activate + reload, smoke test and Advanced > Engines → Restart
engines all change the box, so with no `server.api_key` set they are accepted only from a browser
**on this machine** (D32). A viewer who cannot use them sees them disabled with the two ways in:
open the panel on the box, or set `server.api_key` (Advanced > Serving & network, on the box) and sign in with it.
*Check for update* and *List releases* stay available to everyone — they read GitHub and change
nothing.

**Linux + NVIDIA always builds from source.** Upstream publishes no Linux CUDA archive at any tag
(the `ubuntu` assets are cpu, vulkan, rocm, sycl and openvino), so on Linux every install path —
first run, **Install engine**, `engine --install`, `engine --update` — compiles the pinned tag with
`allow_source_build` (default on) and needs `git`, `cmake` and a CUDA toolkit whose `nvcc` matches
the driver. The build takes minutes, lands in `engines/<tag>-local/`, is reused on the next
install of the same tag, and is smoke-tested like a download. With `allow_source_build: false` the
refusal names those prerequisites. The ROCm tarball serves AMD cards the same way a Windows zip
does. Installed engines are never removed on their own. **Clean up old engines** on the same page (or
`sfctl engine prune`) removes old official builds, keeping the newest `keep_versions`, the default and
the one before it, custom engines, and anything a model or a rule uses; it shows the list first.

---

## 6. Network & access

*Advanced > Serving & network.*

| Field | Notes |
| --- | --- |
| `server.host` | A **bind** address. The default is `127.0.0.1`: this machine only, so no agent on another box can reach it. `0.0.0.0` listens on every interface, LAN and tailnet included, and the server then refuses to start until an owner account or an admin key exists (`studioforge setup`; see [`SECURITY.md`](SECURITY.md)) |
| `server.port` | `1234` is LM Studio's default, which is the whole point — pointing an OpenAI client here is a host change, not a rewrite. They cannot share the port, though: quit LM Studio or move one of them |
| `gui.port` / `watchdog.port` | This panel, and the recovery sidecar (a separate process) |
| `server.api_key` | **Deprecated**: the single shared key. It still guards inference **and** this panel as an admin credential (and shows up as the key `legacy` in Accounts & keys). Prefer scoped keys: `studioforge keys create`. With no key and a loopback bind, reads, inference and load/unload are open, but changing the box (config, files, engines, restarts, downloads) needs a browser on the machine itself, the same rule the API applies (D32) |
| `mcp.pin` | **Deprecated.** A short pairing code for the MCP path only — deliberately *not* the inference credential. Setting `server.api_key` does not retire it: the app's `/mcp` and the watchdog accept **either** credential, so a paired agent keeps working. **Generate new PIN** rotates it, which is the documented response to a leak; every already-paired agent then needs the new one |

All three secrets render masked, with a reveal button. Leaving a masked field untouched keeps the
current value: the panel never posts the placeholder back over a working credential.

**Network exposure** is a checklist item, not a footnote. Bound to `127.0.0.1` (all three
listeners: `server.host`, `gui.host`, `watchdog.host`) it is green and optional — nothing off this
box can reach the API. Any of them bound to `0.0.0.0` (or a LAN address) with no owner account or
admin key is **required and amber**, and the server will not start in that state. Create an
account or a key on the Accounts & keys page, then give each client its own scoped key
(`Authorization: Bearer <key>`). The same rule decides whether `GET /api/mcp/info` and
`/api/openclaw-setup` will hand the PIN to a remote caller at all — with no key set they answer
only on the machine itself.

Even with no key, the routes that change the *box* — `PATCH /api/config`, restarts, engine and
app installs, deleting model files, queueing downloads, killing processes — are accepted only from
this machine or with the MCP PIN (`X-MCP-Pin`, or as the bearer token, which is how `sfctl` sends
it); anything else is `403 remote_admin_requires_credential` (D32). Reads, inference and
load/unload stay open, as LM Studio's do. "This machine" means the peer address *and* the browser
origin: a page from any other site or port that your browser sends to `127.0.0.1:1234` is
refused, and is not handed the PIN, even though it arrives from loopback. The MCP path follows
the same rule — with no key, a caller off the box needs the PIN for every tool call even when
`mcp.pin_required` is off (that toggle only relaxes same-machine callers), and `GET /api/mcp/info`
reports the `pin_required` the caller will actually be held to. Send the PIN as `X-MCP-Pin` or as
the bearer token; `?pin=` in the URL is refused, because a URL ends up in proxy logs, browser
history and shell history. Repeated wrong credentials are locked out with a doubling backoff —
three free tries per client address, then 1s, 2s, 4s … up to five minutes — since eight digits
only stay a secret if guessing is slow.

**Reachable at** lists the concrete addresses another machine can use — Tailscale first, because a
tailnet address survives a network change where a LAN address silently stops resolving.

**Point OpenClaw at this server** renders the ready-to-paste configuration, built by the same
`GET /api/openclaw-setup` endpoint `sfctl` and the MCP server use, so it is the values this instance
is really serving on. Secrets are masked on screen; the copy buttons copy the real text.

---

## 7. Startup & service

*Advanced > Config, and Advanced > Watchdog & recovery for restarts.*

**Autostart** is a per-user mechanism, so neither half needs administrator rights: a hidden `.vbs`
shim in the Startup folder on Windows (which launches the tray, and the tray brings up the server),
a `systemd --user` unit on Linux. The system-wide units for a headless server are in [`deploy/`](../deploy).

**Where things live** is read-only, and the last row is the one people ask about — which of the
data-directory rules produced the directory in force (D25, D31):

1. `SF_DATA_DIR` if it is set;
2. the directory a `--config`/`SF_CONFIG` file lives in, when one was named (that is how the tray,
   the watchdog and autostart pass the location on);
3. `<repo>/data` when running from a source checkout;
4. the platform data directory, for an installed wheel.

`config.yaml` never carries a `data_dir` key — one left there by an older build is ignored with a
warning — so copying a config file between installs cannot silently move the install.

**Open data dir** and **Open logs** open a file manager **on the machine running StudioForge**, not
on the machine you are browsing from. **Restart server** (Advanced > Watchdog & recovery) confirms first: it is the one control that
takes the gateway down, and every client talking to it sees a connection error. Exactly one
process brings it back (D28): the tray, when the tray launched the server (the server exits and
the tray respawns it, without counting a crash); otherwise the watchdog. `GET /health` reports
`can_serve` and, when false, `cannot_serve_reason` with the next action — an engine to install, a
GPU the driver does not show, a library to point at.

The port answers **before** the slow half of startup runs (D33): `GET /health` carries
`boot: {phase, ready, elapsed_s}` — `scanning models`, `installing engine b10425: download 42%`,
`ready` — and every other request waits (bounded) for the library index, so an early client sees a
slow answer rather than an empty library. On a fresh box the first start downloads the engine in
that background phase; the checklist's engine row shows the progress instead of a second Install
button.

---

## 8. Config

*Advanced > Config.*

Every remaining key, grouped by config section, generated from the pydantic model itself. A key
added to StudioForge appears here without anyone remembering to add a form row.

Three things are deliberately *not* in it, and each is a rule rather than a list:

- keys with a purpose-built control in a section above (one control per key, always);
- secrets, which need the masked widget and the "did this really change" guard;
- `planner.reserved_mb` and `planner.quant_affinity`, which are mappings — rendering a mapping as a
  text box silently destroys the entries you did not retype, so they get row widgets instead.

A **↻** marker means the change is saved immediately but only takes effect after a restart
(`RESTART_REQUIRED_KEYS`: the ports, the bind addresses, the data dir, the CORS origins and the MCP
mount path).

---

## 9. Downloading models

The **Models** tab (**Add model**, with the queue under the **Downloads** chip) searches HuggingFace and queues a quant; `sfctl download <repo> --quant
<Q>` does the same from the agent's machine, and an agent uses `search_models` → `repo_details` →
`download_model`. Downloads are resumable, verified (sha256 where the repository publishes one,
byte count always) against what is actually on disk, survive a restart, and land in your library
using LM Studio's `publisher/repo/` layout. Gated repositories need `hf.token`. The picker lists a
repo's quants on bit-width shelves (2-bit … 16-bit) with the fit verdict, the per-GPU context line
and an **MTP** badge for files whose own header keeps multi-token-prediction heads — read per file,
so a quant published both with and without them is told apart.

HuggingFace's **Use this model → LM Studio** button can open StudioForge's quant picker instead:

```bash
studioforge protocol register --takeover-lmstudio
```

Opt-in and reversible — LM Studio's handler is backed up first and restored by `studioforge
protocol unregister`. Without the flag only the `studioforge://` scheme is claimed and LM Studio is
left alone. Advanced > Integrations shows the handler's true current state.

---

## Headless: the same thing without a browser

`config.yaml` lives in the data directory. `config.example.yaml` in the repository root is the
generated default with every important key annotated — the app does not read it, it is there to
read.

```yaml
server:
  host: 127.0.0.1            # 0.0.0.0 = the network; then an account or admin key is required
  port: 1234
  api_key: null              # deprecated; prefer `studioforge keys create`
mcp:
  pin: "12345678"            # auto-generated on first run
  pin_required: true
models:
  dir: D:\LLM\Models         # your GGUF library; scanned in place
  default_ctx: 8192          # floor
  target_ctx: 1048576        # aim; the planner halves down to what fits
  thinking_default_ctx: 32768
  default_parallel: auto     # or an integer
  default_kv_cache_type: auto
  default_ttl_s: 600         # a load that named no tier: 10 min idle; 0 = never idle-unload
  ttl_by_priority: {1: 900, 2: 900, 3: 600}   # per-tier idle timeouts, since the last request
  default_model: null
engine:
  pinned_tag: b10425
  cuda_variant: auto         # or "13.3" / "12.4"
planner:
  headroom_fraction: 0.10    # held back on EVERY card
  excluded_devices: [3]      # CUDA indices the planner may never use
  reserved_mb: {3: 8192}     # MiB held back on that card for a neighbour
hf:
  token: null                # only for gated repos
logging:
  level: INFO
```

**Idle timeouts per tier.** `models.default_ttl_s` is how long an idle model stays resident when
nothing more specific applies. `models.ttl_by_priority` refines it by load tier — `1` the model a
person is chatting with, `2` a dispatched agent, `3` background (D46's tiers, and since D48 a tier
a model keeps across a restart) — and is consulted between a model's own `settings.ttl_s` and
`default_ttl_s`. "Idle" is measured from the last inference request against the instance, never
from the load. The shipped policy is `{1: 900, 2: 900, 3: 600}` with `default_ttl_s: 600`: the chat
model and an agent's model idle out after fifteen minutes without a request, background work — and
every load that named no tier at all, which is a background load (D46) — after ten. Set a tier to
`0` to never idle-unload it, as `0` means everywhere else; clear the map (`{}`) to give every tier
`default_ttl_s`. Advanced > Serving & network edits the three rows directly. A request-level `ttl` (the LM Studio
field on `/v1/chat/completions` and `/v1/completions`) may shorten a model's idle timer below its
tier's price but never lengthen it past it (D61) — a background turn asking `ttl: 3600` at tier 3
gets the tier's 600 s — except where the tier is unpriced (an empty map, or a tier the map omits),
the model has its own `settings.ttl_s`, or it is pinned.

The equivalent commands:

```bash
studioforge config                  # the effective config, secrets redacted
studioforge scan                    # index the model library, no server needed
studioforge engine --check          # is there a newer llama.cpp release? (and what was filtered)
studioforge engine --update         # install it, smoke-test it, and activate+pin only if that passed
studioforge engine --activate b10549   # switch to a build that is already installed, and pin it
studioforge autostart enable        # Startup folder / systemd --user
studioforge autostart disable
```

Anything the Advanced tab can change, `PATCH /api/config` can change, with the same validation and the
same restart-required reporting — the panel calls that route rather than reimplementing it:

```bash
curl -X PATCH http://127.0.0.1:1234/api/config \
  -H 'content-type: application/json' \
  -d '{"planner.excluded_devices": [3], "planner.reserved_mb": {"3": 8192}}'
# -> {"updated": ["planner.excluded_devices","planner.reserved_mb"], "restart_required": []}
```

`sfctl` exposes the same surface from the agent's machine, and the management-plane MCP server
exposes it as a tool. All four are the one implementation.

---

## Where to go next

- [`OPENCLAW-SETUP.md`](OPENCLAW-SETUP.md) — a step-by-step two-machine install with a verification
  after every step
- [`CATALOG.md`](CATALOG.md) — how the catalog an agent picks from is computed
- [`DEVELOPMENT.md`](DEVELOPMENT.md) — running against a scratch data directory, and how to add a
  config key
- [`../DECISIONS.md`](../DECISIONS.md) — why any of the above is the way it is

# studioforge-companion (`sfctl`)

Remote control for a StudioForge server:
a GPU-only, OpenAI-compatible LLM gateway over `llama.cpp`'s `llama-server`.

This package is a **thin client**. Every piece of state — the model registry, the VRAM
planner, the engine, the configuration — lives on the server and is reached over HTTP, so
`sfctl` installs anywhere (an agent host, a laptop, a NAS) without the server's CUDA-adjacent
dependency tree. It does **not** depend on the `studioforge` package, and it needs Python 3.11+
rather than the server's 3.12+.

## Install

```bash
uv tool install studioforge-companion     # recommended: isolated, on PATH
# or
pipx install studioforge-companion
# or, into the current environment
pip install studioforge-companion
```

Then point it at a rig:

```bash
sfctl servers add rig http://100.x.y.z:1234 --api-key-stdin --use   # type or pipe the key
sfctl keys test                                                     # does it work, what may it do?
sfctl status
```

The profile is stored in `~/.config/studioforge/companion.toml`
(`%APPDATA%\studioforge\companion.toml` on Windows), written `0600` on POSIX because it holds
an API key. The key is never printed: everything that renders it redacts it first.

## Multiple servers

```toml
default = "rig"

[servers.rig]
url = "http://100.x.y.z:1234"
api_key = "sf-..."
watchdog_url = "http://100.x.y.z:1235"   # optional; derived from url + port 1235

[servers.laptop]
url = "http://192.168.1.50:1234"
```

```bash
sfctl -s laptop models list          # one-off against another profile
sfctl --url http://box:1234 status   # no profile at all
sfctl servers use laptop             # change the default
```

`SF_API_KEY` is honoured as an environment variable, and `--url` bypasses the config file
entirely — handy in CI.

## Commands

| Command | What it does |
| --- | --- |
| `sfctl status` | VRAM per GPU, loaded models with ctx/port/TTL countdown, standing leases, tenants, queue depth, engine, uptime |
| `sfctl models list [--loaded] [--vision] [--kind K]` | Registry listing with capability badges |
| `sfctl models info <model>` | Details, plus **requested** settings beside the **actual** running values from `llama-server` |
| `sfctl models load <model> [--ctx N] [--kv-type T] [--parallel N] [--force]` | Shows the fit plan, then loads |
| `sfctl models unload <model>` | Free the VRAM |
| `sfctl models pin <model> [--off]` | Exempt from the idle TTL |
| `sfctl models test <model> [--prompt TEXT]` | Latency, tok/s and the reply |
| `sfctl models plan <model> [--ctx N]` | Fit verdict, per-GPU projection, suggestions — loads nothing |
| `sfctl models settings <model> [--set k=v ...]` | Per-model settings; server-side validation reported verbatim |
| `sfctl models delete <model> [--files] [--force] [--yes]` | Destructive: needs confirmation. With `--files` also removes leftover `.part`/`.corrupt-*` files and emptied folders; exits non-zero and lists what failed when any path could not be removed. `--force` deletes the files even though another model drafts with this one |
| `sfctl models scan [--force]` | Rescan the model directories |
| `sfctl models list --tag <tag>` | Only the models with that tag; repeat it, or use commas, for several |
| `sfctl models verify <model> [--no-wait] [--last] [--cancel]` | Re-hash the model's files on the server against their recorded sha256 and wait for the result; exits 1 when a file is damaged, missing or unreadable. `--last` shows the last result, `--cancel` stops the running one |
| `sfctl models tag <model> [tags...] [--remove <tag>] [--clear]` | Show or change the model's own tags |
| `sfctl models note <model> [text] [--clear]` | Show or replace the note kept with the model |
| `sfctl models disk [--top N]` | Disk use per model (largest first) and per library folder, with the space left |
| `sfctl download <hf-repo> [--quant Q \| --file PATH \| --group-id ID] [--no-mmproj] [--wait [--timeout S]]` | Download with a live progress bar (MB/s + ETA). `--file`/`--group-id` pick one option exactly (a quant two options share is refused); `--json --wait` blocks until the files are finished (or paused), prints the final state, and exits `0` only when it completed (codes `7`-`9` below) |
| `sfctl usage [--from D] [--to D] [--key K] [--model M] [--group-by day,key,model]` | Requests, tokens and errors per API key, model and day (needs an admin key on a keyed server) |
| `sfctl downloads list\|pause\|resume\|cancel` | The server's download queue, with how each finished file was verified (`sha256` or `length-only`) |
| `sfctl downloads leftovers [--delete --yes]` | Stale `.part` and `.corrupt-*` files no download owns; `--delete` removes them |
| `sfctl logs [model] [--follow] [-n N] [--level L]` | Server ring buffer or one model's `llama-server` output |
| `sfctl config get [key]` / `sfctl config set k=v ...` | **Server-side** config; secrets redacted |
| `sfctl config-local set k=v` / `sfctl config-local path` | The **local** companion config |
| `sfctl update [--engine TAG] [--check]` | Engine install / self-update; `--check` only reports |
| `sfctl engine list\|show\|releases` | The installed llama.cpp engines, one in full, and the official builds that could be installed |
| `sfctl engine install <tag> [--default] [--force]` | Install an official build beside the others, with progress |
| `sfctl engine add --github R --release T \| --url U --sha256 H \| --path P` | Add a fork's build, an archive or a local build (by default only from the server's own machine) |
| `sfctl engine default <tag>`, `sfctl engine rollback` | Change the default engine, or go back to the previous one |
| `sfctl engine for <model>`, `pin <model> <tag>`, `unpin <model>` | Which engine a model uses and why; choose one for it, or stop |
| `sfctl engine rules list\|add\|remove` | Engines by architecture or model name |
| `sfctl engine check <tag> [--load-test]`, `edit <tag>`, `remove <tag> [--yes]` | Check, rename or annotate, delete |
| `sfctl engine prune [--keep N] [--dry-run] [--yes]` | Remove old official builds nothing uses; lists them first |
| `sfctl chat <model> [--system TEXT] [--temp F]` | Streaming terminal chat with a running tok/s |
| `sfctl leases list\|add\|release\|touch` | The GPU lease book: who holds which card, for what, until when |
| `sfctl queue [--watch]` | Servers with the GPU broker (`vt.2`): what each card is doing (also "in use by a program outside the queue"), who waits, in what order and why, notices to leave, reservations |
| `sfctl queue show\|cancel\|bump <ticket>` | One ticket: look, take out, change its class (`-p 1..3`). Your own with an `inference` key. Somebody else's needs an `admin` key, `--other-tenant` and a yes |
| `sfctl queue why [--limit N]` | What the broker decided and why, one sentence each, newest first, with the counts since the server started; warns when the server is set to decide but only watches. Below `admin`: about your own tenants |
| `sfctl queue why <model> [--limit N]` | Why a model (its id, or a unique part of it) was unloaded: its newest evictions, each with the broker's decision (rule, for whom, forced or not), or the server's own reason when the broker did not do it |
| `sfctl queue rehearse` | What a deciding broker would do right now; nothing is done (needs an `admin` key) |
| `sfctl queue mode [observe\|enforce] [--yes]` | Show whether the broker decides, or change it (`admin`). `enforce` asks first; `observe` stops it at once and never asks. Says when a restart is needed |
| `sfctl reservations [set <gpus> --for 2h [--to T] \| pause <tenants> [--gpus 0,1] --for 2h \| extend <id> --for 1h \| clear <id>]` | Keep cards for one tenant (admin), or keep tenants off cards (an `inference` key may do that to its own), for a time on the server's clock. `--ref` names it, so repeating the call is safe. `--preempt` asks first (`--yes` for scripts) |
| `sfctl priorities [set <tenant> --default N --ceiling N]` | Each tenant's default priority and the best it can reach; change them (admin) |
| `sfctl whoami` / `sfctl audit` | What this key counts as and may do; who was cut, and who changed the queue's rules (below `admin`: your own tenants' lines) |
| `sfctl tenants list` / `sfctl tenants warm <name>` | The other GPU programs on the box, with live health; ask a module to warm (never start it) |
| `sfctl recover [--restart] [--kill MODEL] [--nuke]` | Talks to the **watchdog**, so it works when the server is wedged |
| `sfctl openclaw-setup [--reveal-key]` | The snippets to paste into OpenClaw |
| `sfctl mcp` | The stdio MCP server (see below) |
| `sfctl servers list\|add\|remove\|use` | Local profiles |
| `sfctl keys test` / `set` / `where` | Whether the key sfctl holds works and what it may do; set or replace it (prompt or `--stdin`); the file it is in |
| `sfctl keys list\|create\|renew\|rename\|update\|rotate\|revoke` | The server's keys (needs an `admin` key). A new secret is shown once, or goes to `--out FILE`, readable by you only |

On a server without the broker the queue commands say so and exit `1` with the code `broker_unavailable`, and
`sfctl status` prints exactly what it always did. A key that is too weak exits `5` with the code `needs_scope` and names the
scope it needs.

Add `--json` to any command for machine-readable output. `--no-color` drops the styling.

## Exit codes

| Code | Meaning |
| --- | --- |
| `0` | success |
| `1` | API error — the server answered and refused (unknown model, bad flag, won't fit in VRAM) |
| `2` | usage error — bad arguments or bad local config |
| `3` | confirmation required — a destructive command had no `--yes` and stdin is not a terminal |
| `4` | server unreachable — refused, timed out, DNS |
| `5` | auth failed — missing or wrong API key |
| `6` | declined at the confirmation prompt |
| `7` | `download --wait`: the download ended without completing — failed, canceled, paused, or no longer listed |
| `8` | `download --wait --timeout`: still running when the time ran out (the download carries on server-side) |
| `9` | `download --wait`: the server could not be polled — it was unreachable or answered 429/502/503/504 on more than five polls in a row |

Code `3` exists so scripts can distinguish "I needed you to confirm" from "the server said no".
An unreachable server prints one short line naming the URL and pointing at `sfctl recover` —
never a traceback.

## OpenClaw / MCP

Register the stdio bridge once:

```bash
openclaw mcp add studioforge --command sfctl --arg mcp
```

or, editing OpenClaw's config file directly — its key is `mcp.servers`, a nested map, **not** the
top-level `mcpServers` one:

```json
{
  "mcp": {
    "servers": {
      "studioforge": {
        "command": "sfctl",
        "args": ["mcp"]
      }
    }
  }
}
```

Clients that take the generic top-level map instead — Claude Code, Cline, LibreChat and most
others — want this shape:

```json
{
  "mcpServers": {
    "studioforge": {
      "command": "sfctl",
      "args": ["mcp"]
    }
  }
}
```

Add `"args": ["-s", "rig", "mcp"]` to pin a profile.

`sfctl mcp` merges **two** upstream MCP servers into one list of **41 tools**.

**Management** (the main app, `<url>/mcp`) — 31 tools:

| Tool | What it does |
| --- | --- |
| `list_models` | **Start here.** The catalog: every model newest-download-first, each with a table of loading options and a `load_args` object |
| `model_options` | Every context tier for one model, when the recommended row is not what you need |
| `model_info` | One model in detail, including what the running engine *actually* reports |
| `check_loaded_model` | **Ask before loading.** Does what is already resident clear a bar — `min_params="20b"`, plus `vision`/`audio`/`tools`/`thinking`/`uncensored` or free-form `tags`? A yes carries the model id to send the work to; a no carries the reason |
| `load_model` | Load now; pass a catalog row's `load_args` verbatim |
| `load_recommended` | Name the model and the context; the server picks the GPUs, KV cache and slots and loads at exactly that window, or refuses with numbers |
| `unload_model` | Free its VRAM immediately |
| `pin_model` | Keep a model loaded at all times (no idle TTL, never evicted, auto-loaded and reloaded); `pinned=false` unpins |
| `get_model_template` | The chat template a model loads with, its reasoning format, and `diagnostics` for known template failures (e.g. gpt-oss 500s) — read-only |
| `set_model_template` | Admin: override a model's chat template and/or `reasoning_format` from its next load; `reset=true` goes back to the GGUF's template |
| `reserve_gpus` | Give specific GPUs to one model (loaded there at its measured-fastest settings, auto-sized slots) or hold them for an outside program; auto-releases after `idle_ttl_s` |
| `release_gpus` | End a reservation early by its lease id (unloads the lease's models unless `unload=false`) |
| `renew_lease` | Keep a reservation alive: restart its idle clock (`touch_lease` is the same call) |
| `touch_lease` | The REST `touch` verb's name for `renew_lease` |
| `gpu_leases` | Every standing lease with its clocks, class and `kind` — read-only |
| `gpu_plan` | Who has each GPU until when, what is booked next, who waits, system memory and disks — read-only |
| `gpu_tenants` | Who shares the rig's GPUs (the tenant registry, docs/TENANTS.md): kind, health, version, leases — read-only |
| `test_model` | Smoke-test end to end on an idle server and report tokens/second |
| `benchmark_parallel` | Measure how many concurrent slots a model is worth running on a set of cards |
| `search_models` | Browse HuggingFace. One thin row per repo — **no sizes**, HF publishes none at search time |
| `repo_details` | One repo in full: per-quant sizes, fit verdicts, and the context each GPU placement reaches |
| `download_model` | Queue a download; it runs in the background and appears in `list_models` when it lands. `file`/`group_id` pick one option exactly |
| `list_downloads` | The download queue, one row per file, with progress and verification — read-only |
| `cancel_download` | Cancel one download group; requires `confirm=true` |
| `delete_model` | Destructive; requires `confirm=true` |
| `server_status` | VRAM per GPU, **who is holding it**, loaded models, queue, engine |
| `connection_info` | Every address this server answers on, best first |
| `get_config` / `set_config` | The server's configuration, secrets redacted |
| `check_updates` | Is a newer llama.cpp engine installable (and is StudioForge current)? Read-only |
| `update_engine` | Admin, `confirm=true`: install + smoke-test an official prebuilt engine build; `activate=true` switches new loads to it |

**Recovery** (the watchdog, `<watchdog_url>/mcp`, default port 1235) — 10 tools:
`restart_server`, `kill_model`, `nuke_all_models`, `reclaim_orphan_engines`, `tail_logs`,
`gpu_status`, `rollback_update`, plus `recovery_health`, `recovery_get_config`,
`recovery_set_config`.

Naming rule: management tools keep their bare names; watchdog tools whose names would collide
get a `recovery_` prefix (so `get_config` is the server's config and `recovery_get_config` is the
watchdog's). Watchdog-only tools keep their own names.

Three flows worth knowing:

* **Benchmarking a model:** placement benchmark (REST, a polled job) → `benchmark_parallel` on the
  winner → `reserve_gpus` to lock it in. The agent-facing playbook is `docs/BENCHMARKING.md` in
  the server repo; give it to OpenClaw as a skill.
* **Getting a model:** `search_models` → `repo_details(repo_id)` → `download_model(repo_id, quant)`.
  Search knows nothing about size or fit; `repo_details` reads the model's GGUF header remotely
  (seconds, then cached) and answers exactly.
* **Getting VRAM back:** `server_status` classifies every `llama-server` on the box. A
  `vram_orphan_count` above zero means leaked engine processes with nothing waiting on them, and
  `reclaim_orphan_engines` kills exactly those — never somebody's live child.

The two upstreams are connected to lazily and independently, which is the entire point of the
split: **when the main server is down the watchdog's tools are still listed and still work**, so
the agent can call `restart_server` and fix it. Management tools stay visible in that state and
return a clear "main server unreachable — try `restart_server`" tool-result error instead of
killing the session.

Also point the agent's inference at the same box:

```
OPENAI_BASE_URL=http://100.x.y.z:1234/v1
OPENAI_API_KEY=sf-your-key
```

`sfctl openclaw-setup` prints both snippets, with the key redacted unless you pass
`--reveal-key`.

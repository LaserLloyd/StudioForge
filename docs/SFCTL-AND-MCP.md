# sfctl and MCP tools

Moved from the README: the remote-control command line and the MCP tool servers. Setup for an agent is in [OPENCLAW-SETUP.md](OPENCLAW-SETUP.md) and [CONNECT.md](CONNECT.md).

## The panel

`http://127.0.0.1:8080` has four tabs. **Status** shows health, every GPU and the loaded models.
**Models** is the library, with a details drawer that pre-fills the planner's recommended load and
draws the per-GPU fit before you press Load. **Test chat** streams a reply with time to first token
and tokens per second, and copies the request as `curl`. **Settings** holds the rest, with a search over every setting: addresses
for your programs, network and access, accounts and keys, graphics cards, engines, recovery, logs and updates.
[`docs/panel.md`](panel.md) maps every control and has more screenshots.

## The companion: `sfctl`

[`packages/studioforge-companion`](../packages/studioforge-companion/README.md) installs on any machine with no CUDA and no server code. It is the remote control for a StudioForge host.

```bash
uv build --wheel -o dist                                              # in packages/studioforge-companion
uv tool install ./dist/studioforge_companion-<version>-py3-none-any.whl
sfctl servers add rig http://<studioforge-host>:1234 --api-key-stdin --use
sfctl keys test
sfctl status
```

`--api-key-stdin` instead of `--api-key` reads the key from standard input, so it stays out of the shell
history. The key is kept in `companion.toml` in your user profile (mode `0600` on Linux and macOS); when
the server says it is about to lapse, `sfctl` prints that once on stderr. `sfctl keys test` says in plain
words whether the key works and what it may do, `sfctl keys set` replaces it (tried first, saved only if
the server takes it) and `sfctl keys where` names the file. No `keys` command takes a key as an argument:
it is typed at a hidden prompt or read from standard input.

With an `admin` key, `sfctl keys list`, `create`, `renew`, `rename`, `update`, `rotate` and `revoke` manage the
server's keys. A new secret is printed once, or written with `--out FILE` to a new file only you can read.
Rotating the key `sfctl` itself uses, `--update-profile` saves the new one in its place.

`sfctl status` shows VRAM per GPU, loaded models, standing leases and the engine. `sfctl models` loads, unloads, pins and plans; `sfctl models load-recommended <model> --ctx N` loads at exactly that context or refuses. `sfctl search` and `sfctl models repo` find a GGUF and give a fit verdict before you download. `sfctl plan` shows who has which GPU until when and what is booked next; `sfctl reservations` books. `sfctl leases` and `sfctl tenants` show the lease book and the other GPU programs. `sfctl recover` talks to the watchdog when the server is wedged. Exit code 4 means the server is unreachable and 5 means the key was refused.

### Engines from `sfctl`

A server can keep several llama.cpp engines side by side and use a different one per model
([Engines](ENGINES.md)). `sfctl engine` does all of it:

```bash
sfctl engine list                          # * marks the default; who uses what, and its health
sfctl engine releases                      # official builds this server could install
sfctl engine install b13400                # beside the others; the default does not change
sfctl engine for <model>                   # which engine, why, and which others can load it
sfctl engine pin <model> b13400            # only this model; undo with: sfctl engine unpin <model>
sfctl engine default b13400                # every model without a pin or a rule
sfctl engine rollback                      # back to the previous default
```

| Command | What it does |
| --- | --- |
| `engine show TAG` | One engine in full: origin, checksum, size, abilities, health checks, who uses it |
| `engine add` | A build that is not an official release: `--github owner/name --release TAG [--asset NAME]`, `--url URL --sha256 HEX`, or `--path PATH` (a path on the server); `--name`, `--version` and `--notes` describe it |
| `engine edit TAG` | Change its `--name` or `--notes`; the tag stays |
| `engine check TAG [--load-test]` | Files unchanged, program runs, options present, GPUs seen; `--load-test` also loads a small model on a GPU. Exits 1 when a check failed |
| `engine remove TAG` | Delete it; asks first unless `--yes`. Refused while anything uses it, saying what |
| `engine prune [--keep N]` | Free disk space: remove old official builds nothing uses. Lists them and asks first, unless `--yes`; `--dry-run` only lists |
| `engine rules list` / `add TAG --arch A --model PATTERN` / `remove ID` | Give every matching model an engine |

`engine add` installs a program the server will run, so by default it only works on the server's own
machine (`engine.custom_engines`). `install` and `add` show the server's progress and wait up to an
hour. A loaded model keeps its engine until it is reloaded; the commands say when that is needed.
Every command has `--json`.

## MCP tools

`/mcp` on the gateway offers 36 management tools; the watchdog on `:1235` offers 10 recovery tools.
`sfctl mcp` merges them into one stdio server, so an agent keeps `restart_server` even when the
gateway is down. There are no inference tools: chat goes through `/v1`. Each tool needs a scope:
read-only tools need `read`, tools that load or lease need `inference`, and anything destructive, or
that changes settings, needs `admin`. Destructive tools also require `confirm=true`, and a tool the
policy table does not know needs `admin`.

```mermaid
flowchart LR
  agent["Agent"] -- "stdio" --> bridge["sfctl mcp"]
  bridge -- "HTTP + key" --> g["Gateway /mcp<br/>33 tools"]
  bridge -- "HTTP + key" --> w["Watchdog :1235<br/>10 tools"]
  g --> pol["Scope check,<br/>then audit log"]
  w --> pol
```

Register it with your agent:

```bash
openclaw mcp add studioforge --command sfctl --arg mcp
```

Clients that read a generic `mcpServers` map want `{"studioforge": {"command": "sfctl", "args": ["mcp"]}}`.
Step-by-step setup, the agent loop and the whole-rig page are in
[`docs/OPENCLAW-SETUP.md`](OPENCLAW-SETUP.md), [`docs/OPENCLAW.md`](OPENCLAW.md) and
[`docs/OPENCLAW-RIG.md`](OPENCLAW-RIG.md); [`docs/CONNECT.md`](CONNECT.md) shows the other
ways in.

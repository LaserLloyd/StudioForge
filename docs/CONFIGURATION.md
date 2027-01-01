# Configuration

StudioForge reads one file, `config.yaml`, from its [data directory](INSTALL.md#data-directory).
[`config.example.yaml`](../config.example.yaml) lists every key the app understands with its shipped
default and a comment. This page names the keys most people change.

Ways to change a key:

- The panel: **Settings** has a page for each area (serving and network, GPUs and placement, engines,
  watchdog, config). Keys that need a restart say so.
- From another machine: `sfctl config get [key]` and `sfctl config set key=value` (needs an `admin` key).
- By hand, then `studioforge config check`, which validates the file exactly as `studioforge serve` will
  load it, names every bad key, and writes nothing. If `serve` finds an invalid file it exits with
  code 2 and tells you to run the check.
- First-run environment variables of the form `SF_SERVER__PORT` only seed defaults; `SF_DATA_DIR` and
  `SF_CONFIG` choose where the data directory and the file are.

| Key | Default | Meaning |
| --- | --- | --- |
| `server.host`, `gui.host`, `watchdog.host` | `127.0.0.1` | Bind addresses. A non-loopback bind makes the server refuse to start until an owner account or an admin key exists |
| `server.port`, `gui.port`, `watchdog.port` | `1234`, `8080`, `1235` | Ports of the gateway, the panel and the watchdog |
| `server.tls.mode` | `off` | `off`, `self_signed` or `cert`, for all three listeners |
| `server.behind_proxy` | `false` | Set it when a reverse proxy or `tailscale serve` fronts the server, so a proxied client is never mistaken for this machine |
| `server.allowed_hosts` | `[]` | Extra `Host` header values accepted as this machine, besides loopback names and the hosts of `server.cors_origins` |
| `server.cors_origins` | `[]` | Browser origins allowed to call the API |
| `server.api_key` | unset | Deprecated single admin key. Prefer `studioforge keys create` |
| `server.min_password_length` | `10` | Shortest new account password (4 to 128). Below 10 only for a server no one outside a trusted network can reach; `studioforge doctor` warns. A running server accepts a change only from this machine with an admin credential, so set it in `config.yaml` |
| `mcp.enabled`, `mcp.path` | `true`, `/mcp` | The MCP endpoint on the gateway |
| `models.dir`, `models.extra_dirs` | unset, `[]` | The GGUF library, indexed in place |
| `models.default_model` | unset | What the model name `local-model` (also `default`, `auto`, `current`) resolves to |
| `models.default_ctx` | `8192` | Context used when a load names none |
| `models.default_ttl_s` | `600` | Idle seconds before a model unloads; `0` means never |
| `models.ttl_by_priority` | `1: 900, 2: 900, 3: 600` | Idle seconds per [priority tier](HOW-IT-WORKS.md#priority-tiers) |
| `models.auto_unload_idle_s` | unset | One idle timer for every model nobody gave a duration; replaces the two keys above |
| `watchdog.wedged_after_failures` | `3` | Consecutive failed probes before the watchdog calls the gateway wedged |
| `leases.plan_ahead` | `false` | Automatic placement prefers cards nobody has booked; a holder asked to leave is told which free cards fit it ([BROKER.md](BROKER.md) section 20) |
| `leases.vacate_timeout_s` | `180` | How long a lease holder has to release after a vacate request |
| `leases.vacate_retry_after_s` | `15` | Re-ask interval handed to the requester while a holder is vacating |
| `tenants.registry` | `[]` | Declare other GPU programs so they appear with live health ([`TENANTS.md`](TENANTS.md)) |
| `broker.mode` | `off` | The GPU broker: `observe` runs it beside the lease logic, it decides nothing and shows what it would do; `enforce` lets it decide: a queue, and lower priorities give way to higher ones ([`BROKER.md`](BROKER.md), [`BROKER-INTEGRATION.md`](BROKER-INTEGRATION.md)). `observe` and `enforce` change into each other at once, `off` needs a restart |
| `planner.min_commit_free_gb` | `4` | System memory (commit charge) that a model load must leave free; less is `507 insufficient_memory`. `0` switches it off. The GPU broker keeps the same amount free |
| `gateway.child_port_start`, `gateway.child_port_end` | `18100`, `18200` | Internal ports for the `llama-server` children |

Setting meanings, ranges and restart requirements are also published machine-readably in
[`contracts/settings-schema.json`](contracts/settings-schema.json).

## When a value is wrong (D102)

`serve`, `studioforge config check`, `PATCH /api/config` and the panel give each problem as the key,
what is wrong, the value found, what is allowed and (for the file) the line:

```
server.port: Input should be less than or equal to 65535 [got 99999; allowed: int, >= 1, <= 65535; line 3]
```

Secrets are never repeated. A key nothing reads is ignored with a warning that names the key you
probably meant (`check` lists these under "Worth a look" and still exits 0), as is a key written
twice. A section left empty (every key commented out) means the defaults. An update naming an
unknown key is refused.

Saves are atomic. The previous file is kept as `config.yaml.bak`; if the file being replaced does not
load (a half-finished hand edit), it is kept as `config.yaml.broken` and `.bak` stays the last good
one. A section-shaped update (`{"server": {"port": 1235}}`) changes the keys it names and keeps the
rest, and a change still waiting for a restart survives later saves.

## Backup and restore (D102)

One zip holds `config.yaml`, each model's saved settings with its tags and note, the engine rules,
the virtual models and the benchmark reports, with a `manifest.json` (app version, database schema
version, a sha256 per entry, and the custom engines by name).

```bash
studioforge backup create --output settings.zip
studioforge backup inspect settings.zip              # what a restore would change
studioforge backup restore settings.zip              # asks first; --yes for scripts
studioforge backup restore settings.zip --replace    # also remove what the backup does not have
```

In the panel: **Settings, Backup and restore**. Over the API: [`API.md`](API.md#settings-backup-d102).

- **Not in the zip:** `server.api_key`, `mcp.pin`, `hf.token`, `notices.webhook_url`, API keys and accounts (their hashes),
  GPU leases, the `tenants` section, model files, engine builds, download history, usage totals. A
  restore keeps what the install has. A custom engine nobody can download again is only listed:
  keep its files yourself.
- A stored value this version cannot read is left out on its own (the rest of that row is kept), and
  is named in the manifest and in the dry run. A restore never deletes a row the file could not carry.
- A restore is validated in full first, then applied together or not at all. The current state is
  saved to `<data dir>/backups/pre-restore-*.zip` (the newest 10 are kept). To undo, restore that
  file with `--replace` (benchmarks are only ever added).
- The default mode merges: it adds and overwrites, and keeps what only this install has.
- It says which settings wait for a restart and which loaded models keep old settings until reloaded.
- A backup from a newer StudioForge is refused; update first. Backups made before tags, notes and
  engine rules were included (format 1) still restore, and leave those as they are.

## Notices (D104)

The server keeps a short inbox of things worth knowing (**Status, Notices**; `sfctl notices`;
[`API.md`](API.md#notices-d104)). To be told elsewhere, give it one address:

```yaml
notices:
  webhook_url: http://127.0.0.1:8099/studioforge   # loopback, tailnet or tenants.allowed_hosts
  low_disk_gb: 20          # 0 = no disk notices
  check_interval_s: 60
  # enabled: false         # no inbox, no checks
```

The URL is treated as a secret: config views show a fingerprint and backups leave it out. Messages
carry model ids, folder paths, engine tags and key names, never key values, prompts or replies. Test it
with **Send a test** on the Status card or `sfctl notices --test`.

## Configuration, data directory, accounts, launchers (moved from the README)

Settings live in `config.yaml` in the data directory. Edit them in the panel (Settings), with `sfctl config set key=value`, or by hand. [`config.example.yaml`](../config.example.yaml) lists every key with its default, and `studioforge config check` validates the file exactly as `serve` will load it. The keys you will touch first are `server.host` (a non-loopback bind needs an owner account or an admin key), `server.tls.mode`, `models.dir`, `models.default_model` and `models.ttl_by_priority`. [`docs/CONFIGURATION.md`](CONFIGURATION.md) has the table.

**Data directory.** Everything the app writes (`config.yaml`, `registry.sqlite3`, `engines/`, `logs/`, `downloads/`) lives in one directory: `SF_DATA_DIR` if set, else the folder of a `--config` file, else `<repo>/data` in a checkout, else the platform data directory. One directory serves one running instance. See [`docs/INSTALL.md`](INSTALL.md#data-directory).

**Accounts and lockout recovery.** The panel signs in with an owner account; programs use API keys. Manage both with `studioforge users list|add|passwd|delete` and `studioforge keys list|create|revoke`. Locked out with no working CLI? Create a file named `RESET_LOGIN` in the data directory and start the server. It is read once at start, deleted before it is applied, and cannot be triggered over the network. Commands for Windows, Linux and Docker: [`docs/ACCOUNTS.md`](ACCOUNTS.md).

**Windows launchers.** [`launchers/`](../launchers/) has double-click files: `Start StudioForge.bat`, `StudioForge Tray.bat`, `Open StudioForge GUI.bat`, `StudioForge Autostart.bat` and `Update StudioForge.bat`. To keep data outside the checkout, copy `launchers\local-env.example.bat` to the repo root as `local-env.bat` and set `SF_DATA_DIR`. ([What each does](INSTALL.md#windows-launchers).)

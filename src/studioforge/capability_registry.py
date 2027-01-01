"""The capability registry: one row per thing StudioForge can do, and every surface that does it.

P11 ("headless parity") says whatever the panel can do, the API, the CLI and an
agent can do too. This module is the written-down map of that promise: for each
capability, the REST route, the MCP tool (on the gateway or the watchdog), the
``sfctl`` command and the panel control that perform it today.

**Filled from what EXISTS.** A surface that does not exist is ``None`` -- never a
guess. ``tests/unit/test_capability_parity.py`` asserts that every declared
route is a route of the FastAPI app, every declared MCP tool is a registered
tool and every declared ``sfctl`` command is a registered command; it *reports*
(without failing) the ``None`` surfaces, so later workstreams have a to-do list
and filling one in is a one-line change here plus the code it names.

Not a router: nothing dispatches through this table. It is documentation that a
test keeps true (and ``docs/contracts/capabilities.json`` freezes).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

McpServer = Literal["gateway", "watchdog"]

#: The surfaces whose absence the gap report counts. ``cli`` is reported separately.
TRACKED_SURFACES = ("api", "mcp", "sfctl", "panel")


@dataclass(frozen=True)
class McpTool:
    server: McpServer
    tool: str


@dataclass(frozen=True)
class Capability:
    id: str
    description: str
    #: ``(METHOD, "/path/{param}")`` exactly as the OpenAPI schema spells it.
    api: tuple[str, str] | None = None
    mcp: McpTool | None = None
    #: The ``sfctl`` command path, optionally followed by the flags that select
    #: the behaviour (``"recover --kill"``). The parity test checks the path.
    sfctl: str | None = None
    #: The panel control, ``"<Section> page: <control>"``.
    panel: str | None = None
    #: The ``studioforge`` (server) command path, optionally followed by the flags that
    #: select the behaviour (``"unload --all"``). The parity test checks the path and
    #: the flags. Tracked beside, not inside, the four surfaces above: the original
    #: gap report keeps its meaning and ``missing_cli`` reports this column.
    cli: str | None = None
    #: Anything a reader needs to interpret a partial surface.
    notes: str = ""

    def surfaces(self) -> dict[str, Any]:
        return {
            "api": self.api,
            "mcp": self.mcp,
            "sfctl": self.sfctl,
            "panel": self.panel,
            "cli": self.cli,
        }

    def missing(self) -> list[str]:
        """The tracked surfaces (api, mcp, sfctl, panel) this capability lacks."""
        return [name for name in TRACKED_SURFACES if self.surfaces()[name] is None]

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "description": self.description,
            "api": {"method": self.api[0], "path": self.api[1]} if self.api else None,
            "mcp": {"server": self.mcp.server, "tool": self.mcp.tool} if self.mcp else None,
            "sfctl": self.sfctl,
            "panel": self.panel,
            "cli": self.cli,
            "notes": self.notes,
        }


def _g(tool: str) -> McpTool:
    return McpTool("gateway", tool)


def _w(tool: str) -> McpTool:
    return McpTool("watchdog", tool)


CAPABILITIES: tuple[Capability, ...] = (
    # --- models ------------------------------------------------------------
    Capability(
        "models.list",
        "List the models in the library with their load state.",
        api=("GET", "/api/models"),
        mcp=_g("list_models"),
        sfctl="models list",
        panel="Models tab: library",
        cli="ls",
    ),
    Capability(
        "models.load",
        "Load a model onto the GPUs (planned, with a context and placement).",
        api=("POST", "/api/models/{model_id}/load"),
        mcp=_g("load_model"),
        sfctl="models load",
        panel="Models tab: details drawer, Load",
        cli="load",
    ),
    Capability(
        "models.unload",
        "Unload a model and free its VRAM.",
        api=("POST", "/api/models/{model_id}/unload"),
        mcp=_g("unload_model"),
        sfctl="models unload",
        panel="Models tab: details drawer, Unload",
        cli="unload",
    ),
    Capability(
        "models.unload_all",
        "Unload every loaded model.",
        api=("POST", "/api/models/unload-all"),
        panel="Settings > Start-up and recovery: Unload all models",
        cli="unload --all",
    ),
    # --- stock llama-server superset (D90): the router vocabulary and natives ---
    Capability(
        "router.models",
        "llama-server router listing: every model with status.value (unloaded|loading|loaded).",
        api=("GET", "/models"),
        notes="Standard spelling of GET /api/models state; ?reload=1 rescans (admin).",
    ),
    Capability(
        "router.load",
        "llama-server router load; ?dryRun=true plans without starting anything.",
        api=("POST", "/models/load"),
        notes="Canonical spelling of load / load-recommended / plan-recommended.",
    ),
    Capability(
        "router.unload",
        "llama-server router unload.",
        api=("POST", "/models/unload"),
    ),
    Capability(
        "native.props",
        "llama-server /props for the selected model, plus a studioforge block.",
        api=("GET", "/props"),
    ),
    Capability(
        "native.props_post",
        "llama-server POST /props: refused (405); per-model settings are the source of truth.",
        api=("POST", "/props"),
    ),
    Capability(
        "native.slots",
        "llama-server /slots for the selected model.",
        api=("GET", "/slots"),
    ),
    Capability(
        "native.tokenize",
        "llama-server /tokenize.",
        api=("POST", "/tokenize"),
    ),
    Capability(
        "native.detokenize",
        "llama-server /detokenize.",
        api=("POST", "/detokenize"),
    ),
    Capability(
        "native.apply_template",
        "llama-server /apply-template (chat template to prompt string, no inference).",
        api=("POST", "/apply-template"),
    ),
    Capability(
        "native.completion",
        "llama-server /completion (native sampler fields, optional SSE stream).",
        api=("POST", "/completion"),
    ),
    Capability(
        "native.infill",
        "llama-server /infill (fill-in-the-middle).",
        api=("POST", "/infill"),
    ),
    Capability(
        "native.embedding",
        "llama-server /embedding (the non-OpenAI embedding shape).",
        api=("POST", "/embedding"),
    ),
    Capability(
        "native.reranking",
        "llama-server /reranking.",
        api=("POST", "/reranking"),
    ),
    Capability(
        "native.rerank",
        "llama-server /rerank, the alias of /reranking.",
        api=("POST", "/rerank"),
    ),
    Capability(
        "probe.v2_live",
        "KServe v2 server liveness.",
        api=("GET", "/v2/health/live"),
    ),
    Capability(
        "probe.v2_ready",
        "KServe v2 server readiness (503 while booting or draining).",
        api=("GET", "/v2/health/ready"),
    ),
    Capability(
        "probe.v2_model_ready",
        "KServe v2 model readiness: 200 when the model is resident and serving.",
        api=("GET", "/v2/models/{model_id}/ready"),
    ),
    Capability(
        "models.delete",
        "Delete a model's files from disk (needs confirmation).",
        api=("DELETE", "/api/models/{model_id}"),
        mcp=_g("delete_model"),
        sfctl="models delete",
        panel="Models tab: details drawer, Manage, Delete",
    ),
    Capability(
        "models.download",
        "Download a GGUF from HuggingFace.",
        api=("POST", "/api/downloads"),
        mcp=_g("download_model"),
        sfctl="download",
        panel="Models tab: Add model, Downloads",
        cli="get",
    ),
    Capability(
        "models.test",
        "Run one short completion against a model and report latency and tokens per second.",
        api=("POST", "/api/models/{model_id}/test"),
        mcp=_g("test_model"),
        sfctl="models test",
        panel="Models tab: details drawer, Manage, Test",
    ),
    Capability(
        "models.pin",
        "Pin a model so it stays loaded.",
        api=("POST", "/api/models/{model_id}/pin"),
        mcp=_g("pin_model"),
        sfctl="models pin",
        panel="Models tab: details drawer, Manage, Pin",
    ),
    Capability(
        "models.scan",
        "Rescan the model directories.",
        api=("POST", "/api/models/scan"),
        cli="scan",
        sfctl="models scan",
        panel="Models tab: Rescan",
    ),
    Capability(
        "models.verify",
        "Re-hash a model's files against their recorded sha256, as a background job.",
        api=("POST", "/api/models/{model_id}/verify"),
        sfctl="models verify",
        panel="Models tab: details drawer, Files & notes, Verify files",
        notes="No recorded hash: a structural GGUF check, reported as no_recorded_hash (D100).",
    ),
    Capability(
        "models.verify_status",
        "The last verification of a model, file by file, and the job in flight.",
        api=("GET", "/api/models/{model_id}/verify"),
        sfctl="models verify --last",
        panel="Models tab: details drawer, Files & notes",
    ),
    Capability(
        "models.verify_jobs",
        "Every verification of this server session, with progress.",
        api=("GET", "/api/verify/jobs"),
    ),
    Capability(
        "models.verify_job",
        "One verification job: progress, files, verdict.",
        api=("GET", "/api/verify/jobs/{job_id}"),
        sfctl="models verify --wait",
        panel="Models tab: details drawer, Files & notes",
    ),
    Capability(
        "models.verify_cancel",
        "Cancel a verification.",
        api=("DELETE", "/api/verify/jobs/{job_id}"),
        sfctl="models verify --cancel",
        panel="Models tab: details drawer, Files & notes, Stop",
    ),
    Capability(
        "models.notes_get",
        "A model's own tags and free-text note.",
        api=("GET", "/api/models/{model_id}/notes"),
        sfctl="models note",
        panel="Models tab: details drawer, Files & notes",
    ),
    Capability(
        "models.notes_replace",
        "Replace a model's tags and note.",
        api=("PUT", "/api/models/{model_id}/notes"),
        panel="Models tab: details drawer, Files & notes, Save",
    ),
    Capability(
        "models.notes_patch",
        "Add or remove tags, or change only the note.",
        api=("PATCH", "/api/models/{model_id}/notes"),
        sfctl="models tag",
    ),
    Capability(
        "library.tags",
        "The tags in use, with how many models carry each.",
        api=("GET", "/api/library/tags"),
        panel="Models tab: Tag filter",
    ),
    Capability(
        "library.disk",
        "Disk use per model, per library folder and per drive.",
        api=("GET", "/api/library/disk"),
        sfctl="models disk",
        panel="Models tab: Disk use",
    ),
    Capability(
        "hf.search",
        "Search HuggingFace for GGUF repositories.",
        api=("GET", "/api/hf/search"),
        mcp=_g("search_models"),
        sfctl="search",
        panel="Models tab: Add model, Search Hugging Face",
    ),
    # --- engines -----------------------------------------------------------
    Capability(
        "engine.list",
        "Show the installed llama.cpp builds and which is active.",
        api=("GET", "/api/engine"),
        panel="Settings > Engines: Installed engines",
        notes="`sfctl update --engine TAG --check` prints the engine block but is not a "
        "dedicated command.",
        cli="engine list",
    ),
    Capability(
        "engine.install",
        "Download, verify and smoke-test a llama.cpp build.",
        api=("POST", "/api/engine/install"),
        mcp=_g("update_engine"),
        sfctl="engine install",
        panel="Settings > Engines: Install",
        cli="engine install",
    ),
    Capability(
        "engine.activate",
        "Make an installed llama.cpp build the active engine.",
        api=("POST", "/api/engine/activate"),
        mcp=_g("update_engine"),
        panel="Settings > Engines: Make default",
        cli="engine install --activate",
    ),
    Capability(
        "engines.list",
        "Every installed engine with its source, health, users and the default (D98).",
        api=("GET", "/api/engines"),
        sfctl="engine list",
        panel="Settings > Engines: Installed engines",
    ),
    Capability(
        "engines.get",
        "One engine in full: files with checksums, size, options.",
        api=("GET", "/api/engines/{tag}"),
        sfctl="engine show",
        panel="Settings > Engines: Details",
    ),
    Capability(
        "engines.add",
        "Install a fork's release, an archive from a URL or a local build beside the others.",
        api=("POST", "/api/engines/add"),
        sfctl="engine add",
        panel="Settings > Engines: Add custom engine",
    ),
    Capability(
        "engines.describe",
        "Rename an engine or write a note on it.",
        api=("PATCH", "/api/engines/{tag}"),
        sfctl="engine edit",
        panel="Settings > Engines: Details",
    ),
    Capability(
        "engines.remove",
        "Delete an installed engine nothing uses.",
        api=("DELETE", "/api/engines/{tag}"),
        sfctl="engine remove",
        panel="Settings > Engines: Remove",
    ),
    Capability(
        "engines.prune",
        "Remove old official engines nothing uses, to free disk space.",
        api=("POST", "/api/engines/prune"),
        sfctl="engine prune",
        panel="Settings > Engines: Clean up old engines",
    ),
    Capability(
        "engines.set_default",
        "Make an engine the default for every model without a pin or rule.",
        api=("POST", "/api/engines/{tag}/default"),
        sfctl="engine default",
        panel="Settings > Engines: Make default",
    ),
    Capability(
        "engines.rollback",
        "Go back to the previous default engine.",
        api=("POST", "/api/engines/rollback"),
        sfctl="engine rollback",
        panel="Settings > Engines: Back to previous",
    ),
    Capability(
        "engines.check",
        "Check that an engine is intact and runs here.",
        api=("POST", "/api/engines/{tag}/check"),
        sfctl="engine check",
        panel="Settings > Engines: Check",
    ),
    Capability(
        "engines.rules_list",
        "The rules that give matching models an engine.",
        api=("GET", "/api/engines/rules"),
        sfctl="engine rules list",
        panel="Settings > Engines: Rules",
    ),
    Capability(
        "engines.rules_add",
        "Give every model of an architecture or name pattern an engine.",
        api=("POST", "/api/engines/rules"),
        sfctl="engine rules add",
        panel="Settings > Engines: Rules",
    ),
    Capability(
        "engines.rules_remove",
        "Remove an engine rule.",
        api=("DELETE", "/api/engines/rules/{rule_id}"),
        sfctl="engine rules remove",
        panel="Settings > Engines: Rules",
    ),
    Capability(
        "models.engine_get",
        "Which engine a model uses, why, and which others could load it.",
        api=("GET", "/api/models/{model_id}/engine"),
        sfctl="engine for",
        panel="Models tab: details drawer, Engine",
    ),
    Capability(
        "models.engine_set",
        "Pin a model to an engine.",
        api=("PUT", "/api/models/{model_id}/engine"),
        sfctl="engine pin",
        panel="Models tab: details drawer, Engine",
    ),
    Capability(
        "models.engine_unset",
        "Let a pinned model use the default engine, or a rule's, again.",
        sfctl="engine unpin",
        panel="Models tab: details drawer, Engine",
        notes='REST: the route of models.engine_set, with {"engine_tag": null}.',
    ),
    # --- configuration -----------------------------------------------------
    Capability(
        "config.get",
        "Read the effective configuration (secrets redacted).",
        api=("GET", "/api/config"),
        mcp=_g("get_config"),
        sfctl="config get",
        panel="Settings > All settings",
        cli="config",
    ),
    Capability(
        "config.set",
        "Change configuration keys (validated, persisted, restart needs reported).",
        api=("PATCH", "/api/config"),
        mcp=_g("set_config"),
        sfctl="config set",
        panel="Settings > Network and access: Save",
    ),
    Capability(
        "config.schema",
        "Describe every configuration key: type, default, range, level, env override.",
        api=("GET", "/api/settings/schema"),
    ),
    # --- server ------------------------------------------------------------
    Capability(
        "server.restart",
        "Restart the server process (drops in-flight requests and unloads every model).",
        api=("POST", "/api/restart/server"),
        mcp=_w("restart_server"),
        sfctl="recover --restart",
        panel="Settings > Start-up and recovery: Restart server",
    ),
    Capability(
        "status.get",
        "VRAM per GPU, loaded models, queue depth, engine and uptime.",
        api=("GET", "/api/status"),
        mcp=_g("server_status"),
        sfctl="status",
        panel="Status tab",
        cli="ps",
    ),
    Capability(
        "health.get",
        "Is the server up, and can it serve? (the watchdog diagnoses a wedged one).",
        api=("GET", "/health"),
        mcp=_w("health"),
        sfctl="recover",
        panel="Settings > About and updates: Run checks",
        notes="`sfctl recover` with no flags prints the watchdog's health diagnosis.",
        cli="server status",
    ),
    Capability(
        "logs.read",
        "Read the server log, or one model's llama-server log.",
        api=("GET", "/api/logs"),
        mcp=_w("tail_logs"),
        sfctl="logs",
        panel="Settings > Notices and logs: Refresh",
        cli="log stream",
    ),
    # --- GPU sharing -------------------------------------------------------
    Capability(
        "leases.list",
        "List standing GPU leases.",
        api=("GET", "/api/leases"),
        mcp=_g("gpu_leases"),
        sfctl="leases list",
        panel="Settings > Graphics cards: GPU leases",
    ),
    Capability(
        "leases.plan",
        "Who has each GPU until when, what is booked next, who waits.",
        mcp=_g("gpu_plan"),
        sfctl="plan",
        panel="Status tab: Plan",
        notes="D116. GET /api/broker/v1/plan; the broker's routes have their own contract.",
    ),
    Capability(
        "leases.acquire",
        "Reserve GPUs for a holder until released or expired.",
        api=("POST", "/api/leases"),
        mcp=_g("reserve_gpus"),
        sfctl="leases add",
    ),
    Capability(
        "leases.declare_empty",
        "Declare an unreadable lease table empty.",
        api=("POST", "/api/leases/declare-empty"),
        sfctl="leases declare-empty",
        panel="Status tab: GPU leases cannot be read",
    ),
    Capability(
        "leases.release",
        "Release a GPU lease.",
        api=("DELETE", "/api/leases/{lease_id}"),
        mcp=_g("release_gpus"),
        sfctl="leases release",
        panel="Settings > Graphics cards: Release lease",
    ),
    Capability(
        "tenants.list",
        "List the registry of programs sharing the GPUs.",
        api=("GET", "/api/tenants"),
        mcp=_g("gpu_tenants"),
        sfctl="tenants list",
        panel="Settings > Graphics cards: tenants",
    ),
    # --- updates and recovery ---------------------------------------------
    Capability(
        "update.check",
        "Compare the running version with the latest release.",
        api=("GET", "/api/update"),
        mcp=_g("check_updates"),
        sfctl="update --check",
        panel="Settings > About and updates: Check for updates",
        notes="The panel's `Check for engine update` checks llama.cpp builds, not the app.",
        cli="update check",
    ),
    Capability(
        "update.apply",
        "Install the latest release (restarts the server).",
        api=("POST", "/api/update/install"),
        sfctl="update",
        panel="Settings > About and updates: Install",
        cli="update apply",
    ),
    Capability(
        "update.rollback",
        "Roll back to the previous release.",
        api=("POST", "/api/update/rollback"),
        mcp=_w("rollback_update"),
        panel="Settings > About and updates: Roll back",
        cli="update rollback",
    ),
    Capability(
        "recovery.kill_model",
        "Kill one model's llama-server child through the watchdog.",
        mcp=_w("kill_model"),
        sfctl="recover --kill",
    ),
    Capability(
        "recovery.nuke_all",
        "Kill every model child through the watchdog.",
        mcp=_w("nuke_all_models"),
        sfctl="recover --nuke",
    ),
    Capability(
        "recovery.reclaim_orphans",
        "Kill leaked llama-server processes that hold VRAM with no parent.",
        api=("POST", "/api/vram/reclaim"),
        mcp=_w("reclaim_orphan_engines"),
        panel="Settings > Graphics cards: Free this memory",
    ),
    # --- accounts, keys and audit (W3) -------------------------------------
    Capability(
        "auth.status",
        "Is a credential required, who exists, and which listeners are on the network?",
        api=("GET", "/api/auth/status"),
        cli="doctor",
        panel="Settings > Accounts and keys: security posture",
        notes="`studioforge doctor` reports the same posture as findings.",
    ),
    Capability(
        "auth.whoami",
        "Which key am I, what may it do, and when does it stop working? Any valid key may ask.",
        api=("GET", "/api/whoami"),
        sfctl="keys test",
        notes="401 missing_api_key and invalid_api_key tell a missing key from a wrong one.",
    ),
    Capability(
        "keys.list",
        "List API keys (never the tokens).",
        api=("GET", "/api/keys"),
        sfctl="keys list",
        cli="keys list",
        panel="Settings > Accounts and keys: keys table",
        notes="Deliberately not an MCP tool: an agent must not manage the keys that bound it.",
    ),
    Capability(
        "keys.create",
        "Create a named, scoped (read | inference | models | admin) key; the token is shown once.",
        api=("POST", "/api/keys"),
        sfctl="keys create",
        cli="keys create",
        panel="Settings > Accounts and keys: Create key",
    ),
    Capability(
        "keys.revoke",
        "Revoke a key; it stops working immediately.",
        api=("DELETE", "/api/keys/{key_id}"),
        sfctl="keys revoke",
        cli="keys revoke",
        panel="Settings > Accounts and keys: Revoke",
    ),
    Capability(
        "keys.rotate",
        "Give a key a new secret; the old one keeps working for an overlap (24 h by default).",
        api=("POST", "/api/keys/{key_id}/rotate"),
        sfctl="keys rotate",
        cli="keys rotate",
        panel="Settings > Accounts and keys: Rotate",
        notes="The key keeps its id, scope and leases (D101).",
    ),
    Capability(
        "keys.renew",
        "Extend a key's life; the key itself, its scope and its leases stay the same.",
        api=("POST", "/api/keys/{key_id}/renew"),
        sfctl="keys renew",
        cli="keys renew",
        panel="Settings > Accounts and keys: Renew",
        notes="Works for a lapsed key, not for a revoked one (D101).",
    ),
    Capability(
        "keys.update",
        "Rename a key, change its expiry or rate limit, or end a rotation's overlap.",
        api=("PATCH", "/api/keys/{key_id}"),
        sfctl="keys update",
        cli="keys update",
        panel="Settings > Accounts and keys: Edit",
    ),
    Capability(
        "secrets.list",
        "The secrets the server itself holds: set or not, where, and how the last test went.",
        api=("GET", "/api/secrets"),
        cli="secrets list",
        panel="Settings > Accounts and keys: Secrets this server holds",
        notes="hf.token, server.api_key, mcp.pin, cli.key, github.token. Never a value.",
    ),
    Capability(
        "secrets.set",
        "Set or replace one of them.",
        api=("PUT", "/api/secrets/{name}"),
        cli="secrets set",
        panel="Settings > Accounts and keys: Set / Replace",
    ),
    Capability(
        "secrets.test",
        "Try one where it is used and say in words whether it works; changes nothing.",
        api=("POST", "/api/secrets/{name}/test"),
        cli="secrets test",
        panel="Settings > Accounts and keys: Test",
    ),
    Capability(
        "secrets.remove",
        "Forget one of them.",
        api=("DELETE", "/api/secrets/{name}"),
        cli="secrets remove",
        panel="Settings > Accounts and keys: Remove",
    ),
    Capability(
        "auth.lockouts",
        "Which addresses are locked out for wrong credentials, and for how long.",
        api=("GET", "/api/auth/lockouts"),
        panel="Settings > Accounts and keys: Locked out",
        notes="Shown only while an address is locked out. The watchdog keeps its own.",
    ),
    Capability(
        "auth.lockout_clear",
        "Let a locked-out address try again now.",
        api=("DELETE", "/api/auth/lockouts/{address}"),
        panel="Settings > Accounts and keys: Let it try again",
    ),
    Capability(
        "users.list",
        "List the accounts that can sign in to the panel.",
        api=("GET", "/api/users"),
        cli="users list",
        panel="Settings > Accounts and keys: accounts table",
    ),
    Capability(
        "users.create",
        "Create an account (the first is the owner, which satisfies the network-bind rule).",
        api=("POST", "/api/users"),
        cli="users create",
        panel="Settings > Accounts and keys: Create account",
    ),
    Capability(
        "users.password",
        "Change an account's password.",
        api=("POST", "/api/users/password"),
        cli="users passwd",
        panel="Settings > Accounts and keys: Change password",
    ),
    Capability(
        "audit.read",
        "Read the append-only audit log of admin mutations.",
        api=("GET", "/api/audit"),
        cli="audit",
        panel="Settings > Accounts and keys: audit log",
        notes="Filters: actor, action, result, surface, peer, text, since, until. The file "
        "itself is logs/audit.jsonl.",
    ),
    # --- diagnostics and operations (W3) -----------------------------------
    Capability(
        "doctor.run",
        "Check ports, GPU, engine, disk, permissions, certificate, migrations and auth posture.",
        api=("GET", "/api/doctor"),
        cli="doctor",
        panel="Settings > About and updates: Run checks",
    ),
    Capability(
        "support_bundle.create",
        "A zip for bug reports: redacted config, doctor, versions, GPUs and log tails.",
        api=("POST", "/api/support-bundle"),
        cli="support-bundle",
        panel="Settings > About and updates: Download support bundle",
    ),
    Capability(
        "usage.get",
        "Requests, tokens and errors per API key, model and day (counts only, never text).",
        api=("GET", "/api/usage"),
        sfctl="usage",
        panel="Settings > Accounts and keys: Usage by key",
        notes="Deliberately not an MCP tool: who used what is the operator's to read.",
    ),
    Capability(
        "notices.list",
        "What the server thinks a person should know: drives, disks, keys, failures.",
        api=("GET", "/api/notices"),
        sfctl="notices",
        panel="Status tab: Notices",
        notes="Deliberately not an MCP tool: notices name keys and paths.",
    ),
    Capability(
        "notices.read",
        "Mark notices as read.",
        api=("POST", "/api/notices/read"),
        sfctl="notices --mark-read",
        panel="Status tab: Notices: Mark all as read",
    ),
    Capability(
        "notices.test",
        "Send one test notice to the webhook and say whether it arrived.",
        api=("POST", "/api/notices/test"),
        sfctl="notices --test",
        panel="Status tab: Notices: Send a test",
    ),
    Capability(
        "backup.create",
        "A zip of settings: config, per-model settings and notes, engine rules, virtual models.",
        api=("POST", "/api/backup"),
        cli="backup create",
        panel="Settings > About and updates: Download a backup",
        notes="Deliberately not an MCP tool: what bounds an agent is in these settings.",
    ),
    Capability(
        "backup.inspect",
        "Check a settings backup and show what restoring it would change.",
        api=("POST", "/api/backup/inspect"),
        cli="backup inspect",
        panel="Settings > About and updates: Restore from a backup",
    ),
    Capability(
        "backup.restore",
        "Restore a settings backup, all or nothing, after backing up the current state.",
        api=("POST", "/api/backup/restore"),
        cli="backup restore",
        panel="Settings > About and updates: Restore from a backup",
    ),
    Capability(
        "metrics.get",
        "Prometheus text: gateway counters, GPU memory and every loaded model's metrics.",
        api=("GET", "/metrics"),
        panel="Settings > Notices and logs: Metrics",
    ),
    Capability(
        "server.stop",
        "Shut the server down gracefully.",
        api=("POST", "/api/server/stop"),
        cli="server stop",
        notes="The panel has no Stop button on purpose: it would cut off the page that sent it.",
    ),
    Capability(
        "server.start",
        "Start the server in the background and wait until it answers.",
        cli="server start",
        notes="Starts a process, so it cannot be an API route of the process it starts.",
    ),
    Capability(
        "setup.wizard",
        "First run: account, hardware, engine, library, starter model, test chat, exposure.",
        cli="setup",
        panel="/setup page",
    ),
    Capability(
        "db.migrate",
        "Preview (--dry-run) or apply pending database migrations, after a backup.",
        cli="migrate",
    ),
    # --- coverage round (monthly review, F-15): the rest of the management API ---
    Capability(
        "models.introspect",
        "Full detail for one model, including what it is actually running as.",
        api=("GET", "/api/models/{model_id}/introspect"),
        mcp=_g("model_info"),
        sfctl="models info",
    ),
    Capability(
        "models.check_loaded",
        "Ask whether the already-loaded model is good enough before loading another.",
        mcp=_g("check_loaded_model"),
        notes="MCP only: an agent decision aid, no REST route or panel control.",
    ),
    Capability(
        "models.plan",
        "Dry-run a load: placement, context and VRAM, without loading anything.",
        api=("GET", "/api/models/{model_id}/plan"),
        mcp=_g("plan_load"),
        sfctl="models plan",
    ),
    Capability(
        "models.plan_recommended",
        "The plan for the recommended context and parallel slots.",
        api=("GET", "/api/models/{model_id}/plan-recommended"),
    ),
    Capability(
        "models.load_recommended",
        "Load a model at the recommended context and parallel slots.",
        api=("POST", "/api/models/{model_id}/load-recommended"),
        mcp=_g("load_recommended"),
        sfctl="models load-recommended",
    ),
    Capability(
        "models.options",
        "The load options a model supports (context, KV types, slots).",
        api=("GET", "/api/models/{model_id}/options"),
        mcp=_g("model_options"),
        sfctl="models options",
    ),
    Capability(
        "models.restart",
        "Reload a loaded model with its saved settings.",
        api=("POST", "/api/models/{model_id}/restart"),
    ),
    Capability(
        "models.probe",
        "Probe a loaded model with a short request.",
        api=("POST", "/api/models/{model_id}/probe"),
    ),
    Capability(
        "models.profiles",
        "Saved load profiles for a model.",
        api=("GET", "/api/models/{model_id}/profiles"),
    ),
    Capability(
        "models.settings_get",
        "A model's saved settings (priority, TTL, context, flags).",
        api=("GET", "/api/models/{model_id}/settings"),
        sfctl="models settings",
    ),
    Capability(
        "models.settings_replace",
        "Replace a model's saved settings.",
        api=("PUT", "/api/models/{model_id}/settings"),
    ),
    Capability(
        "models.settings_patch",
        "Change some of a model's saved settings; a literal null clears one.",
        api=("PATCH", "/api/models/{model_id}/settings"),
        sfctl="models settings",
    ),
    Capability(
        "models.defaults_list",
        "Every curated launch default, the models it is for, and whether it was measured.",
        api=("GET", "/api/model-defaults"),
        mcp=_g("model_defaults"),
        notes="D115.",
    ),
    Capability(
        "models.default_check",
        "One model against its curated default: in use, fits now, measured, as its maker says.",
        api=("GET", "/api/models/{model_id}/default"),
        mcp=_g("model_defaults"),
    ),
    Capability(
        "models.default_set",
        "Add or correct a curated launch default.",
        api=("PUT", "/api/model-defaults"),
        mcp=_g("set_model_default"),
    ),
    Capability(
        "models.default_delete",
        "Forget a curated default that was added on this machine.",
        api=("DELETE", "/api/model-defaults"),
        mcp=_g("set_model_default"),
    ),
    Capability(
        "models.default_use",
        "Give up a model's own settings for the ones its default names.",
        api=("POST", "/api/models/{model_id}/default/use"),
        mcp=_g("verify_model_default"),
    ),
    Capability(
        "models.default_verify",
        "Measure a curated default on the cards the planner picks.",
        api=("POST", "/api/models/{model_id}/default/verify"),
        mcp=_g("verify_model_default"),
    ),
    Capability(
        "models.template_get",
        "The chat template a model loads with, its reasoning format, and known template problems.",
        mcp=_g("get_model_template"),
        notes=(
            "D82. REST has the raw setting (GET /api/models/{model_id}/settings) "
            "but no diagnostics."
        ),
    ),
    Capability(
        "models.template_set",
        "Override a model's chat template or reasoning format, or go back to the GGUF's template.",
        mcp=_g("set_model_template"),
        notes=(
            "D82. REST equivalent for the setting: PATCH /api/models/{model_id}/settings "
            "with chat_template_file (a path already on the rig) or reasoning_format."
        ),
    ),
    Capability(
        "models.log",
        "The log of one model's engine process.",
        api=("GET", "/api/logs/models/{model_id}"),
    ),
    Capability(
        "models.adapter_scales",
        "Set LoRA adapter scales on a loaded model.",
        api=("POST", "/api/models/{model_id}/adapter-scales"),
    ),
    Capability(
        "adapters.list",
        "List LoRA adapters found on disk.",
        api=("GET", "/api/adapters"),
    ),
    Capability(
        "adapters.scan",
        "Rescan the adapter directory.",
        api=("POST", "/api/adapters/scan"),
    ),
    Capability(
        "adapters.delete",
        "Delete an adapter file.",
        api=("DELETE", "/api/adapters/{adapter_id}"),
    ),
    Capability(
        "virtual_models.create",
        "Create a virtual model (an alias with its own settings).",
        api=("POST", "/api/virtual-models"),
    ),
    Capability(
        "virtual_models.delete",
        "Delete a virtual model.",
        api=("DELETE", "/api/virtual-models/{model_id}"),
    ),
    Capability(
        "benchmark.run",
        "Benchmark a model (prompt and generation throughput).",
        api=("POST", "/api/models/{model_id}/benchmark"),
    ),
    Capability(
        "benchmark.run_parallel",
        "Measure how many concurrent slots a model is actually worth running.",
        api=("POST", "/api/models/{model_id}/benchmark-parallel"),
        mcp=_g("benchmark_parallel"),
    ),
    Capability(
        "benchmark.modes",
        "The benchmark modes available, globally and for one model.",
        api=("GET", "/api/benchmark/modes"),
    ),
    Capability(
        "benchmark.model_modes",
        "The benchmark modes available for one model.",
        api=("GET", "/api/models/{model_id}/benchmark/modes"),
    ),
    Capability(
        "benchmark.history",
        "Stored benchmark results for a model.",
        api=("GET", "/api/models/{model_id}/benchmarks"),
    ),
    Capability(
        "benchmark.tested_configs",
        "Every configuration measured here, for the models in the library.",
        api=("GET", "/api/tested-configs"),
    ),
    Capability(
        "benchmark.parallel_observations",
        "What parallel-slot runs have observed for a model.",
        api=("GET", "/api/models/{model_id}/parallel-observations"),
    ),
    Capability(
        "benchmark.jobs_list",
        "List benchmark jobs.",
        api=("GET", "/api/benchmark/jobs"),
    ),
    Capability(
        "benchmark.jobs_get",
        "One benchmark job's state and result.",
        api=("GET", "/api/benchmark/jobs/{job_id}"),
    ),
    Capability(
        "benchmark.jobs_delete",
        "Cancel or remove a benchmark job.",
        api=("DELETE", "/api/benchmark/jobs/{job_id}"),
    ),
    Capability(
        "downloads.list",
        "List download groups and their progress.",
        api=("GET", "/api/downloads"),
        mcp=_g("list_downloads"),
        sfctl="downloads list",
        panel="Models tab: Add model, Downloads",
    ),
    Capability(
        "downloads.cancel",
        "Cancel a download group.",
        api=("DELETE", "/api/downloads/{group_id}"),
        mcp=_g("cancel_download"),
        sfctl="downloads cancel",
    ),
    Capability(
        "downloads.pause",
        "Pause a download group.",
        api=("POST", "/api/downloads/{group_id}/pause"),
        sfctl="downloads pause",
    ),
    Capability(
        "downloads.resume",
        "Resume a paused download group.",
        api=("POST", "/api/downloads/{group_id}/resume"),
        sfctl="downloads resume",
    ),
    Capability(
        "downloads.leftovers",
        "List stale partial (.part) and moved-aside (.corrupt-*) download files.",
        api=("GET", "/api/downloads/leftovers"),
        sfctl="downloads leftovers",
    ),
    Capability(
        "downloads.leftovers_delete",
        "Delete the stale partial and moved-aside download files (needs confirmation).",
        api=("DELETE", "/api/downloads/leftovers"),
        sfctl="downloads leftovers --delete",
    ),
    Capability(
        "hf.repo",
        "Details of one Hugging Face repository and its quantizations.",
        api=("GET", "/api/hf/repo/{repo_id}"),
        mcp=_g("repo_details"),
        sfctl="models repo",
    ),
    Capability(
        "catalog.list",
        "The curated model catalog.",
        api=("GET", "/api/catalog"),
    ),
    Capability(
        "engine.releases",
        "Engine releases available to install.",
        api=("GET", "/api/engine/releases"),
        sfctl="engine releases",
    ),
    Capability(
        "engine.smoke_test",
        "Smoke test an installed engine build.",
        api=("POST", "/api/engine/smoke-test"),
    ),
    Capability(
        "engine.validate_flags",
        "Check extra engine flags against the active build before saving them.",
        api=("POST", "/api/engine/validate-flags"),
    ),
    Capability(
        "gpus.status",
        "Per-GPU VRAM, utilisation and temperature.",
        api=("GET", "/api/gpus"),
        mcp=_w("gpu_status"),
        sfctl="recover --gpus",
    ),
    Capability(
        "vram.holders",
        "Which processes hold VRAM.",
        api=("GET", "/api/vram/holders"),
        panel="Settings > Graphics cards: GPU leases",
    ),
    Capability(
        "monitor.list",
        "Monitored runs: live tok/s, VRAM vs plan, issues, verdicts, finished runs (D95).",
        api=("GET", "/api/monitor"),
        mcp=_g("monitor_status"),
    ),
    Capability(
        "monitor.get",
        "One monitored run in full: report, issues, fixes, history (D95).",
        api=("GET", "/api/models/{model_id}/monitor"),
        mcp=_g("monitor_status"),
    ),
    Capability(
        "monitor.set",
        "Start, re-spec (auto-fixes) or stop the live monitor on a loaded model (D95).",
        api=("PUT", "/api/models/{model_id}/monitor"),
        mcp=_g("set_monitor"),
    ),
    Capability(
        "monitor.stop",
        "Stop monitoring a model (D95).",
        api=("DELETE", "/api/models/{model_id}/monitor"),
        mcp=_g("set_monitor"),
        notes="MCP: set_monitor(enabled=false).",
    ),
    Capability(
        "monitor.check",
        "Run one monitor check now (D95).",
        api=("POST", "/api/models/{model_id}/monitor/check"),
        mcp=_g("monitor_status"),
        notes="MCP: monitor_status(model_id, check_now=true); never applies a fix.",
    ),
    Capability(
        "evictions.list",
        "Recent evictions and why.",
        api=("GET", "/api/evictions"),
    ),
    Capability(
        "model_gate.get",
        "The model gate (architecture support and size limits) in force.",
        api=("GET", "/api/model-gate"),
    ),
    Capability(
        "capabilities.get",
        "What this server and engine can do, with an optional update check.",
        api=("GET", "/api/capabilities"),
        cli="capabilities",
    ),
    Capability(
        "version.get",
        "Server and engine versions and build id.",
        api=("GET", "/api/version"),
        cli="version",
    ),
    Capability(
        "health.detail",
        "The detailed health report (the open /health is the probe).",
        api=("GET", "/api/health"),
    ),
    Capability(
        "restart.status",
        "Whether a restart is in progress and how it is going.",
        api=("GET", "/api/restart/status"),
    ),
    Capability(
        "restart.backend",
        "Restart the engine backend without restarting the gateway.",
        api=("POST", "/api/restart/backend"),
    ),
    Capability(
        "update.releases",
        "Releases available to update to.",
        api=("GET", "/api/update/releases"),
        cli="update check",
    ),
    Capability(
        "mcp.info",
        "How to connect an MCP client (URLs, auth).",
        api=("GET", "/api/mcp/info"),
        mcp=_g("connection_info"),
    ),
    Capability(
        "openclaw.setup",
        "The OpenClaw provider snippet for this server.",
        api=("GET", "/api/openclaw-setup"),
        sfctl="openclaw-setup",
    ),
    Capability(
        "leases.touch",
        "Extend a standing lease's time to live.",
        api=("POST", "/api/leases/{lease_id}/touch"),
        mcp=_g("touch_lease"),
        sfctl="leases touch",
    ),
    Capability(
        "leases.renew",
        "Renew a standing lease (Kubernetes-style: renew_time stamped by the server).",
        api=("PATCH", "/api/leases/{lease_id}"),
        mcp=_g("renew_lease"),
    ),
    Capability(
        "tenants.register",
        "Register a VRAM tenant (name, vacate endpoint).",
        api=("POST", "/api/tenants/register"),
    ),
    Capability(
        "tenants.get",
        "One registered tenant.",
        api=("GET", "/api/tenants/{name}"),
    ),
    Capability(
        "tenants.delete",
        "Remove a registered tenant.",
        api=("DELETE", "/api/tenants/{name}"),
    ),
    Capability(
        "tenants.warm",
        "Ask a tenant to warm up (take its GPUs back).",
        api=("POST", "/api/tenants/{name}/warm"),
        sfctl="tenants warm",
    ),
    Capability(
        "recovery.get_config",
        "Read the configuration through the watchdog (works while the server is down).",
        mcp=_w("get_config"),
        sfctl="recover --config",
        notes="The server's own route is config.get; this one answers when the server does not.",
    ),
    Capability(
        "recovery.set_config",
        "Change configuration through the watchdog (works while the server is down).",
        mcp=_w("set_config"),
        notes="Watchdog MCP only; the server's own route is config.set.",
    ),
    # --- inference surfaces (the OpenAI- and Anthropic-compatible gateway) ---
    Capability(
        "inference.models_list",
        "OpenAI-compatible model list.",
        api=("GET", "/v1/models"),
    ),
    Capability(
        "inference.models_get",
        "OpenAI-compatible single model.",
        api=("GET", "/v1/models/{model_id}"),
    ),
    Capability(
        "inference.chat",
        "OpenAI-compatible chat completions (streaming and tools).",
        api=("POST", "/v1/chat/completions"),
        sfctl="chat",
        panel="Test chat tab",
    ),
    Capability(
        "inference.completions",
        "OpenAI-compatible text completions.",
        api=("POST", "/v1/completions"),
    ),
    Capability(
        "inference.embeddings",
        "OpenAI-compatible embeddings.",
        api=("POST", "/v1/embeddings"),
    ),
    Capability(
        "inference.rerank",
        "Rerank documents against a query.",
        api=("POST", "/v1/rerank"),
    ),
    Capability(
        "inference.tokenize",
        "Tokenize text with the loaded model's tokenizer.",
        api=("POST", "/v1/tokenize"),
    ),
    Capability(
        "inference.messages",
        "Anthropic-compatible Messages API.",
        api=("POST", "/v1/messages"),
    ),
    Capability(
        "inference.responses",
        "OpenAI Responses API.",
        api=("POST", "/v1/responses"),
    ),
)

BY_ID: dict[str, Capability] = {c.id: c for c in CAPABILITIES}

if len(BY_ID) != len(CAPABILITIES):  # pragma: no cover - import-time guard
    raise RuntimeError("duplicate capability id in capability_registry.CAPABILITIES")


def missing_surfaces() -> dict[str, list[str]]:
    """``{capability id: [surfaces that do not exist yet]}`` for every partial capability."""
    return {c.id: c.missing() for c in CAPABILITIES if c.missing()}


def missing_cli() -> list[str]:
    """Capability ids that have no ``studioforge`` command yet."""
    return [c.id for c in CAPABILITIES if c.cli is None]


def export() -> dict[str, Any]:
    """The registry as plain data (``docs/contracts/capabilities.json``)."""
    return {
        "capabilities": [c.to_dict() for c in sorted(CAPABILITIES, key=lambda c: c.id)],
        "surfaces": ["api", "mcp", "sfctl", "panel", "cli"],
    }

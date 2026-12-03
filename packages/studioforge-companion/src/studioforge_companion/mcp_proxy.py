"""``sfctl mcp``: one stdio MCP server that merges the server's TWO HTTP MCPs.

Why merge two upstreams instead of one
--------------------------------------
StudioForge splits its control plane deliberately:

* the **management** MCP lives inside the main app (``<url>/mcp``) and can do
  everything -- list/load/unload/download/delete models, read config;
* the **recovery** MCP lives in the *watchdog*, a separate process on a separate
  port (``<watchdog_url>/mcp``, default 1235), and can restart the app, kill a
  stuck model child, nuke every model, tail logs and roll back an update.

The whole point of that split is that the watchdog answers when the main app
does not. So this proxy connects to each upstream **lazily and independently**:
one being down never fails the stdio session, never removes the other's tools,
and never breaks the agent's session. With the main app wedged, the agent still
sees ``restart_server`` and can fix the box; the management tools remain listed
(so the agent knows they exist) but return a tool-result error telling it to run
``restart_server`` first.

Why the ``recovery_`` prefix
----------------------------
Both upstreams expose ``get_config``/``set_config``, and the watchdog has its own
``health``. Merging them into one namespace needs a deterministic rule, and the
rule is: **management keeps the bare name; every watchdog tool is prefixed
``recovery_`` unless it is on an explicit allowlist.** Management is the
everyday surface, so it stays unadorned. The allowlist
(:data:`WATCHDOG_UNPREFIXED`) is the watchdog's own vocabulary --
``restart_server``, ``kill_model``, ``nuke_all_models``, ``tail_logs``,
``gpu_status``, ``rollback_update``, ``reclaim_orphan_engines`` -- and those
keep their names.

Note that this is an ALLOWLIST, not collision detection, and the difference is
visible: the watchdog's ``health`` collides with nothing on the management
plane and is still exposed as ``recovery_health``, because it is not on the
list. That is deliberate. Prefixing a name that did not need it costs an agent
nothing; failing to prefix one that turns out to collide silently shadows a
management tool with a recovery tool, which is the one outcome this design
must never produce -- so an unknown watchdog name is prefixed by default.

Transport failures become tool-result *errors* (``is_error=True``), never
protocol errors: an MCP client that gets a protocol error may drop the whole
session, which is exactly the outcome this design exists to prevent.
"""

from __future__ import annotations

try:  # the MCP SDK builds its client with httpx2; match it exactly
    from httpx2 import Timeout as _Timeout
except ImportError:  # pragma: no cover - older SDKs are on httpx
    from httpx import Timeout as _Timeout
import contextlib
import json
import time
from collections.abc import AsyncIterator
from contextlib import AsyncExitStack
from dataclasses import dataclass, field
from typing import Any

import anyio
import mcp.types as types
from mcp import Client

# ``create_mcp_http_client`` is the SDK's documented way to give a transport
# custom headers (its own docstring shows the Bearer-token case), but
# ``mcp.client.streamable_http`` declares no ``__all__``, so a strict type
# checker treats the name as a non-exported re-export. The ignore is about that
# packaging detail only.
from mcp.client.streamable_http import (  # type: ignore[attr-defined]
    create_mcp_http_client,
    streamable_http_client,
)
from mcp.server.context import ServerRequestContext
from mcp.server.lowlevel import Server

from studioforge_companion.config import ServerProfile, valid_port

PROXY_NAME = "studioforge"
# Derived, not hardcoded: this read 0.1.0 out of a 0.2.0 package, and the
# value is what `initialize` advertises in serverInfo.
try:  # pragma: no cover - trivial, and the fallback is exercised below
    from importlib.metadata import version as _pkg_version

    PROXY_VERSION = _pkg_version("studioforge-companion")
except Exception:  # not installed as a distribution (a source checkout)
    PROXY_VERSION = "0+unknown"

#: Prefix applied to watchdog tools whose names would otherwise collide.
RECOVERY_PREFIX = "recovery_"

#: Watchdog tools that exist nowhere else, so they keep their own names. Keeping
#: ``restart_server`` unprefixed matters: it is the name the error message for a
#: down management tool tells the agent to call.
WATCHDOG_UNPREFIXED: frozenset[str] = frozenset(
    {
        "restart_server",
        "kill_model",
        "nuke_all_models",
        "tail_logs",
        "gpu_status",
        "rollback_update",
        "reclaim_orphan_engines",
    }
)

#: How long a successful ``list_tools`` is reused. Short, because an upstream
#: coming back should show up in the agent's next tool list, not minutes later.
TOOL_CACHE_TTL_S = 30.0

#: How long a *failure* is remembered before retrying. Shorter still, but
#: non-zero so a hard-down server does not add a connect timeout to every call.
TOOL_FAILURE_TTL_S = 5.0

#: Advertised when the main app has never answered. The management tools must
#: still appear -- an agent that cannot see ``load_model`` does not know the
#: capability exists -- and invoking one returns a clear "restart first" error.
MANAGEMENT_FALLBACK_TOOLS: tuple[tuple[str, str], ...] = (
    ("list_models", "Start here. Every model, newest download first, with how to load it."),
    ("model_options", "Every loading option for ONE model: all context sizes, with speeds."),
    ("model_info", "Full detail for one model, including what it is actually running as."),
    ("load_model", "Load a model into VRAM now, returning once it is serving."),
    (
        "load_recommended",
        "Say the model and the context you need; the server picks the GPUs, the KV "
        "cache and the slot count and loads at exactly that context.",
    ),
    ("unload_model", "Unload a model, freeing its VRAM immediately."),
    (
        "pin_model",
        "Keep a model loaded at all times: no idle TTL, never evicted, loaded at "
        "startup and reloaded if it goes down. pinned=false removes the pin. Not "
        "needed for on-demand use -- any model loads itself when /v1 names it.",
    ),
    (
        "get_model_template",
        "The chat template a model loads with, its reasoning format, and known "
        "template problems (e.g. why a model answers HTTP 500 on chat or tool requests).",
    ),
    (
        "set_model_template",
        "Admin: override a model's chat template or reasoning format (applies at its "
        "next load), or reset=true to go back to the GGUF's own template.",
    ),
    (
        "reserve_gpus",
        "Give specific GPUs to one model (or hold them for an outside program) until "
        "released or idle; nothing else loads there meanwhile.",
    ),
    ("release_gpus", "End a GPU reservation early by its lease id."),
    ("search_models", "Find GGUF repos on HuggingFace. One compact row per repo."),
    (
        "repo_details",
        "One HuggingFace repo in full: quant sizes, fit, and the context matrix.",
    ),
    (
        "download_model",
        "Queue a GGUF model download from HuggingFace (pick exactly with file or group_id).",
    ),
    ("list_downloads", "The download queue, one row per file: progress, errors, verification."),
    ("cancel_download", "Cancel one download group by its group_id (confirm=true)."),
    ("delete_model", "Remove a model from the registry, optionally deleting its GGUF files."),
    (
        "server_status",
        "Live snapshot: VRAM, who is holding it, loaded models, queue, engine.",
    ),
    ("test_model", "Smoke-test a model end to end and report its speed."),
    (
        "benchmark_parallel",
        "Measure how many concurrent slots this model is worth running, so "
        "recommended_parallel stops being an estimate.",
    ),
    ("get_config", "Read the effective configuration, with secrets redacted."),
    ("set_config", "Change configuration values, validate them, and persist to disk."),
    (
        "check_updates",
        "Is a newer llama.cpp engine build installable on this box, and is StudioForge current?",
    ),
    (
        "update_engine",
        "Admin, confirm=true: install and smoke-test an official prebuilt llama.cpp build; "
        "activate=true switches new loads to it (loaded models keep theirs).",
    ),
    ("connection_info", "Every address this server can be reached on, best first."),
)


#: Ceiling on the one fetch that happens before the agent has a tool list.
INSTRUCTIONS_FETCH_TIMEOUT_S = 5.0

#: Ceiling on the forwarded text. The management server's INSTRUCTIONS are
#: ~12k characters today (measured 2026-09-04: 12,099) and ride into every
#: session's context; a server that answered with a megabyte -- a bug, or
#: not our server at all -- must not turn the handshake into a context bomb.
#: Cut at a line boundary with a marker, so the agent knows it read a prefix.
UPSTREAM_INSTRUCTIONS_MAX_CHARS = 24_000
UPSTREAM_TRUNCATED_MARK = (
    "[... the server's guidance was cut here: it exceeded the proxy's limit ...]"
)

#: Separates this proxy's own guidance from the management server's, which is
#: forwarded verbatim behind it. Two strings, not one merged one: the server's
#: INSTRUCTIONS are edited on the rig and shipped with the server, and silently
#: rewriting them here is how the two drift apart. The divider is what tells an
#: agent that the text below it describes the server rather than this bridge.
UPSTREAM_DIVIDER = "--- Advice from the StudioForge server itself ---"


def bound_upstream_instructions(text: str | None) -> str:
    """The upstream's guidance, stripped and capped at :data:`UPSTREAM_INSTRUCTIONS_MAX_CHARS`.

    Cut at the last line break inside the budget so a sentence is never split
    mid-word, and ended with :data:`UPSTREAM_TRUNCATED_MARK` so the reader
    knows it has a prefix. Empty in, empty out.
    """
    stripped = (text or "").strip()
    if len(stripped) <= UPSTREAM_INSTRUCTIONS_MAX_CHARS:
        return stripped
    budget = UPSTREAM_INSTRUCTIONS_MAX_CHARS - len(UPSTREAM_TRUNCATED_MARK) - 2
    head = stripped[:budget]
    cut = head.rfind("\n")
    if cut > budget // 2:
        head = head[:cut]
    return f"{head.rstrip()}\n\n{UPSTREAM_TRUNCATED_MARK}"


#: Upper bound on a failure description. A misbehaving upstream can return a
#: multi-kilobyte validation dump, and pasting that into a tool result or a
#: terminal buries the one fact that matters.
MAX_ERROR_CHARS = 200


def describe_exception(exc: BaseException) -> str:
    """One short, readable line from a failure, flattening ``ExceptionGroup``s.

    anyio task groups wrap a refused connection in an ``ExceptionGroup`` whose
    ``str()`` is "unhandled errors in a TaskGroup (1 sub-exception)" -- true and
    useless. The user needs the cause, so the group is unwrapped and trimmed.
    """
    if isinstance(exc, BaseExceptionGroup):
        parts = [describe_exception(sub) for sub in exc.exceptions]
        unique = list(dict.fromkeys(parts))
        return _trim("; ".join(unique) or exc.__class__.__name__)
    text = " ".join(str(exc).split())
    return _trim(f"{exc.__class__.__name__}: {text}" if text else exc.__class__.__name__)


def _trim(text: str) -> str:
    return text if len(text) <= MAX_ERROR_CHARS else text[: MAX_ERROR_CHARS - 3] + "..."


def _fallback_schema() -> dict[str, Any]:
    """Permissive schema for a tool we have not been able to introspect yet."""
    return {"type": "object", "properties": {}, "additionalProperties": True}


@dataclass
class UpstreamTool:
    """One tool as re-advertised locally, plus where to send it."""

    exposed_name: str
    remote_name: str
    upstream: Upstream
    tool: types.Tool


@dataclass
class Upstream:
    """A lazily-connected HTTP MCP endpoint.

    No session is held open between calls. A held session across a server
    restart is worse than useless -- it looks alive and fails at the worst
    moment -- and a fresh handshake per call costs milliseconds on a LAN.
    """

    label: str
    url: str
    api_key: str | None = None
    timeout_s: float = 120.0
    #: ``recovery_`` handling only applies to the watchdog.
    is_watchdog: bool = False

    _tools: list[types.Tool] | None = field(default=None, init=False, repr=False)
    _fetched_at: float = field(default=0.0, init=False, repr=False)
    _last_error: str | None = field(default=None, init=False, repr=False)
    _instructions: str | None = field(default=None, init=False, repr=False)
    _instructions_at: float = field(default=0.0, init=False, repr=False)

    @property
    def last_error(self) -> str | None:
        return self._last_error

    @property
    def reachable(self) -> bool:
        return self._tools is not None and self._last_error is None

    @contextlib.asynccontextmanager
    async def _session(self) -> AsyncIterator[Client]:
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        async with AsyncExitStack() as stack:
            # timeout_s was declared and never passed, so calls fell back to the
            # SDK default read timeout (300s). A cold load of a large model runs
            # longer than that, and the failure was reported as "the server is
            # not answering, try restart_server" while the load was progressing.
            #
            # Only READ is stretched. Connect/write/pool stay at the SDK's 30s:
            # a flat timeout_s would make an unreachable host hang for the full
            # ten minutes instead of failing fast, which is a worse bug than the
            # one being fixed.
            http = await stack.enter_async_context(
                create_mcp_http_client(headers=headers, timeout=_Timeout(30.0, read=self.timeout_s))
            )
            transport = streamable_http_client(self.url, http_client=http)
            client = await stack.enter_async_context(Client(transport))
            yield client

    async def list_tools(self, *, refresh: bool = False) -> list[types.Tool]:
        """Cached tool list. Raises on failure so the caller can substitute."""
        now = time.monotonic()
        age = now - self._fetched_at
        fresh_ttl = TOOL_FAILURE_TTL_S if self._last_error else TOOL_CACHE_TTL_S
        if not refresh and self._tools is not None and age < fresh_ttl:
            return self._tools
        if not refresh and self._last_error is not None and age < TOOL_FAILURE_TTL_S:
            raise RuntimeError(self._last_error)
        try:
            async with self._session() as client:
                result = await client.list_tools()
        except Exception as exc:
            self._fetched_at = now
            self._last_error = describe_exception(exc)
            raise RuntimeError(self._last_error) from None
        self._tools = list(result.tools)
        self._fetched_at = now
        self._last_error = None
        return self._tools

    async def instructions(self, *, refresh: bool = False) -> str | None:
        """The upstream's own ``instructions`` from ``initialize``, or ``None``.

        Best-effort by design: this is guidance, not a capability, so an
        upstream that is down or silent must never fail the handshake the agent
        is trying to complete. Cached on the same clocks as
        :meth:`list_tools` -- a server whose INSTRUCTIONS changed with a
        restart shows up in the next session, not minutes later.
        """
        now = time.monotonic()
        age = now - self._instructions_at
        if not refresh and self._instructions_at and age < TOOL_CACHE_TTL_S:
            return self._instructions
        failed_recently = self._instructions is None and age < TOOL_FAILURE_TTL_S
        if not refresh and self._instructions_at and failed_recently:
            return None
        # Hard-bounded, unlike every other call here. This one runs before the
        # agent's tool list exists, so a host that black-holes packets would
        # otherwise hold the whole session behind the transport's 30s connect
        # timeout -- to fetch text. A silent upstream simply loses its
        # paragraphs.
        text: str | None = None
        try:
            with anyio.move_on_after(INSTRUCTIONS_FETCH_TIMEOUT_S):
                async with self._session() as client:
                    text = client.instructions
        except Exception:  # noqa: BLE001 - guidance is never load-bearing
            self._instructions = None
            self._instructions_at = now
            return None
        self._instructions = text or None
        self._instructions_at = now
        return self._instructions

    async def call(self, name: str, arguments: dict[str, Any] | None) -> types.CallToolResult:
        """Forward one call, verbatim in and verbatim out."""
        async with self._session() as client:
            result = await client.call_tool(name, arguments or {})
        self._last_error = None
        return result


def _error_result(text: str) -> types.CallToolResult:
    return types.CallToolResult(content=[types.TextContent(type="text", text=text)], is_error=True)


def expose_name(remote_name: str, *, is_watchdog: bool) -> str:
    """Apply the naming rule. See the module docstring for why it is this way."""
    if not is_watchdog or remote_name in WATCHDOG_UNPREFIXED:
        return remote_name
    if remote_name.startswith(RECOVERY_PREFIX):
        return remote_name
    return f"{RECOVERY_PREFIX}{remote_name}"


def _annotate(tool: types.Tool, suffix: str) -> types.Tool:
    description = (tool.description or "").rstrip()
    return tool.model_copy(update={"description": f"{description}\n\n{suffix}".strip()})


class McpProxy:
    """Merges the management and recovery upstreams into one stdio MCP server."""

    def __init__(self, profile: ServerProfile) -> None:
        self.profile = profile
        self.management = Upstream(
            label="management",
            url=profile.mcp_url,
            api_key=profile.api_key,
            is_watchdog=False,
        )
        self.watchdog = Upstream(
            label="recovery",
            url=profile.watchdog_mcp_url,
            api_key=profile.api_key,
            is_watchdog=True,
        )

    # -- tool table --------------------------------------------------------

    async def build_table(self) -> dict[str, UpstreamTool]:
        """Current merged tool table, one entry per exposed name.

        Management is built first so a watchdog tool can never shadow it, which
        is the invariant the ``recovery_`` rule exists to guarantee.
        """
        table: dict[str, UpstreamTool] = {}

        try:
            tools = await self.management.list_tools()
        except RuntimeError:
            note = (
                "NOTE: the main StudioForge server is not answering right now "
                "(%s). Calling this tool will fail until it is back -- use "
                "`restart_server` (watchdog) first. `check_loaded_model` is not "
                "in this list, so the load gate cannot be answered while the "
                "server is down: bring it back, then ask."
                % (self.management.last_error or "unreachable")
            )
            for name, description in MANAGEMENT_FALLBACK_TOOLS:
                tool = types.Tool(
                    name=name,
                    description=f"{description}\n\n{note}",
                    input_schema=_fallback_schema(),
                )
                table[name] = UpstreamTool(name, name, self.management, tool)
        else:
            for tool in tools:
                table[tool.name] = UpstreamTool(tool.name, tool.name, self.management, tool)

        try:
            watchdog_tools = await self.watchdog.list_tools()
        except RuntimeError:
            # Nothing to substitute: with no watchdog there is no recovery, and
            # advertising phantom recovery tools would be actively misleading.
            return table

        for tool in watchdog_tools:
            exposed = expose_name(tool.name, is_watchdog=True)
            renamed = tool.model_copy(update={"name": exposed})
            if exposed != tool.name:
                renamed = _annotate(
                    renamed,
                    f"(watchdog tool `{tool.name}`, exposed as `{exposed}` because the main "
                    f"server also has a `{tool.name}`. Works even when the main server is down.)",
                )
            else:
                renamed = _annotate(
                    renamed, "(watchdog tool: works even when the main server is down.)"
                )
            # setdefault, not assignment: management is built first and wins.
            # A watchdog tool whose exposed name already exists would
            # otherwise shadow it, which is what the prefixing exists to stop.
            table.setdefault(exposed, UpstreamTool(exposed, tool.name, self.watchdog, renamed))
        return table

    # -- MCP handlers ------------------------------------------------------

    async def on_list_tools(
        self, _ctx: ServerRequestContext[Any], _params: types.PaginatedRequestParams | None
    ) -> types.ListToolsResult:
        table = await self.build_table()
        return types.ListToolsResult(tools=[entry.tool for entry in table.values()])

    async def on_call_tool(
        self, _ctx: ServerRequestContext[Any], params: types.CallToolRequestParams
    ) -> types.CallToolResult:
        table = await self.build_table()
        entry = table.get(params.name)
        if entry is None:
            known = ", ".join(sorted(table)) or "(none -- no upstream is reachable)"
            return _error_result(f"unknown tool {params.name!r}. Available tools: {known}")

        upstream = entry.upstream
        try:
            return await upstream.call(entry.remote_name, params.arguments)
        except Exception as exc:
            detail = describe_exception(exc)
            upstream._last_error = detail  # noqa: SLF001 - same module, cache the failure
            upstream._fetched_at = time.monotonic()  # noqa: SLF001
            if upstream.is_watchdog:
                return _error_result(
                    f"the StudioForge watchdog at {upstream.url} is not answering "
                    f"({detail}). Recovery tools are unavailable; the watchdog process "
                    f"itself may need to be started on the host."
                )
            return _error_result(
                f"the main StudioForge server at {upstream.url} is not answering "
                f"({detail}). It may be wedged or stopped. Try the watchdog tool "
                f"`restart_server` (it runs in a separate process on "
                f"{self.profile.effective_watchdog_url} and stays available), then retry "
                f"`{entry.exposed_name}`."
            )

    # -- serving -----------------------------------------------------------

    def instructions(self, upstream: str | None = None) -> str:
        """Explain the merged namespace to the agent reading it.

        ``upstream`` is the management server's own ``instructions`` string
        (see :meth:`Upstream.instructions`). It is appended rather than
        substituted: the proxy's own text is the only place the merged
        namespace, the ``recovery_`` rule and the "the watchdog still answers"
        contract are explained, and the server knows nothing about any of them.
        Everything the server teaches that this text cannot -- the recipes, the
        placement story, the loading ladder -- rides along behind a divider.
        """
        recovery_prefixed = ", ".join(
            f"`{RECOVERY_PREFIX}{n}`" for n in ("health", "get_config", "set_config")
        )
        unprefixed = ", ".join(f"`{n}`" for n in sorted(WATCHDOG_UNPREFIXED))
        own = (
            f"Control plane for the StudioForge LLM server at {self.profile.url}.\n\n"
            # D52: the gate has to be taught HERE too, not only in the management
            # server's own INSTRUCTIONS -- this stdio proxy builds its own string,
            # and `sfctl mcp` is exactly the path OpenClaw reaches the server by.
            # A routing primitive whose whole value is being asked FIRST is worth
            # nothing if the text the agent actually reads still opens with
            # "start by listing models".
            "BEFORE YOU CHOOSE OR LOAD ANYTHING, ask whether what is already loaded "
            'will do: `check_loaded_model(min_params="20b", vision=true)` takes a size '
            "bar in billions plus capability tags (vision, audio, tools, thinking, "
            'uncensored, or free-form `tags=["coding"]`). answer "yes" -> send the work '
            "to POST /v1/chat/completions with the `model` id it returns and load "
            'nothing; "no" -> `reason` names the gap, then pick and load a model as '
            'below, or fall back to another provider. A bar it cannot verify is a "no". '
            "The gate is for choosing: a model you already intend to use loads on demand "
            "when a request names it, so 'nothing is loaded' is not a reason to fall back.\n\n"
            # The refusal branch and the identity line: everything below this
            # point is about choosing a model, and neither of these is. An
            # agent that reads only the first screen of a merged tool list has
            # to come away knowing that a 507 is not always "too big" and that
            # it must say who it is.
            "WHEN A LOAD OR A /v1 REQUEST IS REFUSED, BRANCH ON error.code, NOT THE PROSE: "
            "507 gpu_leased = the cards are leased to someone else -- read "
            "error.studioforge.lease.kind: `benchmark` owns the cards for the run, stand "
            "down (no loads, no polling); `render`/`agent` wait retry_after_s and re-ask. "
            "507 insufficient_vram = does not fit, read suggestions, never retry unchanged. "
            "503 priority_hold / model_busy = wait Retry-After. 400 context_exceeded = your "
            "prompt is larger than the slot (error.studioforge.ctx_per_slot): shorten or "
            "load_recommended larger. `server_status().leases[]` shows every lease with "
            "kind and retry_after_s before you meet it.\n\n"
            "IDENTIFY YOURSELF: X-SF-Client: <your agent name> on every /v1 request, the "
            "same name as your `client` tag on other rig services; send `priority` (1 a person is "
            "waiting, 2 a dispatched agent, 3/omitted background) in the chat body.\n\n"
            "START WITH `list_models` -- it returns the model catalog newest-download-first; "
            "every model has `options` rows (one per context size) with `fits`, `devices`, "
            "`max_parallel`, estimated and measured tokens/sec, and a `load_args` object. "
            "Pick the row marked `recommended: true` (or call `model_options` for the full table "
            "if you need a different context size or more concurrency) and pass its `load_args` "
            "verbatim to `load_model`. Inference is NOT here -- use the OpenAI-compatible HTTP "
            "API on the server (POST /v1/chat/completions); naming an unloaded model there loads "
            "it just-in-time -- pinned or not, so pin_model is never needed for on-demand use. "
            "Never save a device_override on an on-demand model: while any one of those cards "
            "is leased every on-demand load is refused 507 gpu_leased (save allowed_devices "
            "instead).\n\n"
            "To get a NEW model: `search_models` for compact repo rows (no file sizes exist at "
            "search time), then `repo_details(repo_id)` for that repo's real per-quant sizes, "
            "fit verdicts and the context each GPU placement reaches, then "
            "`download_model(repo_id, quant)`. It appears in `list_models` when it lands.\n\n"
            "Two upstreams are merged into this one tool list:\n"
            "  1. MANAGEMENT (the main app): models, loading, config, status. "
            "These keep their plain names, e.g. `list_models`, `load_model`, "
            "`get_config`, `server_status`.\n"
            f"  2. RECOVERY (the watchdog, a separate process on "
            f"{self.profile.effective_watchdog_url}): {unprefixed}, plus "
            f"{recovery_prefixed}.\n\n"
            f"Naming rule: watchdog tools whose names collide with a management tool are "
            f"exposed with a `{RECOVERY_PREFIX}` prefix (so `{RECOVERY_PREFIX}get_config` is the "
            "watchdog's own config, `get_config` is the server's). Watchdog-only tools keep "
            "their names.\n\n"
            "IMPORTANT: the `recovery_*` tools and the watchdog-only tools KEEP WORKING WHEN "
            "THE MAIN SERVER IS DOWN -- that is why they are separate. If a management tool "
            "reports the main server unreachable, call `restart_server`, then retry.\n\n"
            "If VRAM is missing, `server_status` says who holds it: `vram_orphan_count` above "
            "zero means leaked llama-server processes with nothing waiting on them, and "
            "`reclaim_orphan_engines` kills exactly those (never somebody's live child).\n\n"
            "The whole rig -- this server plus the image service that shares its GPUs, the "
            "lease etiquette, the identity and priority rules -- is one page: "
            "docs/OPENCLAW-RIG.md in the StudioForge repository."
        )
        text = bound_upstream_instructions(upstream)
        if not text:
            return own
        return f"{own}\n\n{UPSTREAM_DIVIDER}\n\n{text}"

    async def adopt_reported_watchdog_port(self) -> int | None:
        """Point the recovery upstream at the port the server says its watchdog uses.

        The profile's fallback is the default ``watchdog.port`` (1235) on the
        gateway's host; a rig that moved its watchdog reports the real port in
        ``connection_info``. Skipped when the profile names a ``watchdog_url``
        (an explicit URL always wins). Best-effort and bounded like the
        instructions fetch: any failure keeps the fallback. Returns the port
        adopted, or ``None``.
        """
        if self.profile.watchdog_url:
            return None
        port: int | None = None
        try:
            with anyio.move_on_after(INSTRUCTIONS_FETCH_TIMEOUT_S):
                port = reported_watchdog_port(await self.management.call("connection_info", {}))
        except Exception:  # noqa: BLE001 - an older or unreachable server keeps the default
            return None
        if port is None:
            return None
        self.profile = self.profile.with_reported_watchdog_port(port)
        self.watchdog.url = self.profile.watchdog_mcp_url
        return port

    def build_server(self, upstream_instructions: str | None = None) -> Server[Any]:
        return Server(
            PROXY_NAME,
            version=PROXY_VERSION,
            instructions=self.instructions(upstream_instructions),
            on_list_tools=self.on_list_tools,
            on_call_tool=self.on_call_tool,
        )

    async def serve_stdio(self) -> None:
        """Run the proxy on stdin/stdout, the transport OpenClaw registers."""
        from mcp import stdio_server

        # One best-effort fetch at start: `instructions` is handed to the
        # client in the `initialize` result, so there is no later moment to
        # deliver it. A down server costs one short connect attempt and the
        # proxy serves its own text, exactly as it did before.
        upstream_text = await self.management.instructions()
        if upstream_text is not None:
            # The server answered, so it can also say where its watchdog is.
            await self.adopt_reported_watchdog_port()
        server = self.build_server(upstream_text)
        async with stdio_server() as (read_stream, write_stream):
            await server.run(read_stream, write_stream, server.create_initialization_options())


async def call_watchdog_tool(
    profile: ServerProfile, name: str, arguments: dict[str, Any] | None = None
) -> types.CallToolResult:
    """One-shot call against the watchdog's MCP, used by ``sfctl recover``.

    ``recover`` deliberately does not go through the main app's HTTP API: the
    situation it exists for is the main app being unreachable.
    """
    upstream = Upstream(
        label="recovery",
        url=profile.watchdog_mcp_url,
        api_key=profile.api_key,
        is_watchdog=True,
    )
    return await upstream.call(name, arguments)


async def probe_watchdog_auth(profile: ServerProfile, *, timeout_s: float = 5.0) -> str:
    """``"ok"`` | ``"unauthorized"`` | ``"unreachable"`` -- what the watchdog says to us.

    The MCP client collapses every non-2xx into "Server returned an error
    response", which hides the one distinction the operator needs after a
    failed ``recover``: is the watchdog DOWN, or is it UP and refusing our
    credential? One plain HTTP round-trip with the profile's credential tells
    them apart; ``/health`` alone would not, because it is deliberately open.
    """
    import httpx

    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json, text/event-stream",
    }
    if profile.api_key:
        headers["Authorization"] = f"Bearer {profile.api_key}"
    body = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": {
            "protocolVersion": "2025-03-26",
            "capabilities": {},
            "clientInfo": {"name": "sfctl-probe", "version": "0"},
        },
    }
    try:
        async with httpx.AsyncClient(timeout=timeout_s) as client:
            response = await client.post(profile.watchdog_mcp_url, json=body, headers=headers)
            # A successful `initialize` ALLOCATES a session on the watchdog,
            # and this probe never sent `notifications/initialized` and never
            # tore one down -- so every failed `recover` left a half-open
            # session behind on the one process whose job is to still be
            # working when everything else is not. Streamable-HTTP's own
            # teardown is DELETE with the session id. Best-effort: the answer
            # to the question being asked is already in `status_code`, and a
            # watchdog that will not close a session must not turn a
            # diagnostic into an error.
            session_id = response.headers.get("mcp-session-id")
            if session_id and response.status_code < 400:
                with contextlib.suppress(Exception):
                    await client.delete(
                        profile.watchdog_mcp_url,
                        headers={**headers, "mcp-session-id": session_id},
                    )
    except Exception:  # noqa: BLE001 - any transport failure is "unreachable"
        return "unreachable"
    if response.status_code in (401, 403):
        return "unauthorized"
    return "ok"


def reported_watchdog_port(result: types.CallToolResult) -> int | None:
    """``watchdog_port`` from a ``connection_info`` result, or ``None``.

    Read from the structured content when there is one (bare, or wrapped in
    ``result``), else from the JSON text block every StudioForge tool returns.
    """
    if result.is_error:
        return None
    payload: Any = result.structured_content
    if isinstance(payload, dict) and "watchdog_port" not in payload:
        payload = payload.get("result")
    if not isinstance(payload, dict):
        try:
            payload = json.loads(result_text(result))
        except ValueError:
            return None
    return valid_port(payload.get("watchdog_port")) if isinstance(payload, dict) else None


def result_text(result: types.CallToolResult) -> str:
    """Flatten a tool result's text blocks for terminal display."""
    parts: list[str] = []
    for block in result.content:
        text = getattr(block, "text", None)
        if isinstance(text, str):
            parts.append(text)
        else:
            parts.append(repr(block))
    return "\n".join(parts)

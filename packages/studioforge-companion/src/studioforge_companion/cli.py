"""``sfctl`` -- the StudioForge companion CLI.

Every command has a ``--json`` twin because this thing is as likely to be run
from a script or an agent as from a keyboard, and every failure maps onto the
documented exit codes in :mod:`studioforge_companion.client`.

Two commands deliberately bypass the main server:

* ``sfctl recover`` talks to the watchdog (separate process, port 1235), because
  the situation it exists for is the main server being unreachable;
* ``sfctl mcp`` merges both control planes for the same reason.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import re
import sys
import time
from collections.abc import Awaitable, Callable, Iterable, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

import typer
from rich import box
from rich.console import Console
from rich.panel import Panel
from rich.progress import (
    BarColumn,
    DownloadColumn,
    Progress,
    SpinnerColumn,
    TextColumn,
    TimeRemainingColumn,
    TransferSpeedColumn,
)
from rich.table import Table

from studioforge_companion import __version__
from studioforge_companion.client import (
    EXIT_CODE_TABLE,
    EXIT_CONFIRM,
    EXIT_DECLINED,
    EXIT_DOWNLOAD_INCOMPLETE,
    EXIT_USAGE,
    EXIT_WAIT_LOST,
    EXIT_WAIT_TIMEOUT,
    ApiError,
    CompanionError,
    ServerUnreachable,
    StudioForgeClient,
)
from studioforge_companion.config import (
    CompanionConfig,
    CompanionConfigError,
    ServerProfile,
    config_path,
    load_companion_config,
    redact,
    save_companion_config,
)

_EXIT_HELP = "\n".join(f"  {code}  {text}" for code, text in EXIT_CODE_TABLE)

# The lone "\b" line is click's marker for "do not rewrap the block below", which
# is what keeps the exit-code table one-per-line in --help.
HELP = f"""Remote control for a StudioForge LLM server.

\b
Exit codes (scriptable):
{_EXIT_HELP}
"""


def _json_flag(value: bool) -> bool:
    """Record `--json` at PARSE time, not when the command body reads it.

    A per-command `--json` used to reach STATE only via want_json(), which runs
    inside the command body -- after the network call. So `sfctl status --json`
    against an unreachable server failed before the flag was ever recorded, and
    the error came out as Rich prose. A parse-time callback fires first.
    """
    if value:
        STATE.json_out = True
    return value


JSON_OPTION = typer.Option(
    False, "--json", callback=_json_flag, help="Machine-readable JSON output."
)

app = typer.Typer(
    name="sfctl",
    help=HELP,
    no_args_is_help=True,
    add_completion=False,
    rich_markup_mode=None,
)
models_app = typer.Typer(help="Inspect and control models.", no_args_is_help=True)
config_app = typer.Typer(help="Read and change server-side configuration.", no_args_is_help=True)
servers_app = typer.Typer(help="Manage local server profiles.", no_args_is_help=True)
leases_app = typer.Typer(help="Claim and release GPUs (D43).", no_args_is_help=True)
tenants_app = typer.Typer(
    help="The programs sharing the rig's GPUs, with live health (D77).", no_args_is_help=True
)
downloads_app = typer.Typer(
    help="The server's download queue: list, pause, resume, cancel, clean up.",
    no_args_is_help=True,
)
app.add_typer(models_app, name="models")
app.add_typer(config_app, name="config")
app.add_typer(servers_app, name="servers")
app.add_typer(leases_app, name="leases")
app.add_typer(tenants_app, name="tenants")
app.add_typer(downloads_app, name="downloads")


# ---------------------------------------------------------------------------
# Global state
# ---------------------------------------------------------------------------


# Registry kinds the server filters on. Module scope because a default
# argument is evaluated at import, not at call time.
_MODEL_KINDS = ("chat", "embedding", "rerank", "vision", "draft")


@dataclass
class CliState:
    server: str | None = None
    url: str | None = None
    api_key: str | None = None
    json_out: bool = False
    no_color: bool = False
    console: Console = field(default_factory=Console)
    err: Console = field(default_factory=lambda: Console(stderr=True))

    def profile(self) -> ServerProfile:
        """Ad-hoc profile from ``--url``, else the named/default local profile."""
        if self.url:
            return ServerProfile(name="cli", url=self.url, api_key=self.api_key)
        cfg = load_companion_config()
        profile = cfg.profile(self.server)
        if self.api_key:
            return profile.model_copy(update={"api_key": self.api_key})
        return profile


STATE = CliState()


@app.callback()
def main_options(
    server: str | None = typer.Option(
        None, "--server", "-s", help="Named server profile from companion.toml."
    ),
    url: str | None = typer.Option(None, "--url", help="Server URL, bypassing local profiles."),
    api_key: str | None = typer.Option(
        None, "--api-key", envvar="SF_API_KEY", help="API key (never echoed)."
    ),
    json_out: bool = typer.Option(False, "--json", help="Machine-readable JSON output."),
    no_color: bool = typer.Option(False, "--no-color", help="Disable colour and styling."),
) -> None:
    width = int(os.environ.get("COLUMNS") or 0) or 120
    STATE.server = server
    STATE.url = url
    STATE.api_key = api_key
    STATE.json_out = json_out
    STATE.no_color = no_color
    STATE.console = Console(no_color=no_color, soft_wrap=False, width=width)
    STATE.err = Console(stderr=True, no_color=no_color, width=width)


# ---------------------------------------------------------------------------
# Plumbing
# ---------------------------------------------------------------------------


def _report(exc: CompanionError | CompanionConfigError) -> None:
    """Print a failure the way a human wants it: message, then advice.

    Suggestions from a VRAM rejection live in the error's ``studioforge``
    diagnostics block; losing them here would turn actionable advice ("try
    --ctx 8192") into a dead end.

    Under ``--json`` the same failure is emitted as one JSON object instead.
    The flag is documented as "machine-readable output"; printing Rich prose
    on the error path -- hard-wrapped at terminal width, so not even reliably
    greppable -- broke that contract exactly when a script needed structure.
    """
    if STATE.json_out:
        payload: dict[str, Any] = {
            "ok": False,
            "error": str(exc),
            "exit_code": getattr(exc, "exit_code", 1),
        }
        for attr in ("code", "status", "details", "suggestions"):
            value = getattr(exc, attr, None)
            if value:
                payload[attr] = list(value) if attr == "suggestions" else value
        # stdout, like every other --json payload: a caller redirecting stdout
        # into a parser must not have to merge two streams to see a failure.
        print(json.dumps(payload, indent=2, default=str))
        return
    STATE.err.print(f"[red]error:[/red] {exc}" if not STATE.no_color else f"error: {exc}")
    suggestions: Sequence[str] = getattr(exc, "suggestions", ()) or ()
    for suggestion in suggestions:
        STATE.err.print(f"  - {suggestion}")


def run(coro: Awaitable[Any]) -> Any:
    """Drive one coroutine, translating failures into documented exit codes."""
    try:
        return asyncio.run(_await(coro))
    except (CompanionError, CompanionConfigError) as exc:
        _report(exc)
        raise typer.Exit(getattr(exc, "exit_code", 1)) from None
    except KeyboardInterrupt:
        # Ctrl-C is how you leave `logs --follow` and `chat`; that is success.
        STATE.console.print()
        raise typer.Exit(0) from None


async def _await(coro: Awaitable[Any]) -> Any:
    return await coro


#: Printed at most once per process. sfctl runs many commands in a loop in
#: scripts, and a warning per HTTP call is noise -- a warning that is noise is
#: a warning nobody reads.
_SKEW_WARNED = False


def _version_tuple(display: str) -> tuple[int, ...] | None:
    """``1.26-08-31`` -> ``(1, 26, 8, 31)``; ``None`` when it is not our shape.

    Hand-rolled on purpose. The format is fully controlled by this repo
    (``YY.MM-DD`` dates, and the PEP 440 twin ``1.26.8.31`` that pyproject
    carries), and the companion's whole point is installing anywhere on a thin
    dependency list -- adding ``packaging`` to compare two dates we mint
    ourselves would be a poor trade. The server reads its own versions the same
    way in ``core/updater.py::_version_key``; this package deliberately imports
    nothing from ``studioforge``.

    Returns ``None`` for anything else, which the caller treats as "say
    nothing": a version check must never be why a working command looks broken.
    """
    parts = display.strip().replace("-", ".").split(".")
    try:
        return tuple(int(part) for part in parts if part != "")
    except ValueError:
        return None


def _warn_on_skew(server_version: str | None) -> None:
    """Say so, once, when sfctl and the server are not the same build.

    Not fatal and not an error: a mismatched pair usually works. But the
    failure it prevents is the confusing one -- a command that is missing, or a
    request shape the server rejects, blamed on the server rather than on a
    stale ``uv tool install``. Suppressed under ``--json``, where stdout is a
    parsing contract and a caller asking for JSON asked for quiet.
    """
    global _SKEW_WARNED
    if _SKEW_WARNED or STATE.json_out or not server_version:
        return
    ours = _version_tuple(__version__)
    theirs = _version_tuple(server_version)
    if ours is None or theirs is None or ours == theirs:
        # Unparseable either side: say nothing. A version check must never be
        # the reason a working command looks broken.
        return
    _SKEW_WARNED = True
    direction = "behind" if ours < theirs else "ahead of"
    STATE.err.print(
        f"warning: sfctl {__version__} is {direction} the server ({server_version}). "
        f"Commands may be missing, or may send a shape the server does not accept. "
        f"Reinstall with `uv tool install --reinstall studioforge-companion`."
    )


def with_client(work: Callable[[StudioForgeClient], Awaitable[Any]]) -> Any:
    """Open a client for the resolved profile, run ``work``, close it.

    Also the one place every server-touching command passes through, so the
    version-skew check lives here: one unauthenticated ``/health`` GET on the
    already-open connection pool, warning at most once per invocation.
    """
    profile = _resolve_profile()

    async def _go() -> Any:
        async with StudioForgeClient(profile) as client:
            try:
                payload = await client.health()
                if isinstance(payload, dict):
                    _warn_on_skew(payload.get("version"))
            except Exception:  # noqa: BLE001 - a skew check never fails a command
                pass
            return await work(client)

    return run(_go())


def _resolve_profile() -> ServerProfile:
    try:
        return STATE.profile()
    except CompanionConfigError as exc:
        _report(exc)
        raise typer.Exit(exc.exit_code) from None


def emit(data: Any) -> None:
    """JSON to stdout, unwrapped by rich so it always parses."""
    typer.echo(json.dumps(data, indent=2, default=str, sort_keys=False))


def want_json(local: bool) -> bool:
    """Did the caller ask for JSON, globally or on this command?

    Records the answer on STATE so the ERROR path can honour it too. `--json`
    is accepted both before the subcommand (global) and after it (per-command),
    but only the global form reached STATE -- so `sfctl status --json` failing
    printed Rich prose, which is the one moment a caller piping to a parser
    cannot cope with.
    """
    if local:
        STATE.json_out = True
    return local or STATE.json_out


def fmt_bytes(value: Any) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "-"
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if abs(number) < 1024 or unit == "TiB":
            return f"{number:,.1f} {unit}" if unit != "B" else f"{number:,.0f} B"
        number /= 1024
    return f"{number:,.1f} TiB"


def fmt_duration(seconds: Any) -> str:
    try:
        total = int(float(seconds))
    except (TypeError, ValueError):
        return "-"
    if total < 60:
        return f"{total}s"
    minutes, secs = divmod(total, 60)
    if minutes < 60:
        return f"{minutes}m{secs:02d}s"
    hours, minutes = divmod(minutes, 60)
    if hours < 24:
        return f"{hours}h{minutes:02d}m"
    days, hours = divmod(hours, 24)
    return f"{days}d{hours:02d}h"


def in_flight_cells(instance: dict[str, Any]) -> tuple[str, str]:
    """The `Client` and `Started` cells of one resident row (D70).

    Busy: the distinct client labels of the requests in flight, oldest
    first, and how long the oldest has been running -- what a co-tenant
    needs to wait for a two-second call and stand down for a forty-minute
    stream. Idle: who loaded the model, marked as such, and no start. A
    server older than D70 sends neither field and gets a dash in both.
    """
    records = instance.get("in_flight")
    if isinstance(records, list) and records:
        labels: list[str] = []
        oldest: float | None = None
        for record in records:
            if not isinstance(record, dict):
                continue
            label = str(record.get("client") or "?")
            if label not in labels:
                labels.append(label)
            started = record.get("started_at")
            if isinstance(started, (int, float)) and (oldest is None or started < oldest):
                oldest = float(started)
        started_cell = fmt_duration(time.time() - oldest) if oldest is not None else "-"
        return ", ".join(labels) or "-", started_cell
    loader = instance.get("loaded_by_client")
    return (f"loaded by {loader}" if loader else "-"), "-"


def fmt_bool(value: Any) -> str:
    return "yes" if value else "-"


def fmt_priority(value: Any) -> str:
    """Load tier as the bare digit (1 chat / 2 agent / 3 background), D46.

    The digit rather than the word keeps the column one character wide on a
    narrow terminal, where the model id already needs every column Rich can
    take from its neighbours. A missing value means the server predates D48
    and does not report tiers at all, so the cell is left EMPTY -- "-" reads
    as "no tier", which is a different and wrong statement.
    """
    if isinstance(value, bool) or not isinstance(value, int):
        return ""
    return str(value)


#: Columns that hold an IDENTIFIER rather than a measurement. StudioForge
#: model ids are `publisher/repo/file-stem` -- routinely 50+ characters -- and
#: Rich divides a narrow terminal proportionally across columns, so an id
#: column ended up folded to a few characters a line while single-digit numeric
#: columns kept their full width. The row then took six display lines and the
#: one value you were looking for was the least readable thing in it. A minimum
#: width makes Rich take the space from the columns that do not need it.
_ID_COLUMNS = frozenset({"Model", "Repo", "Lease", "Quant", "Id", "ID", "Name", "Adapter"})

#: Not the full length of an id -- a hard minimum wider than the terminal makes
#: Rich overflow the whole table. Enough for `publisher/repo` on one line.
_ID_COLUMN_MIN_WIDTH = 24


def _table(*columns: str, title: str | None = None) -> Table:
    table = Table(title=title, header_style="bold", expand=False)
    for column in columns:
        if column in _ID_COLUMNS:
            table.add_column(column, overflow="fold", min_width=_ID_COLUMN_MIN_WIDTH)
        else:
            table.add_column(column, overflow="fold")
    return table


def _confirm(question: str, *, yes: bool) -> None:
    """Gate a destructive action.

    In a non-tty (CI, an agent, a cron job) an interactive prompt would hang
    forever, so this exits ``3`` with an explanation instead -- a script can
    detect "needed confirmation" distinctly from "was refused".
    """
    if yes:
        return
    if not sys.stdin.isatty():
        STATE.err.print(
            f"error: {question} requires confirmation. "
            f"Re-run with --yes (stdin is not a terminal, so it cannot be asked)."
        )
        raise typer.Exit(EXIT_CONFIRM)
    try:
        answered = typer.confirm(question)
    except (typer.Abort, EOFError):
        # An unreadable stdin that still claims to be a tty (Windows NUL does)
        # must land on the same exit code as the honest non-tty case.
        STATE.err.print(f"error: {question} requires confirmation. Re-run with --yes.")
        raise typer.Exit(EXIT_CONFIRM) from None
    if not answered:
        # A DIFFERENT code from the non-tty case above. Both used to be 3, so
        # a script could not tell "this needs --yes" (retryable: add the flag)
        # from "a human looked at it and said no" (not retryable: stop).
        STATE.console.print("aborted")
        raise typer.Exit(EXIT_DECLINED)


# ---------------------------------------------------------------------------
# status
# ---------------------------------------------------------------------------


@app.command()
def status(json_out: bool = JSON_OPTION) -> None:
    """VRAM per GPU, loaded models, queue depth, engine and uptime."""

    as_json = want_json(json_out)

    async def work(client: StudioForgeClient) -> tuple[Any, Any, Any]:
        payload = await client.status()
        models: Any = None
        try:
            # /api/models is the authoritative source of the TTL countdown
            # (it is a computed property the status payload does not carry).
            models = await client.models()
        except CompanionError:
            models = None
        # The --json document is the server's own /api/status and stays exactly
        # that; `sfctl queue --json` is the machine-readable form of the queue.
        broker_state = None if as_json else await broker.optional_state(client)
        return payload, models, broker_state

    payload, models, broker_state = with_client(work)
    # The server has carried the lease book in `/api/status` since D43 and
    # this command threw it away, so `sfctl status` could not tell you the rig
    # was LEASED -- the single most important thing a co-tenant needs to know,
    # because a harness holding all four cards makes every load fail with a
    # refusal that reads like a broken rig. Rendered from the payload already
    # in hand; no second request.
    standing = payload.get("leases") or []
    if as_json:
        emit(payload)
        return
    _warn_lease_table(payload)

    console = STATE.console
    gpu_table = _table("GPU", "Name", "Total", "Used", "Free", "Util", "Temp", title="GPUs")
    for gpu in payload.get("gpus") or []:
        cc = gpu.get("compute_capability")
        name = gpu.get("name", "?")
        if cc:
            name = f"{name} (sm_{cc[0]}{cc[1]})"
        util = gpu.get("utilization_pct")
        temp = gpu.get("temperature_c")
        gpu_table.add_row(
            str(gpu.get("index")),
            name,
            fmt_bytes(gpu.get("total_bytes")),
            fmt_bytes(gpu.get("used_bytes")),
            fmt_bytes(gpu.get("free_bytes")),
            f"{util:.0f}%" if isinstance(util, (int, float)) else "-",
            f"{temp:.0f}C" if isinstance(temp, (int, float)) else "-",
        )
    console.print(gpu_table)

    ttl_by_model: dict[str, Any] = {}
    for record in (models or {}).get("models") or []:
        ttl_by_model[str(record.get("id"))] = record.get("ttl_remaining_s")

    loaded = payload.get("loaded") or []
    if loaded:
        # `Prio` sits beside `TTL left` because they are one policy: the tier
        # is what `models.ttl_by_priority` looks the countdown up by (D48), and
        # it is also what decides whose load holds off whose.
        # `Client` and `Started` read the D70 in-flight records: who is on the
        # model right now and how long the oldest request has been running.
        # An idle row names who loaded the model instead.
        table = _table(
            "Model",
            "State",
            "Ctx",
            "Port",
            "PID",
            "Prio",
            "TTL left",
            "Active",
            "Client",
            "Started",
            "tok/s",
        )
        for instance in loaded:
            plan = instance.get("plan") or {}
            model_id = str(instance.get("model_id"))
            ttl = ttl_by_model.get(model_id, instance.get("ttl_s"))
            tps = instance.get("last_tokens_per_second")
            client_cell, started_cell = in_flight_cells(instance)
            table.add_row(
                model_id,
                str(instance.get("state")),
                str(plan.get("ctx_size") or "-"),
                str(instance.get("port") or "-"),
                str(instance.get("pid") or "-"),
                fmt_priority(instance.get("priority")),
                "pinned" if not instance.get("ttl_s") else fmt_duration(ttl),
                str(instance.get("active_requests") or 0),
                client_cell,
                started_cell,
                f"{tps:.1f}" if isinstance(tps, (int, float)) else "-",
            )
        console.print(table)
    else:
        console.print("no models loaded")

    if standing:
        lease_table = _table(
            "Lease", "GPUs", "Holder", "For", "Idle", "Expires in", title="GPU leases"
        )
        for lease in standing:
            model_ids = lease.get("model_ids") or []
            expires = lease.get("expires_at")
            lease_table.add_row(
                str(lease.get("id")),
                ",".join(str(d) for d in lease.get("devices") or []),
                str(lease.get("holder") or "?"),
                # An EMPTY model list is the strongest form: nobody may plan
                # onto these cards at all. Rendering it as "-" would read like
                # "no restriction", which is the opposite.
                ", ".join(model_ids) if model_ids else "nothing may load",
                fmt_duration(lease.get("idle_s")),
                fmt_duration(expires - time.time()) if isinstance(expires, (int, float)) else "-",
            )
        console.print(lease_table)
        # D91: the instances the leases created -- which copy runs where, whose.
        instance_rows = [row for lease in standing for row in lease.get("instances") or []]
        if instance_rows:
            instance_table = _table(
                "Instance",
                "Copy of",
                "Holder",
                "Lease",
                "GPUs",
                "Ctx/slot",
                "Slots",
                "State",
                title="Lease instances",
            )
            for row in instance_rows:
                instance_table.add_row(
                    str(row.get("id")),
                    str(row.get("base_model_id") or "-"),
                    str(row.get("holder") or "?"),
                    str(row.get("lease_id") or "-"),
                    ",".join(str(d) for d in row.get("devices") or []),
                    str(row.get("ctx_per_slot") or "-"),
                    str(row.get("parallel") or "-"),
                    str(row.get("state") or "-"),
                )
            console.print(instance_table)

    # The tenant registry (D77) rides on the same payload: who else is on these
    # cards and whether each is up. Older servers send no key; nothing printed.
    tenants = payload.get("tenants") or []
    if tenants:
        console.print(_tenants_table(tenants))

    # Only on a server with a broker; `None` prints nothing.
    if broker_state is not None:
        broker.print_state(broker_state)

    engine = payload.get("engine") or {}
    summary = _table("Field", "Value", title="Server")
    summary.add_row("version", str(payload.get("version", "?")))
    if payload.get("build"):
        # The commit the server runs from (D70). Older servers do not send
        # it, and a missing row says less than a wrong one would.
        summary.add_row("build", str(payload["build"]))
    summary.add_row("uptime", fmt_duration(payload.get("uptime_s")))
    summary.add_row("engine", str(engine.get("tag") or "not installed"))
    summary.add_row("models in registry", str(payload.get("model_count", 0)))
    summary.add_row("queue depth", str(payload.get("queue_depth", 0)))
    summary.add_row("active downloads", str(payload.get("active_downloads", 0)))
    summary.add_row("draining", fmt_bool(payload.get("draining")))
    summary.add_row(
        "system RAM",
        f"{fmt_bytes(payload.get('system_ram_used_bytes'))} / "
        f"{fmt_bytes(payload.get('system_ram_total_bytes'))}",
    )
    console.print(summary)


# ---------------------------------------------------------------------------
# models
# ---------------------------------------------------------------------------


def _badges(record: dict[str, Any]) -> str:
    caps = record.get("capabilities") or {}
    badges = []
    if caps.get("vision"):
        badges.append("vision")
    if caps.get("embedding"):
        badges.append("embed")
    if caps.get("tools"):
        badges.append("tools")
    if record.get("mmproj_path"):
        badges.append("mmproj")
    if (record.get("settings") or {}).get("pinned"):
        badges.append("pinned")
    if record.get("is_virtual"):
        badges.append("virtual")
    return ",".join(badges) or "-"


@models_app.command("list")
def models_list(
    loaded: bool = typer.Option(False, "--loaded", help="Only currently loaded models."),
    vision: bool = typer.Option(False, "--vision", help="Only vision-capable models."),
    kind: str | None = typer.Option(
        None, "--kind", help=f"Filter by kind: {', '.join(_MODEL_KINDS)}."
    ),
    tag: list[str] | None = typer.Option(
        None, "--tag", help="Only models with this tag (see 'models tag'); repeat for several."
    ),
    json_out: bool = JSON_OPTION,
) -> None:
    """List registry models with capability badges and your own tags."""
    if kind is not None and kind.lower() not in _MODEL_KINDS:
        # An unknown kind silently returned zero rows and exit 0, so a typo was
        # indistinguishable from "the registry has none of those".
        raise typer.BadParameter(
            f"unknown kind {kind!r}; expected one of {', '.join(_MODEL_KINDS)}", param_hint="--kind"
        )

    async def work(client: StudioForgeClient) -> Any:
        return await client.models()

    payload = with_client(work)
    records: list[dict[str, Any]] = list(payload.get("models") or [])
    if loaded:
        records = [r for r in records if r.get("loaded")]
    if vision:
        records = [r for r in records if (r.get("capabilities") or {}).get("vision")]
    if kind:
        records = [r for r in records if str(r.get("kind")) == kind]
    wanted = {" ".join(t.split()).lower() for value in tag or [] for t in value.split(",")} - {""}
    if wanted:
        # Filtered here like the other options, so it also works on the full payload.
        records = [r for r in records if wanted <= set(r.get("tags") or [])]

    if want_json(json_out):
        emit({"models": records, "count": len(records)})
        return

    # The Tags column only when there is something in it: the table is wide already.
    tagged = any(r.get("tags") for r in records)
    columns = ["Model", "Kind", "Quant", "Size", "Caps", "Loaded", "Port", "TTL left"]
    table = _table(*columns, *(["Tags"] if tagged else []))
    for record in sorted(records, key=lambda r: str(r.get("id"))):
        table.add_row(
            str(record.get("id")),
            str(record.get("kind")),
            str(record.get("quant")),
            fmt_bytes(record.get("size_bytes")),
            _badges(record),
            str(record.get("state") if record.get("loaded") else "-"),
            str(record.get("port") or "-"),
            fmt_duration(record.get("ttl_remaining_s"))
            if record.get("ttl_remaining_s") is not None
            else "-",
            *([", ".join(record.get("tags") or []) or "-"] if tagged else []),
        )
    STATE.console.print(table)
    STATE.console.print(f"{len(records)} model(s)")


@models_app.command("info")
def models_info(model: str, json_out: bool = JSON_OPTION) -> None:
    """Full details, with the REQUESTED settings and the ACTUAL running values."""

    async def work(client: StudioForgeClient) -> dict[str, Any]:
        listing = await client.models()
        record: dict[str, Any] | None = None
        for candidate in listing.get("models") or []:
            if str(candidate.get("id")) == model or str(candidate.get("name")) == model:
                record = candidate
                break
        settings = await client.settings(model)
        actual = await client.introspect(model)
        if record is None:
            record = {"id": model}
        return {"model": record, "settings": settings, "actual": actual}

    data = with_client(work)
    if want_json(json_out):
        emit(data)
        return

    record, settings, actual = data["model"], data["settings"], data["actual"]
    console = STATE.console
    facts = _table("Field", "Value", title=str(record.get("id")))
    for key in (
        "name",
        "kind",
        "quant",
        "architecture",
        "publisher",
        "repo",
        "path",
        "mmproj_path",
        "size_bytes",
        "loaded",
        "state",
        "port",
    ):
        if key not in record:
            continue
        value = record[key]
        if key == "size_bytes":
            value = fmt_bytes(value)
        facts.add_row(key, str(value) if value is not None else "-")
    facts.add_row("capabilities", _badges(record))
    if record.get("tags"):
        facts.add_row("tags", ", ".join(record["tags"]))
    if record.get("note"):
        facts.add_row("note", str(record["note"]))
    console.print(facts)

    # Requested vs actual, side by side: llama-server silently clamps some
    # values (ctx to the trained maximum, slots to what fits), so "what I asked
    # for" and "what is running" are genuinely different questions.
    running = actual.get("actual") if isinstance(actual.get("actual"), dict) else {}
    compare = _table("Setting", "Requested", "Actual (running)", title="settings")
    keys = sorted({*(settings or {}).keys(), *(running or {}).keys()})
    for key in keys:
        requested = (settings or {}).get(key)
        got = (running or {}).get(key)
        if requested in (None, "", [], {}) and got is None:
            continue
        compare.add_row(key, _short(requested), _short(got))
    console.print(compare)
    if not actual.get("loaded"):
        console.print("(not loaded -- 'Actual' columns are empty until it is)")


def _short(value: Any) -> str:
    if value is None:
        return "-"
    text = json.dumps(value, default=str) if isinstance(value, (dict, list)) else str(value)
    return text if len(text) <= 60 else text[:57] + "..."


def _print_plan(plan: dict[str, Any]) -> None:
    console = STATE.console
    if plan.get("fits"):
        table = _table("Field", "Value", title=f"fit plan: {plan.get('model_id')}")
        table.add_row("verdict", "fits")
        for key in ("ctx_size", "parallel", "kv_cache_type", "flash_attn", "split_mode"):
            if plan.get(key) is not None:
                table.add_row(key, str(plan[key]))
        devices = plan.get("devices") or []
        table.add_row("devices", ", ".join(str(d) for d in devices) or "-")
        split = plan.get("tensor_split") or []
        if split:
            table.add_row("tensor_split", ", ".join(f"{s:.3f}" for s in split))
        per_gpu = plan.get("per_gpu_bytes") or {}
        for gpu, amount in per_gpu.items() if isinstance(per_gpu, dict) else []:
            table.add_row(f"gpu {gpu} projected", fmt_bytes(amount))
        evict = plan.get("evict_model_ids") or []
        if evict:
            table.add_row("would evict", ", ".join(str(e) for e in evict))
        console.print(table)
        return

    table = _table("Field", "Value", title=f"fit plan: {plan.get('model_id')}")
    table.add_row("verdict", "DOES NOT FIT")
    table.add_row("reason", str(plan.get("reason") or "-"))
    if plan.get("message"):
        table.add_row("message", str(plan["message"]))
    table.add_row("required", fmt_bytes(plan.get("required_bytes")))
    table.add_row("available", fmt_bytes(plan.get("available_bytes")))
    if plan.get("max_ctx_that_fits") is not None:
        table.add_row("max ctx that fits", str(plan["max_ctx_that_fits"]))
    per_gpu_free = plan.get("per_gpu_free") or {}
    for gpu, amount in per_gpu_free.items() if isinstance(per_gpu_free, dict) else []:
        table.add_row(f"gpu {gpu} free", fmt_bytes(amount))
    estimate = plan.get("estimate_mb") or {}
    for key, amount in estimate.items() if isinstance(estimate, dict) else []:
        table.add_row(f"estimate {key}", f"{amount} MiB")
    console.print(table)
    for suggestion in plan.get("suggestions") or []:
        console.print(f"  - {suggestion}")


@models_app.command("plan")
def models_plan(
    model: str,
    ctx: int | None = typer.Option(None, "--ctx", help="Context size to plan for."),
    kv_type: str | None = typer.Option(None, "--kv-type", help="KV cache type, e.g. q8_0."),
    parallel: int | None = typer.Option(None, "--parallel", help="Parallel slots."),
    json_out: bool = JSON_OPTION,
) -> None:
    """Fit verdict, per-GPU projection and suggestions -- loads nothing."""

    async def work(client: StudioForgeClient) -> Any:
        return await client.plan(model, ctx_size=ctx, kv_cache_type=kv_type, parallel=parallel)

    plan = with_client(work)
    if want_json(json_out):
        emit(plan)
        return
    _print_plan(plan)


@models_app.command("load")
def models_load(
    model: str,
    ctx: int | None = typer.Option(None, "--ctx", help="Context size."),
    kv_type: str | None = typer.Option(None, "--kv-type", help="KV cache type, e.g. q8_0."),
    parallel: int | None = typer.Option(None, "--parallel", help="Parallel slots."),
    force: bool = typer.Option(
        False, "--force", help="Load even if the plan says it will not fit."
    ),
    priority: int | None = typer.Option(
        None,
        "--priority",
        help="Load tier: 1 active chat, 2 dispatched agent, 3 (default) background.",
    ),
    json_out: bool = JSON_OPTION,
) -> None:
    """Show the fit plan, then load."""
    use_json = want_json(json_out)

    async def work(client: StudioForgeClient) -> Any:
        plan: Any = None
        try:
            plan = await client.plan(model, ctx_size=ctx, kv_cache_type=kv_type, parallel=parallel)
        except CompanionError as exc:
            if isinstance(exc, ApiError) and exc.status_code == 404:
                raise
            # A 500 from /plan used to leave plan=None, which skipped the
            # "will not fit, pass --force" guard entirely -- turning this into
            # an implicit --force without saying so. Say so, and make the
            # operator opt in.
            if not force:
                raise ApiError(
                    f"could not check whether {model} fits ({exc}); "
                    f"pass --force to load without the check",
                    code="plan_unavailable",
                    status_code=getattr(exc, "status_code", None),
                ) from None
            STATE.err.print(
                f"[yellow]warning:[/yellow] fit check unavailable ({exc}); "
                f"loading anyway because --force was given"
                if not STATE.no_color
                else f"warning: fit check unavailable ({exc}); loading anyway (--force)"
            )
            plan = None
        if plan is not None and not use_json:
            _print_plan(plan)
        if plan is not None and not plan.get("fits") and not force:
            raise ApiError(
                f"{model} will not fit as requested; pass --force to try anyway, "
                f"or apply one of the suggestions",
                code="insufficient_vram",
                status_code=507,
                suggestions=[str(s) for s in plan.get("suggestions") or []],
            )
        if use_json:
            return await client.load(
                model,
                ctx_size=ctx,
                kv_cache_type=kv_type,
                parallel=parallel,
                force=force,
                priority=priority,
            )
        with STATE.console.status(f"loading {model}...", spinner="dots"):
            return await client.load(
                model,
                ctx_size=ctx,
                kv_cache_type=kv_type,
                parallel=parallel,
                force=force,
                priority=priority,
            )

    instance = with_client(work)
    if use_json:
        emit(instance)
        return
    plan = instance.get("plan") or {}
    model_id = str(instance.get("model_id"))
    name = model_id if STATE.no_color else f"[bold]{model_id}[/bold]"
    STATE.console.print(
        f"loaded {name} state={instance.get('state')} port={instance.get('port')} "
        f"ctx={plan.get('ctx_size')} pid={instance.get('pid')}"
    )


@models_app.command("options")
def models_options(model: str, json_out: bool = JSON_OPTION) -> None:
    """What this model can actually do on each hardware mode.

    The planner's own table: per GPU set, the best context and slot count it
    can achieve, the estimated generation speed at that shape, and how
    confident the estimate is. This is the question "how should I load it?"
    answered before you load it -- previously reachable only through
    ``sfctl mcp``'s ``model_options`` tool.
    """

    async def work(client: StudioForgeClient) -> Any:
        return await client.placement_profiles(model)

    payload = with_client(work)
    if want_json(json_out):
        emit(payload)
        return
    profiles = payload.get("profiles") or []
    if not profiles:
        STATE.console.print("no placement profiles reported for this model")
        return
    recommended = payload.get("recommended_mode")
    table = _table(
        "Mode",
        "GPUs",
        "Ctx/slot",
        "Slots",
        "KV",
        "tok/s",
        "at full ctx",
        "Fits now",
        title=f"placement options: {model}",
    )
    for entry in profiles:
        # Every number lives under `optimal` -- the mode entry itself carries
        # only the label, the devices and the fits-now verdict.
        best = entry.get("optimal") or {}
        mode = str(entry.get("mode") or "-")
        if mode == recommended:
            mode = f"{mode} *"
        would_evict = entry.get("would_evict") or []
        if entry.get("fits_now"):
            # The most operational column: it can fit AND be loaded right now,
            # or it can fit only by throwing a resident model off the cards.
            fits = "yes" if not would_evict else f"evicts {len(would_evict)}"
        else:
            fits = "no"
        table.add_row(
            mode,
            ",".join(str(d) for d in entry.get("devices") or []) or "-",
            str(best.get("ctx_per_slot") or "-"),
            str(best.get("recommended_parallel") or best.get("max_parallel") or "-"),
            str(best.get("kv_cache_type") or "-"),
            _short(best.get("est_gen_tps")),
            _short(best.get("est_gen_tps_full_ctx")),
            fits,
        )
    STATE.console.print(table)
    if recommended:
        STATE.console.print(f"* recommended; load it with: sfctl models load {model}")


@models_app.command("load-recommended")
def models_load_recommended(
    model: str,
    ctx_size: int = typer.Option(..., "--ctx", help="Context window per slot, exactly."),
    prefer_mode: str | None = typer.Option(
        None, "--mode", help="Hardware mode key to prefer, e.g. dual_5090."
    ),
    kv_min: str | None = typer.Option(
        None, "--kv-min", help="Refuse to quantise the KV cache below this, e.g. q8_0."
    ),
    max_slots: int | None = typer.Option(
        None,
        "--max-slots",
        help="Cap the slot count the planner is allowed to pick (>= 1).",
    ),
    persist: bool = typer.Option(
        False,
        "--persist",
        help="Save the winning ctx/KV/slots/tier to this model's settings.",
    ),
    priority: int | None = typer.Option(
        None,
        "--priority",
        help="Load tier: 1 active chat, 2 dispatched agent, 3 (default) background.",
    ),
    min_slots: int | None = typer.Option(
        None,
        "--min-slots",
        help="The fewest slots to accept (>= 1); the fit is judged at this count.",
    ),
    kv_unified: bool | None = typer.Option(
        None,
        "--kv-unified/--kv-partitioned",
        help="Share ONE pool of --ctx across the slots, or give each slot its own.",
    ),
    json_out: bool = JSON_OPTION,
) -> None:
    """Load at EXACTLY this context, or refuse and say why.

    The difference from ``models load`` is the refusal. A plain load may fit
    the model by shrinking the window; this one either gives the window asked
    for or answers 507 with what it would take, which is what an agent needs
    in order to ask for something else instead of silently getting less.

    ``--max-slots`` caps the concurrency the planner may choose; omitting it
    leaves the estimator free, which is what you want unless the slots are
    costing context you would rather spend on the window. ``--persist`` writes
    the shape that actually launched back into the model's settings, so the
    next load -- JIT, autoload, restart -- repeats it without asking; the
    trade is that it FREEZES the KV ladder and the slot estimator for this
    model until those fields are cleared again
    (``sfctl models settings <model> --set ctx_size=null``, and likewise for
    kv_cache_type / kv_cache_type_v / parallel; ``null`` clears a field
    whatever it currently holds). Devices are deliberately not persisted, so
    the placement is still chosen fresh on every load.

    With ``--persist`` the saved settings are read back and compared against
    what actually launched, because a server that predates the flag answers
    200 and drops it silently. A disagreement is a warning on stderr, not a
    failure: the load itself succeeded.

    ``--min-slots`` is a floor on the slot count, and ``--kv-unified`` makes
    ``--ctx`` ONE pool the slots share -- each may use all of it, for the VRAM
    of about one slot (D72). Two slots over one pool is the shape for "one
    main conversation plus quick side requests". It cannot be persisted. The
    shape that launched is checked the same way ``--persist`` is: a server
    that predates the two flags drops them and answers 200, and the mismatch
    is a warning on stderr.
    """
    readback: dict[str, Any] = {}

    async def work(client: StudioForgeClient) -> Any:
        result = await client.load_recommended(
            model,
            ctx_size=ctx_size,
            prefer_mode=prefer_mode,
            kv_min=kv_min,
            max_slots=max_slots,
            persist=persist,
            priority=priority,
            min_slots=min_slots,
            kv_unified=kv_unified,
        )
        if persist:
            try:
                readback["settings"] = await client.settings(model)
            except Exception:
                # Verification is never allowed to turn a successful load into
                # a failure; an unreadable settings row is reported as "could
                # not verify" below and nothing else.
                readback["settings"] = None
        return result

    payload = with_client(work)
    if want_json(json_out):
        emit(payload)
    else:
        _print_plan(payload.get("plan") or payload)
    if persist:
        _warn_if_not_persisted(model, payload, readback.get("settings"))
    if min_slots is not None or kv_unified:
        _warn_if_shape_ignored(payload, min_slots=min_slots, kv_unified=kv_unified)


#: What ``--persist`` writes, as ``settings field -> plan field``. ``ctx_size``
#: is the one that cannot be compared name-to-name: ``settings.ctx_size`` is
#: PER SLOT while a plan's ``ctx_size`` may be the total across slots, so the
#: per-slot number is read from ``ctx_per_slot`` first -- the same correction
#: the server makes when it writes the row.
_PERSISTED_FIELDS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("ctx_size", ("ctx_per_slot", "ctx_size")),
    ("kv_cache_type", ("kv_cache_type",)),
    ("kv_cache_type_v", ("kv_cache_type_v",)),
    ("parallel", ("parallel",)),
)


def _plan_value(plan: dict[str, Any], keys: tuple[str, ...]) -> Any:
    for key in keys:
        value = plan.get(key)
        if value:
            return value
    return None


def _same_persisted(saved: Any, launched: Any) -> bool:
    """Does the saved settings field agree with what the load actually used?"""
    if saved is None:
        return False
    if isinstance(launched, int) and not isinstance(launched, bool):
        try:
            return int(saved) == launched
        except (TypeError, ValueError):
            return False
    return str(saved).strip().lower() == str(launched).strip().lower()


def _warn_if_not_persisted(model: str, payload: Any, settings: Any) -> None:
    """Warn when ``--persist`` asked for a write that did not happen.

    ``persist`` is a body field a pre-D48 server has never heard of, and
    FastAPI drops an unknown field rather than rejecting it -- so that server
    loads the model, answers 200, and the operator's explicit "freeze this
    profile" simply evaporates. The current server can also skip the write
    best-effort *after* the load succeeded (a benchmark that started during a
    multi-minute load, or the settings validation refusing the resolved row),
    which is equally invisible from here. So the profile is read back and
    compared rather than assumed.

    Deliberately does NOT change the exit code: the load -- the thing that was
    asked for -- succeeded, and only the bookkeeping half is in doubt. The
    warning goes to stderr, so a ``--json`` caller's stdout stays parseable.
    """
    plan = payload.get("plan") if isinstance(payload, dict) else None
    if not isinstance(plan, dict):
        plan = payload if isinstance(payload, dict) else None
    if not isinstance(plan, dict):
        return
    if not isinstance(settings, dict):
        _persist_warning(model, ["the model's settings could not be read back"])
        return
    differences: list[str] = []
    for name, keys in _PERSISTED_FIELDS:
        launched = _plan_value(plan, keys)
        if launched is None:
            continue
        saved = settings.get(name)
        if not _same_persisted(saved, launched):
            differences.append(f"{name}: settings say {_short(saved)}, the load used {launched}")
    if differences:
        _persist_warning(model, differences)


def _persist_warning(model: str, details: Sequence[str]) -> None:
    STATE.err.print(
        "warning: the server did not persist the profile -- it may predate "
        "--persist, or the write was skipped; see the server log, and check "
        f"'sfctl models settings {model}'"
    )
    for line in details:
        STATE.err.print(f"  - {line}")


def _warn_if_shape_ignored(payload: Any, *, min_slots: int | None, kv_unified: bool | None) -> None:
    """Warn when the load did not come back in the slot shape it asked for (D72).

    ``min_slots`` and ``kv_unified`` are body fields a server before D72 has
    never heard of: it drops them and answers 200 with its usual slots. So
    the shape is read off what launched rather than assumed. As with
    ``--persist``, this is a warning on stderr, never the exit code.
    """
    plan = payload.get("plan") if isinstance(payload, dict) else None
    if not isinstance(plan, dict):
        return
    problems: list[str] = []
    if kv_unified and plan.get("kv_unified") is not True:
        problems.append("--kv-unified asked for one shared pool; the slots are partitioned")
    parallel = plan.get("parallel")
    if (
        min_slots is not None
        and isinstance(parallel, int)
        and not isinstance(parallel, bool)
        and parallel < min_slots
    ):
        problems.append(f"--min-slots asked for at least {min_slots} slots; it has {parallel}")
    if problems:
        STATE.err.print(
            "warning: the model did not load in the slot shape asked for -- the server "
            "may predate --min-slots/--kv-unified (its /api/capabilities lists "
            "'shared_kv_pool' when it has them)"
        )
        for line in problems:
            STATE.err.print(f"  - {line}")


def _mtp_cell(entry: dict[str, Any]) -> str:
    """``yes``/``no`` when the file's header settled it, ``likely`` from the name, else ``-``.

    Only the header is a verdict: a repo *named* MTP whose files carry no
    ``nextn_predict_layers`` key reads ``no`` here, and that is the point.
    """
    mtp = entry.get("mtp")
    source = entry.get("mtp_source")
    if source == "header":
        if mtp:
            layers = entry.get("mtp_layers")
            return f"yes ({layers})" if layers else "yes"
        return "no"
    if mtp and source == "name":
        return "likely"
    return "-"


@models_app.command("repo")
def models_repo(repo_id: str, json_out: bool = JSON_OPTION) -> None:
    """Every quant in a Hugging Face repo, with a fit verdict for THIS rig.

    The sizes come from the GGUF headers read remotely, so this answers "will
    it fit, and at what context" before anything is downloaded.
    """

    async def work(client: StudioForgeClient) -> Any:
        return await client.hf_repo(repo_id)

    payload = with_client(work)
    if want_json(json_out):
        emit(payload)
        return
    quants = payload.get("quants") or []
    if not quants:
        STATE.console.print(f"no GGUF quants found in {repo_id}")
        return
    table = _table("Quant", "Size", "Files", "MTP", "Verdict", "Why", title=repo_id)
    for entry in quants:
        fit = entry.get("fit") or {}
        files = entry.get("files") or []
        # A size of 0 means HuggingFace reported none, which is also why the
        # verdict is "unknown" -- rendering it as "0 B" would look like an
        # empty file rather than a missing measurement.
        total = entry.get("total_bytes")
        table.add_row(
            str(entry.get("quant") or "-"),
            fmt_bytes(total) if total else "unknown",
            str(len(files)) if files else "-",
            _mtp_cell(entry),
            str(fit.get("verdict") or "-"),
            str(fit.get("message") or ""),
        )
    STATE.console.print(table)
    for entry in quants:
        # Repo-folder layouts: say where the files land, or why they cannot.
        if not entry.get("in_subfolder"):
            continue
        label = entry.get("group_id") or entry.get("quant")
        if entry.get("subfolder_refusal"):
            STATE.console.print(f"{label}: not downloadable: {entry['subfolder_refusal']}")
        elif entry.get("dest_files"):
            STATE.console.print(f"{label}: stored flat as {', '.join(entry['dest_files'])}")
    STATE.console.print(
        f"download one with: sfctl download {repo_id} --quant <QUANT> "
        "(or --file <repo path> / --group-id <id> when a quant is listed twice)"
    )


@models_app.command("unload")
def models_unload(model: str, json_out: bool = JSON_OPTION) -> None:
    """Unload a model and free its VRAM."""

    async def work(client: StudioForgeClient) -> Any:
        return await client.unload(model)

    result = with_client(work)
    if want_json(json_out):
        emit(result)
        return
    if result.get("unloaded"):
        STATE.console.print(f"unloaded {result.get('model_id')}")
    else:
        STATE.console.print(f"{result.get('model_id')} was not loaded")


@models_app.command("pin")
def models_pin(
    model: str,
    off: bool = typer.Option(False, "--off", help="Unpin instead of pinning."),
    json_out: bool = JSON_OPTION,
) -> None:
    """Pin a model: kept loaded at all times, reloaded if it goes down."""

    async def work(client: StudioForgeClient) -> Any:
        return await client.pin(model, not off)

    result = with_client(work)
    if want_json(json_out):
        emit(result)
        return
    STATE.console.print(f"{result.get('model_id')}: pinned={fmt_bool(result.get('pinned'))}")


@models_app.command("test")
def models_test(
    model: str,
    prompt: str | None = typer.Option(None, "--prompt", help="Prompt to send."),
    json_out: bool = JSON_OPTION,
) -> None:
    """Run a short completion; report latency, tok/s and the reply."""

    async def work(client: StudioForgeClient) -> Any:
        if want_json(json_out):
            return await client.test(model, prompt)
        with STATE.console.status(f"testing {model} (loads it if needed)...", spinner="dots"):
            return await client.test(model, prompt)

    result = with_client(work)
    if want_json(json_out):
        emit(result)
        return
    console = STATE.console
    table = _table("Field", "Value", title=f"test: {result.get('model_id')}")
    table.add_row("ok", fmt_bool(result.get("ok")))
    table.add_row("latency", f"{result.get('latency_s')} s")
    if result.get("tokens_per_second") is not None:
        table.add_row("tokens/s", str(result.get("tokens_per_second")))
    if result.get("completion_tokens") is not None:
        table.add_row("completion tokens", str(result.get("completion_tokens")))
    if result.get("embedding_dims") is not None:
        table.add_row("embedding dims", str(result.get("embedding_dims")))
    console.print(table)
    if result.get("text"):
        console.print(Panel(str(result["text"]), title="reply", expand=False))


@models_app.command("delete")
def models_delete(
    model: str,
    files: bool = typer.Option(False, "--files", help="Also delete the GGUF files from disk."),
    force: bool = typer.Option(
        False, "--force", help="Delete the files even though another model drafts with this one."
    ),
    yes: bool = typer.Option(False, "--yes", help="Skip the confirmation prompt."),
    json_out: bool = JSON_OPTION,
) -> None:
    """Remove a model from the registry (optionally deleting its files)."""
    what = f"delete '{model}' and its files from disk" if files else f"delete '{model}'"
    _confirm(f"{what}?", yes=yes)

    async def work(client: StudioForgeClient) -> Any:
        extra = {"force": True} if force else {}
        return await client.delete_model(model, delete_files=files, confirm=True, **extra)

    result = with_client(work)
    # A server answers 500 delete_incomplete when a path could not be removed
    # (that raises above, with removed[] and failed[] in the error details);
    # a 200 that still lists failures is treated the same way.
    failed = result.get("failed") or []
    if want_json(json_out):
        emit(result)
        if failed:
            raise typer.Exit(1)
        return
    removed = result.get("removed") or []
    STATE.console.print(f"deleted {result.get('model_id')}")
    for path in removed:
        STATE.console.print(f"  removed {path}")
    for copy in result.get("virtual_models_removed") or []:
        STATE.console.print(f"  removed virtual model {copy}")
    for entry in failed:
        STATE.err.print(f"  NOT removed {entry.get('path')}: {entry.get('reason')}")
    if failed:
        raise typer.Exit(1)


@models_app.command("scan")
def models_scan(
    force: bool = typer.Option(False, "--force", help="Re-read metadata for every file."),
    json_out: bool = JSON_OPTION,
) -> None:
    """Rescan the model directories."""

    async def work(client: StudioForgeClient) -> Any:
        if want_json(json_out):
            return await client.scan(force)
        with STATE.console.status("scanning model directories...", spinner="dots"):
            return await client.scan(force)

    result = with_client(work)
    if want_json(json_out):
        emit(result)
        return
    console = STATE.console
    console.print(
        f"added={len(result.get('added') or [])} "
        f"removed={len(result.get('removed') or [])} "
        f"unchanged={result.get('unchanged')} in {result.get('duration_s')}s"
    )
    for item in result.get("added") or []:
        console.print(f"  + {item}")
    for item in result.get("removed") or []:
        console.print(f"  - {item}")
    for item in result.get("stale") or []:
        console.print(f"  ? {item}: kept, but it could not be reached or read this time")
    for error in result.get("errors") or []:
        console.print(f"  ! {error.get('path')}: {error.get('error')}")


#: What each verdict of a verification means, in one sentence.
_VERDICTS: dict[str, str] = {
    "verified": "verified: every file matches the sha256 recorded when it was downloaded",
    "partly_verified": "partly verified: some files have no recorded sha256 and only passed the "
    "structural check",
    "no_recorded_hash": "no recorded hash: nothing to compare with. The GGUF structure is "
    "complete, but that does not prove the contents",
    "damaged": "DAMAGED: download it again (sfctl download --force)",
    "unavailable": "unavailable: a file is missing or cannot be read",
}
_VERIFY_POLL_S = 1.0


def _print_verify(payload: dict[str, Any]) -> None:
    table = _table("File", "Result", "Size", "Detail", title=str(payload.get("model_id")))
    for entry in payload.get("files") or []:
        table.add_row(
            str(entry.get("file")),
            str(entry.get("status")).replace("_", " "),
            fmt_bytes(entry.get("size_bytes")) if entry.get("size_bytes") else "-",
            str(entry.get("detail") or "-"),
        )
    STATE.console.print(table)
    verdict = payload.get("verdict")
    if verdict:
        STATE.console.print(_VERDICTS.get(str(verdict), str(verdict)))
    if payload.get("error"):
        STATE.err.print(f"error: {payload['error']}")


async def _wait_verify(client: StudioForgeClient, job: dict[str, Any], *, quiet: bool) -> Any:
    """Poll a verify job until it ends, with a progress bar unless ``quiet``."""
    with Progress(
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        DownloadColumn(),
        TransferSpeedColumn(),
        TimeRemainingColumn(),
        console=STATE.err,
        disable=quiet,
    ) as progress:
        task = progress.add_task("verify", total=None)
        while True:
            state = job.get("progress") or {}
            progress.update(
                task,
                description=str(state.get("file") or job.get("state")),
                total=state.get("bytes_total") or None,
                completed=state.get("bytes_done") or 0,
            )
            if job.get("state") not in ("queued", "running"):
                return job
            await asyncio.sleep(_VERIFY_POLL_S)
            job = await client.verify_job(str(job["job_id"]))


@models_app.command("verify")
def models_verify(
    model: str,
    wait: bool = typer.Option(
        True, "--wait/--no-wait", help="Wait for the result, or only start the job."
    ),
    last: bool = typer.Option(False, "--last", help="Show the last result; start nothing."),
    cancel: bool = typer.Option(False, "--cancel", help="Stop the verification running now."),
    json_out: bool = JSON_OPTION,
) -> None:
    """Re-read a model's files on the server and compare them with their recorded sha256.

    A file with no recorded hash only gets a structural GGUF check, and the
    result says so. Interrupting this command leaves the job running on the
    server. Exits 1 when a file is damaged, missing or unreadable, or the job
    did not finish.
    """
    if last and cancel:
        raise typer.BadParameter("--last and --cancel cannot be combined")
    use_json = want_json(json_out)

    async def work(client: StudioForgeClient) -> Any:
        if last or cancel:
            status = await client.verify_status(model)
            if last:
                return status
            job = status.get("job")
            return await client.cancel_verify(str(job["job_id"])) if job else {**status, "job": {}}
        job = await client.start_verify(model)
        return await _wait_verify(client, job, quiet=use_json) if wait else job

    result = with_client(work)
    ended_badly = result.get("verdict") in ("damaged", "unavailable")
    if not (last or cancel) and wait:
        ended_badly = ended_badly or result.get("state") != "completed"
    if use_json:
        emit(result)
    elif cancel:
        STATE.console.print(
            f"{result.get('model_id')}: "
            + ("nothing is being verified" if result.get("job") == {} else "cancel requested")
        )
        return
    elif last and result.get("checked_at") is None and not result.get("verdict"):
        STATE.console.print(f"{result.get('model_id')}: never verified as a whole")
        _print_verify(result)
    elif not last and not wait:
        STATE.console.print(f"job {result.get('job_id')}: {result.get('state')}")
        STATE.console.print(f"result with: sfctl models verify --last {model}")
    else:
        _print_verify(result)
        if last and result.get("changed_since"):
            STATE.console.print("a file has changed since this check; run it again")
        if not last and result.get("state") != "completed":
            STATE.err.print(f"verification {result.get('state')}")
    if ended_badly:
        raise typer.Exit(1)


@models_app.command("tag")
def models_tag(
    model: str,
    tags: list[str] = typer.Argument(None, help="Tags to add. None: show the current ones."),
    remove: list[str] | None = typer.Option(None, "--remove", help="Tag to remove; repeatable."),
    clear: bool = typer.Option(False, "--clear", help="Remove every tag first."),
    json_out: bool = JSON_OPTION,
) -> None:
    """Show or change a model's own tags, e.g. 'sfctl models tag MODEL coding vietnamese'.

    Tags are yours, stored on the server beside the saved settings: they are
    never a launch setting and nothing reloads. Filter with 'models list --tag'.
    """

    async def work(client: StudioForgeClient) -> Any:
        if not (tags or remove or clear):
            return await client.notes(model)
        changes: dict[str, Any] = {"add_tags": list(tags or []), "remove_tags": list(remove or [])}
        if clear:
            changes["tags"] = []
        return await client.patch_notes(model, changes)

    result = with_client(work)
    if want_json(json_out):
        emit(result)
        return
    STATE.console.print(
        f"{result.get('model_id')}: {', '.join(result.get('tags') or []) or 'no tags'}"
    )


@models_app.command("note")
def models_note(
    model: str,
    text: str | None = typer.Argument(None, help="The new note. Omit to show the current one."),
    clear: bool = typer.Option(False, "--clear", help="Remove the note."),
    json_out: bool = JSON_OPTION,
) -> None:
    """Show or replace the free-text note kept with a model."""
    if clear and text:
        raise typer.BadParameter("give either a note or --clear")

    async def work(client: StudioForgeClient) -> Any:
        if text is None and not clear:
            return await client.notes(model)
        return await client.patch_notes(model, {"note": "" if clear else text})

    result = with_client(work)
    if want_json(json_out):
        emit(result)
        return
    STATE.console.print(f"{result.get('model_id')}: {result.get('note') or 'no note'}")


@models_app.command("disk")
def models_disk(
    top: int = typer.Option(0, "--top", min=0, help="Only the N largest models (0: all)."),
    json_out: bool = JSON_OPTION,
) -> None:
    """Disk use per model (largest first), per library folder, and the space left."""

    async def work(client: StudioForgeClient) -> Any:
        return await client.library_disk()

    payload = with_client(work)
    models = payload.get("models") or []
    shown = models[:top] if top else models
    if want_json(json_out):
        emit({**payload, "models": shown})
        return
    table = _table("Model", "Files", "Size", "Freed by delete")
    for row in shown:
        table.add_row(
            str(row.get("model_id")) + ("" if row.get("available") else " (unavailable)"),
            str(row.get("files")),
            fmt_bytes(row.get("total_bytes")),
            fmt_bytes(row.get("freed_by_delete_bytes")),
        )
    STATE.console.print(table)
    if len(shown) < len(models):
        STATE.console.print(f"{len(models) - len(shown)} more not shown")
    folders = _table(
        "Folder", "Models", "Adapters", "Leftovers", "Other", "Total", "Drive free", title="library"
    )
    for row in payload.get("folders") or []:
        folders.add_row(
            str(row.get("path")),
            fmt_bytes(row.get("models_bytes")),
            fmt_bytes(row.get("adapters_bytes")),
            fmt_bytes(row.get("leftovers_bytes")),
            fmt_bytes(row.get("other_bytes")),
            fmt_bytes(row.get("total_bytes")),
            (fmt_bytes(row.get("drive_free_bytes")) + (" LOW" if row.get("low") else ""))
            if row.get("available")
            else "not available",
        )
    STATE.console.print(folders)


def _coerce_like(current: Any, raw: str) -> Any:
    """Coerce ``raw`` to the type of the value it replaces.

    Typing ``--set ctx_size=8192`` should not save the string ``"8192"``; the
    current value is the most reliable type hint available client-side, and the
    server validates whatever survives.

    A literal ``null``/``none`` CLEARS the field whatever type it holds, and
    that test has to come BEFORE the type branches. It used to live inside the
    ``current is None`` branch, which meant clearing only worked on a field
    that was already empty -- so the documented escape hatch out of a
    ``load-recommended --persist`` freeze
    (``--set ctx_size=null``) answered "expected an integer, got 'null'"
    precisely when there was something to clear.
    """
    if raw.strip().lower() in ("null", "none"):
        return None
    if isinstance(current, bool):
        lowered = raw.strip().lower()
        if lowered in ("true", "yes", "on", "1"):
            return True
        if lowered in ("false", "no", "off", "0"):
            return False
        raise CompanionConfigError(f"expected a boolean for this key, got {raw!r}")
    if isinstance(current, int) and not isinstance(current, bool):
        try:
            return int(raw)
        except ValueError as exc:
            raise CompanionConfigError(f"expected an integer, got {raw!r}") from exc
    if isinstance(current, float):
        try:
            return float(raw)
        except ValueError as exc:
            raise CompanionConfigError(f"expected a number, got {raw!r}") from exc
    if isinstance(current, (list, dict)):
        try:
            return json.loads(raw)
        except json.JSONDecodeError as exc:
            raise CompanionConfigError(f"expected JSON for this key, got {raw!r}") from exc
    if current is None:
        # An EMPTY value stays where it was: on an already-empty field it is
        # still "leave it empty", but on a string field it is a legitimate
        # empty string, which is why it is not hoisted above with null/none.
        if raw == "":
            return None
        for caster in (int, float):
            try:
                return caster(raw)
            except ValueError:
                continue
        if raw.lower() in ("true", "false"):
            return raw.lower() == "true"
        return raw
    return raw


def _assign(target: dict[str, Any], dotted: str, raw: str) -> None:
    parts = dotted.split(".")
    cursor: Any = target
    for part in parts[:-1]:
        nxt = cursor.get(part)
        if not isinstance(nxt, dict):
            nxt = {}
            cursor[part] = nxt
        cursor = nxt
    leaf = parts[-1]
    cursor[leaf] = _coerce_like(cursor.get(leaf), raw)


def _split_pairs(pairs: Iterable[str]) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    for pair in pairs:
        key, sep, value = pair.partition("=")
        if not sep or not key.strip():
            raise CompanionConfigError(f"expected key=value, got {pair!r}")
        out.append((key.strip(), value))
    return out


@models_app.command("settings")
def models_settings(
    model: str,
    set_: list[str] = typer.Option(
        [], "--set", help="key=value (dotted keys allowed); repeatable."
    ),
    json_out: bool = JSON_OPTION,
) -> None:
    """Show or change per-model settings.

    Server-side validation errors (notably ``extra_flags``, which is checked
    against the engine's own ``--help``) are reported verbatim.
    """

    async def work(client: StudioForgeClient) -> Any:
        if not set_:
            return await client.settings(model)
        # PATCH, not GET-merge-PUT: only the named fields travel, so a
        # concurrent change to some other field is not silently overwritten
        # with the stale copy this process fetched a moment earlier.
        changes: dict[str, Any] = {}
        for key, value in _split_pairs(set_):
            _assign(changes, key, value)
        return await client.patch_settings(model, changes)

    settings = with_client(work)
    if want_json(json_out):
        emit(settings)
        return
    table = _table("Setting", "Value", title=f"settings: {model}")
    for key in sorted(settings or {}):
        table.add_row(key, _short(settings[key]))
    STATE.console.print(table)
    if set_:
        STATE.console.print("saved")


# ---------------------------------------------------------------------------
# download
# ---------------------------------------------------------------------------


#: Download statuses the server will not move on from.
_TERMINAL_DOWNLOAD = frozenset({"completed", "failed", "canceled", "cancelled", "paused"})


@app.command()
def download(
    repo_id: str = typer.Argument(..., help="Hugging Face repo, e.g. unsloth/gemma-3-27b-it-GGUF"),
    quant: str | None = typer.Option(None, "--quant", help="Quant to pick, e.g. Q4_K_M."),
    file: str | None = typer.Option(
        None,
        "--file",
        help="Pick the option containing this repo file (a path from 'sfctl models repo "
        "--json' files, or its basename when unique).",
    ),
    group_id: str | None = typer.Option(
        None, "--group-id", help="Pick the option with exactly this group_id."
    ),
    no_mmproj: bool = typer.Option(False, "--no-mmproj", help="Skip the vision projector."),
    force: bool = typer.Option(False, "--force", help="Re-download files already on disk."),
    revision: str | None = typer.Option(
        None,
        "--revision",
        help="Fetch every file from this commit (a full 40-character sha, or 'main').",
    ),
    wait: bool = typer.Option(
        False,
        "--wait",
        help="With --json: block until every file is finished and print the final state. "
        f"Exit {EXIT_DOWNLOAD_INCOMPLETE} if it failed, was canceled or paused, or is no "
        f"longer listed; {EXIT_WAIT_TIMEOUT} when --timeout ran out first; "
        f"{EXIT_WAIT_LOST} when the server could not be polled after "
        "retries. 0 only when it completed.",
    ),
    timeout: float | None = typer.Option(
        None,
        "--timeout",
        min=0.0,
        help=f"With --wait: stop waiting after this many seconds (exit {EXIT_WAIT_TIMEOUT}); "
        "the download keeps running on the server.",
    ),
    json_out: bool = JSON_OPTION,
) -> None:
    """Download a model from Hugging Face, with a live progress bar.

    Progress comes from polling the server's own download state, so the bar
    survives Ctrl-C: the download keeps running server-side, and re-running this
    command re-attaches to it. --quant, --file and --group-id are exclusive; a
    quant two options share is refused by the server (ambiguous_quant) with the
    candidates listed.
    """
    use_json = want_json(json_out)
    picked = [
        flag
        for flag, value in (("--quant", quant), ("--file", file), ("--group-id", group_id))
        if value
    ]
    if len(picked) > 1:
        STATE.err.print(f"error: {' and '.join(picked)} are exclusive; pass one")
        raise typer.Exit(EXIT_USAGE)
    if timeout is not None and not (wait and use_json):
        STATE.err.print("error: --timeout needs --wait --json")
        raise typer.Exit(EXIT_USAGE)

    async def work(client: StudioForgeClient) -> Any:
        try:
            started = await client.start_download(
                repo_id,
                quant=quant,
                include_mmproj=not no_mmproj,
                force=force,
                file=file,
                group_id=group_id,
                revision=revision,
            )
        except ApiError as exc:
            if exc.code == "downloads_unavailable" or exc.status_code in (404, 405, 501):
                raise ApiError(
                    f"{client.profile.url} cannot download models "
                    f"({exc.message}). Copy the GGUF into the server's model directory and "
                    f"run 'sfctl models scan' instead.",
                    code="downloads_unavailable",
                    status_code=exc.status_code,
                ) from None
            raise
        if use_json:
            if not wait:
                return started
            return await _wait_download(client, started, timeout_s=timeout)

        queued_group = str(started.get("group_id") or "")
        STATE.console.print(
            f"{started.get('repo_id')} quant={started.get('quant')} "
            f"total={fmt_bytes(started.get('total_bytes'))} group={queued_group}"
            + (f" model={started['model_id']}" if started.get("model_id") else "")
        )
        return await _follow_download(client, queued_group, started)

    result = with_client(work)
    if use_json:
        emit(result)
        if wait:
            outcome = result.get("wait")
            if outcome == "timeout":
                raise typer.Exit(EXIT_WAIT_TIMEOUT)
            if outcome == "lost":
                raise typer.Exit(EXIT_WAIT_LOST)
            if result.get("status") != "completed":
                raise typer.Exit(EXIT_DOWNLOAD_INCOMPLETE)
        return

    files = result.get("downloads") or []
    failed = [f for f in files if str(f.get("status")) == "failed"]
    if failed:
        for entry in failed:
            STATE.err.print(
                f"error: {entry.get('filename')}: {entry.get('error') or 'download failed'}"
            )
        raise typer.Exit(1)

    status = str(result.get("status") or "")
    if result.get("vanished"):
        # The group stopped being listed before it reached a terminal status.
        # That is usually a completed download the server has already retired,
        # but it is not something this command WATCHED happen -- and it used to
        # print the same cheerful line as a verified success, carrying the
        # status the download had when it STARTED ("queued").
        STATE.err.print(
            f"warning: the server stopped listing this download before it finished "
            f"({repo_id}). It has probably completed and been retired from the "
            f"list, but this command did not see it finish."
        )
        STATE.console.print("check with: sfctl models scan && sfctl models list")
        raise typer.Exit(1)
    if status and status != "completed":
        # canceled / paused: not a failure, but not a download either.
        STATE.err.print(f"download {status}: {result.get('repo_id') or repo_id}")
        raise typer.Exit(1)
    STATE.console.print(f"download completed: {result.get('repo_id') or repo_id}")
    STATE.console.print("run 'sfctl models scan' if the new model is not listed yet")


async def _follow_download(
    client: StudioForgeClient, group_id: str, started: dict[str, Any]
) -> dict[str, Any]:
    """Poll the server's download state, one progress row per file."""
    # Deliberately NOT `dict(started)`: the starting payload carries
    # status="queued", and if the group vanished from the listing before any
    # poll saw it, returning that made a never-observed download print as a
    # finished one.
    latest: dict[str, Any] = {
        "group_id": group_id,
        "repo_id": started.get("repo_id"),
        "quant": started.get("quant"),
        "status": None,
        "downloads": [],
        "vanished": True,
    }
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        DownloadColumn(),
        TransferSpeedColumn(),
        TimeRemainingColumn(),
        console=STATE.console,
    ) as progress:
        tasks: dict[str, Any] = {}
        while True:
            snapshot = await client.downloads()
            entries = [
                entry
                for entry in (snapshot.get("downloads") or [])
                if not group_id or str(entry.get("group_id")) == group_id
            ]
            if not entries:
                break
            for entry in entries:
                key = str(entry.get("id"))
                label = f"{entry.get('filename')} [{entry.get('status')}]"
                total = entry.get("total_bytes")
                done = entry.get("downloaded_bytes") or 0
                if key not in tasks:
                    tasks[key] = progress.add_task(label, total=float(total) if total else None)
                progress.update(
                    tasks[key],
                    description=label,
                    total=float(total) if total else None,
                    completed=float(done),
                )
            statuses = {str(entry.get("status")) for entry in entries}
            latest = {
                "group_id": group_id,
                "repo_id": started.get("repo_id"),
                "quant": started.get("quant"),
                "status": _group_status(statuses),
                "downloads": entries,
                "vanished": False,
            }
            if statuses <= _TERMINAL_DOWNLOAD:
                break
            await asyncio.sleep(1.0)
    return latest


#: Seconds between polls of ``sfctl download --wait``.
_WAIT_POLL_S = 2.0
#: Consecutive failed polls ``--wait`` rides out before giving up (exit 9). At the
#: poll interval that is about ten seconds of a restarting or briefly busy server.
_WAIT_RETRIES = 5
#: Answers worth polling again: busy, rate-limited, or a proxy between us and it.
_TRANSIENT_STATUS = frozenset({429, 502, 503, 504})


def _transient_poll_error(exc: CompanionError) -> bool:
    if isinstance(exc, ServerUnreachable):
        return True
    return isinstance(exc, ApiError) and exc.status_code in _TRANSIENT_STATUS


async def _wait_download(
    client: StudioForgeClient, started: dict[str, Any], *, timeout_s: float | None = None
) -> dict[str, Any]:
    """Poll until every file of the group is terminal; return the final JSON document.

    The starting payload (``model_id``, ``dest_files``, ...) plus ``status`` --
    the group's, by the same precedence the server uses -- and the final
    per-file rows. ``paused`` counts as the end: nothing resumes it on its own.
    A group the server stops listing before it is terminal is reported as
    ``status: "unknown"`` with ``vanished: true``, never as done. Two more
    endings carry ``wait``: ``"timeout"`` when ``timeout_s`` ran out (the rows
    as last seen), and ``"lost"`` when more than ``_WAIT_RETRIES`` polls in a
    row failed with an unreachable server or a 429/502/503/504 (with
    ``error``). Any other error is raised as usual.
    """
    group = str(started.get("group_id") or "")
    deadline = None if timeout_s is None else time.monotonic() + timeout_s
    rows: list[dict[str, Any]] = []
    failures = 0
    while True:
        try:
            snapshot = await client.downloads()
        except CompanionError as exc:
            if not _transient_poll_error(exc):
                raise
            failures += 1
            if failures > _WAIT_RETRIES:
                return {
                    **started,
                    "status": _group_status({str(r.get("status")) for r in rows}),
                    "wait": "lost",
                    "error": str(exc),
                    "vanished": False,
                    "downloads": rows,
                }
        else:
            failures = 0
            rows = [
                entry
                for entry in (snapshot.get("downloads") or [])
                if str(entry.get("group_id")) == group
            ]
            if not rows:
                return {**started, "status": "unknown", "vanished": True, "downloads": []}
            statuses = {str(entry.get("status")) for entry in rows}
            if statuses <= _TERMINAL_DOWNLOAD:
                return {
                    **started,
                    "status": _group_status(statuses),
                    "vanished": False,
                    "downloads": rows,
                }
        if deadline is not None and time.monotonic() >= deadline:
            return {
                **started,
                "status": _group_status({str(r.get("status")) for r in rows}),
                "wait": "timeout",
                "vanished": False,
                "downloads": rows,
            }
        await asyncio.sleep(_WAIT_POLL_S)


# ---------------------------------------------------------------------------
# downloads (the queue)
# ---------------------------------------------------------------------------


@downloads_app.command("list")
def downloads_list(
    active: bool = typer.Option(False, "--active", help="Only queued and running files."),
    json_out: bool = JSON_OPTION,
) -> None:
    """Every file in the download queue, with progress and how it was verified."""

    async def work(client: StudioForgeClient) -> Any:
        return await client.downloads()

    payload = with_client(work)
    rows = (payload.get("active") if active else payload.get("downloads")) or []
    if want_json(json_out):
        emit({**payload, "downloads": rows} if active else payload)
        return
    if not rows:
        STATE.console.print("no downloads")
        return
    table = _table("Group", "File", "Status", "Done", "Size", "Verified", title="downloads")
    for entry in rows:
        table.add_row(
            str(entry.get("group_id") or "-"),
            str(entry.get("filename") or "-"),
            str(entry.get("status") or "-"),
            f"{float(entry.get('percent') or 0):.0f}%",
            fmt_bytes(entry.get("total_bytes")) if entry.get("total_bytes") else "unknown",
            str(entry.get("verified") or "-"),
        )
    STATE.console.print(table)
    for entry in rows:
        if entry.get("error"):
            STATE.err.print(f"{entry.get('filename')}: {entry['error']}")


def _group_action(group_id: str, json_out: bool, action: str, **kwargs: Any) -> None:
    async def work(client: StudioForgeClient) -> Any:
        method = getattr(client, f"{action}_download")
        return await method(group_id, **kwargs)

    result = with_client(work)
    if want_json(json_out):
        emit(result)
        return
    state = result.get("status") or ("canceled" if result.get("canceled") else "-")
    STATE.console.print(f"{group_id}: {state}")


@downloads_app.command("pause")
def downloads_pause(group_id: str, json_out: bool = JSON_OPTION) -> None:
    """Pause a download group; its partial files are kept for Resume."""
    _group_action(group_id, json_out, "pause")


@downloads_app.command("resume")
def downloads_resume(group_id: str, json_out: bool = JSON_OPTION) -> None:
    """Resume a paused or failed download group from its partial files."""
    _group_action(group_id, json_out, "resume")


@downloads_app.command("cancel")
def downloads_cancel(
    group_id: str,
    keep_partial: bool = typer.Option(
        False, "--keep-partial", help="Keep the .part files instead of deleting them."
    ),
    yes: bool = typer.Option(False, "--yes", help="Skip the confirmation prompt."),
    json_out: bool = JSON_OPTION,
) -> None:
    """Cancel a download group (deletes its partial files unless --keep-partial)."""
    if not keep_partial:
        _confirm(f"cancel download '{group_id}' and delete its partial files?", yes=yes)
    _group_action(group_id, json_out, "cancel", delete_partial=not keep_partial)


@downloads_app.command("leftovers")
def downloads_leftovers(
    delete: bool = typer.Option(False, "--delete", help="Delete them (needs --yes or a prompt)."),
    yes: bool = typer.Option(False, "--yes", help="Skip the confirmation prompt."),
    json_out: bool = JSON_OPTION,
) -> None:
    """Stale .part and .corrupt-* files under the model directories that no download owns."""
    if delete:
        _confirm("delete every stale leftover download file?", yes=yes)

    async def work(client: StudioForgeClient) -> Any:
        if delete:
            return await client.delete_download_leftovers(confirm=True)
        return await client.download_leftovers()

    result = with_client(work)
    if want_json(json_out):
        emit(result)
        return
    if delete:
        for entry in result.get("removed") or []:
            STATE.console.print(
                f"removed {entry.get('path')} ({fmt_bytes(entry.get('size_bytes'))})"
            )
        STATE.console.print(f"freed {fmt_bytes(result.get('freed_bytes') or 0)}")
        return
    entries = result.get("leftovers") or []
    if not entries:
        STATE.console.print("no leftover download files")
        return
    table = _table("Path", "Kind", "Size", "Age", title="leftovers")
    for entry in entries:
        age_h = float(entry.get("age_s") or 0) / 3600.0
        table.add_row(
            str(entry.get("path")),
            str(entry.get("kind")),
            fmt_bytes(entry.get("size_bytes")),
            f"{age_h / 24:.1f} d" if age_h >= 48 else f"{age_h:.1f} h",
        )
    STATE.console.print(table)
    STATE.console.print(
        f"{len(entries)} file(s), {fmt_bytes(result.get('total_bytes') or 0)}; "
        "remove with: sfctl downloads leftovers --delete --yes"
    )


def _group_status(statuses: set[str]) -> str:
    for candidate in ("failed", "running", "queued", "paused", "canceled", "completed"):
        if candidate in statuses:
            return candidate
    return "unknown"


# ---------------------------------------------------------------------------
# logs
# ---------------------------------------------------------------------------


def _new_lines(previous: Sequence[str], current: Sequence[str]) -> list[str]:
    """Lines in ``current`` not already printed, by longest-suffix overlap.

    The log endpoint returns a tail, not a cursor, so overlap detection is how
    ``--follow`` avoids reprinting the window on every poll.
    """
    if not previous:
        return list(current)
    limit = min(len(previous), len(current))
    for size in range(limit, 0, -1):
        if list(previous[-size:]) == list(current[:size]):
            return list(current[size:])
    return list(current)


def _format_log_line(line: Any) -> str:
    """Render one log entry for a human.

    The server sends structured entries for its own logs and plain strings for
    a model's llama-server passthrough. ``str()`` on the former printed a
    Python dict repr -- single quotes, a raw float timestamp, and a `message`
    field that already carries its own ISO timestamp and level, so every line
    double-printed its metadata. The pre-formatted message IS the line; the
    composed fallback only runs for an entry that lacks one.
    """
    if isinstance(line, str):
        return line
    if isinstance(line, dict):
        message = line.get("message")
        if message:
            return str(message)
        ts = line.get("ts")
        stamp = ""
        if isinstance(ts, (int, float)):
            stamp = datetime.fromtimestamp(ts).strftime("%Y-%m-%d %H:%M:%S") + " "
        level = str(line.get("level") or "").upper()
        logger = str(line.get("logger") or "")
        return f"{stamp}{level:<8}{logger} {line.get('msg') or ''}".rstrip()
    return str(line)


def _failure_line(failure: dict[str, Any]) -> str:
    """``last_failure`` of a model's log as one paragraph for a person."""
    at = failure.get("at")
    when = (
        datetime.fromtimestamp(at).strftime("%Y-%m-%d %H:%M:%S ")
        if isinstance(at, (int, float))
        else ""
    )
    text = f"\nlast failure: {when}{failure.get('summary')}"
    if failure.get("recovered_at"):
        text += " A later start worked."
    for line in failure.get("output") or []:
        text += f"\n  {line}"
    return text


@app.command()
def usage(
    since: str | None = typer.Option(None, "--from", help="First UTC day, YYYY-MM-DD."),
    until: str | None = typer.Option(None, "--to", help="Last UTC day, YYYY-MM-DD."),
    key: str | None = typer.Option(None, "--key", help="A key id or key name."),
    model: str | None = typer.Option(None, "--model", help="An exact model id."),
    group_by: str = typer.Option(
        "key,model", "--group-by", help="Comma list of day, key, model ('' for one total)."
    ),
    json_out: bool = JSON_OPTION,
) -> None:
    """Requests, tokens and errors per API key, model and day (admin scope).

    "Unknown" counts requests the engine reported no token numbers for; they are
    not estimated into the token columns.
    """

    async def work(client: StudioForgeClient) -> Any:
        params = {"from": since, "to": until, "key": key, "model": model, "group_by": group_by}
        return await client.request("GET", "usage", params=params)

    payload = with_client(work)
    if want_json(json_out):
        emit(payload)
        return
    groups = payload.get("group_by") or []
    rows = payload.get("rows") or []
    totals = payload.get("totals") or {}
    if not totals.get("requests"):
        STATE.console.print("no usage recorded for that selection")
        return
    names = {"day": "Day", "key": "Key", "model": "Model"}
    table = _table(
        *[names[g] for g in groups],
        "Requests",
        "Errors",
        "Prompt",
        "Completion",
        "Unknown",
        title="usage (days are UTC)",
    )

    def numbers(row: dict[str, Any]) -> list[str]:
        columns = ("requests", "errors", "prompt_tokens", "completion_tokens")
        return [f"{row.get(c, 0):,}" for c in (*columns, "unknown_usage_requests")]

    for row in rows:
        cells = {
            "day": row.get("day"),
            "key": row.get("key_name") or row.get("key_id"),
            "model": row.get("model") or "(none)",
        }
        table.add_row(*[str(cells[g]) for g in groups], *numbers(row))
    if groups:
        table.add_section()
        table.add_row("total", *[""] * (len(groups) - 1), *numbers(totals))
    else:
        table.add_row(*numbers(totals))
    STATE.console.print(table)
    if payload.get("truncated"):
        STATE.err.print("more rows than shown: narrow with --from/--to/--key/--model")


@app.command()
def notices(
    unread: bool = typer.Option(False, "--unread", help="Only the ones not marked as read."),
    active: bool = typer.Option(False, "--active", help="Only conditions that still hold."),
    limit: int = typer.Option(50, "--limit", min=1, max=500),
    mark_read: bool = typer.Option(False, "--mark-read", help="Mark everything as read."),
    test: bool = typer.Option(False, "--test", help="Send a test notice to the webhook."),
    json_out: bool = JSON_OPTION,
) -> None:
    """What the server thinks you should know (admin scope).

    A model given up on, a model drive gone, a disk nearly full, a key about to
    lapse, a failed engine check, download or backup, damaged files. "*" marks
    the unread ones.
    """

    async def work(client: StudioForgeClient) -> Any:
        if test:
            return await client.request("POST", "notices/test")
        if mark_read:
            return await client.request("POST", "notices/read", json_body={"all": True})
        params = {"unread": unread, "active": active, "limit": limit}
        return await client.request("GET", "notices", params=params)

    payload = with_client(work)
    if want_json(json_out):
        emit(payload)
    elif test:
        STATE.console.print(f"webhook test: {payload.get('detail')}")
    elif mark_read:
        STATE.console.print(f"marked {payload.get('marked')} as read")
    else:
        _print_notices(payload)
    if test and not payload.get("ok"):
        raise typer.Exit(1)


def _print_notices(payload: dict[str, Any]) -> None:
    rows = payload.get("notices") or []
    if not rows:
        STATE.console.print("nothing to report")
    for row in rows:
        stamp = row.get("resolved_at") or row.get("raised_at") or 0
        state = "resolved" if row.get("resolved_at") else str(row.get("severity"))
        mark = " " if row.get("read") else "*"
        when = time.strftime("%Y-%m-%d %H:%M", time.localtime(stamp))
        STATE.console.print(
            f"{mark} {when}  {state:<8} {row.get('message')}", markup=False, soft_wrap=True
        )
        if not row.get("resolved_at"):
            STATE.console.print(f"      {row.get('action')}", markup=False, soft_wrap=True)
    hook = payload.get("webhook") or {}
    if hook.get("last_error"):
        STATE.err.print(f"webhook to {hook.get('host')} failed: {hook['last_error']}", markup=False)


@app.command()
def logs(
    model: str | None = typer.Argument(None, help="Model id for per-model llama-server logs."),
    follow: bool = typer.Option(False, "--follow", "-f", help="Poll and print new lines."),
    n: int = typer.Option(200, "-n", help="How many lines to show."),
    level: str | None = typer.Option(None, "--level", help="Minimum level (server logs only)."),
    json_out: bool = JSON_OPTION,
) -> None:
    """Show server logs, or one model's llama-server output. Ctrl-C exits 0.

    For a model, the last line says why it last failed to load or crashed, and
    what to do about it (on stderr, so the log itself still pipes cleanly).
    """
    last_failure: dict[str, Any] = {}

    async def fetch(client: StudioForgeClient) -> list[str]:
        if model:
            payload = await client.model_logs(model, n)
        else:
            payload = await client.logs(n, level)
        lines = payload.get("lines") or []
        if model and not lines and not payload.get("path"):
            # The server answers 200 with an empty list for a model id it does
            # not know, so rendering it verbatim printed nothing and exited 0 --
            # a typo'd id looked like a quiet success. `models info` on the same
            # id exits 1; match that.
            raise CompanionError(f"no logs for {model!r} -- the server does not know that model id")
        failure = payload.get("last_failure")
        last_failure.clear()
        if isinstance(failure, dict):
            last_failure.update(failure)
        return [_format_log_line(line) for line in lines]

    async def work(client: StudioForgeClient) -> Any:
        lines = await fetch(client)
        if want_json(json_out):
            shown: dict[str, Any] = {"model_id": model, "lines": lines}
            if last_failure:
                shown["last_failure"] = dict(last_failure)
            return shown
        for line in lines:
            typer.echo(line)
        if last_failure.get("summary"):
            typer.echo(_failure_line(last_failure), err=True)
        if not follow:
            return None
        previous = lines
        while True:
            await asyncio.sleep(1.5)
            current = await fetch(client)
            for line in _new_lines(previous, current):
                typer.echo(line)
            previous = current

    result = with_client(work)
    if want_json(json_out) and result is not None:
        emit(result)


# ---------------------------------------------------------------------------
# config
# ---------------------------------------------------------------------------

# "pin" is here because GET /api/openclaw-setup returns the MCP pairing PIN
# as `mcp_pin`, and that name contains none of the other hints. The server
# only fills it in when `server.api_key` is set, so the leak stayed latent
# on a rig with auth off -- and would have armed itself the moment someone
# hardened the server by setting a key. This command's whole contract is
# that its default output is safe to paste into a chat or an issue.
_SECRET_HINTS = ("api_key", "token", "secret", "password", "pin")

#: The server's sentinel for "auth is disabled" (see ``GET /api/openclaw-setup``).
#: It is not a secret, and redacting it once produced the nonsense value
#: ``not-...ed`` in the printed snippets.
_NO_KEY_SENTINEL = "not-required"


def _redact_tree(value: Any, key: str = "") -> Any:
    """Belt-and-braces redaction of anything secret-looking.

    The server already redacts, but this command also prints values the user
    just typed, and a key must never reach a terminal, a scrollback buffer or a
    pasted bug report. The one exception is the server's ``not-required``
    sentinel, which means "there is no key" and must stay readable.
    """
    if isinstance(value, dict):
        return {k: _redact_tree(v, str(k)) for k, v in value.items()}
    if isinstance(value, list):
        return [_redact_tree(v, key) for v in value]
    if (
        isinstance(value, str)
        and value != _NO_KEY_SENTINEL
        and any(hint in key.lower() for hint in _SECRET_HINTS)
    ):
        return redact(value)
    return value


@config_app.command("get")
def config_get(
    key: str | None = typer.Argument(None, help="Dotted key, e.g. models.default_ctx."),
    json_out: bool = JSON_OPTION,
) -> None:
    """Read the server configuration (secrets redacted)."""

    async def work(client: StudioForgeClient) -> Any:
        return await client.get_config()

    payload = with_client(work)
    config = _redact_tree(payload.get("config") or {})
    if key:
        cursor: Any = config
        for part in key.split("."):
            if not isinstance(cursor, dict) or part not in cursor:
                STATE.err.print(f"error: no such config key: {key}")
                raise typer.Exit(EXIT_USAGE)
            cursor = cursor[part]
        if want_json(json_out):
            emit({key: cursor})
        else:
            typer.echo(
                json.dumps(cursor, indent=2, default=str)
                if isinstance(cursor, (dict, list))
                else str(cursor)
            )
        return

    if want_json(json_out):
        emit(
            {
                "config": config,
                "config_path": payload.get("config_path"),
                "restart_required_keys": payload.get("restart_required_keys"),
            }
        )
        return

    table = _table("Key", "Value", title=f"server config ({payload.get('config_path')})")
    for dotted, value in sorted(_flatten(config)):
        table.add_row(dotted, _short(value))
    STATE.console.print(table)


def _flatten(value: Any, prefix: str = "") -> list[tuple[str, Any]]:
    """Dotted key/value pairs, one row per leaf -- an EMPTY dict included.

    An empty dict is a leaf, not an absence: ``models.ttl_by_priority`` and
    ``planner.reserved_mb`` both default to ``{}``, and recursing into them
    produced no rows at all, so ``sfctl config get`` listed neither and the
    only way to learn the keys exist was to read the server source. The root
    is the one dict with no name to print, so an empty config stays empty.
    """
    out: list[tuple[str, Any]] = []
    if isinstance(value, dict):
        if not value:
            return [(prefix, value)] if prefix else []
        for key, item in value.items():
            out.extend(_flatten(item, f"{prefix}.{key}" if prefix else str(key)))
    else:
        out.append((prefix, value))
    return out


@config_app.command("set")
def config_set(
    pairs: list[str] = typer.Argument(..., help="key=value pairs, e.g. models.default_ctx=8192"),
    yes: bool = typer.Option(False, "--yes", help="Skip the confirmation."),
    json_out: bool = JSON_OPTION,
) -> None:
    """Change server configuration keys."""
    # This writes config.yaml on the rig and can disable auth or repoint the
    # model directory. Every other server-mutating command here is gated; this
    # one was not, so an agent or a typo could reconfigure the server with no
    # prompt and no tty check.
    _confirm(f"change server config on the rig ({len(pairs)} key(s))?", yes=yes)

    async def work(client: StudioForgeClient) -> Any:
        current = await client.get_config()
        config = current.get("config") or {}
        updates: dict[str, Any] = {}
        for key, raw in _split_pairs(pairs):
            cursor: Any = config
            for part in key.split("."):
                cursor = cursor.get(part) if isinstance(cursor, dict) else None
            updates[key] = _coerce_like(cursor, raw)
        return await client.set_config(updates)

    result = with_client(work)
    if want_json(json_out):
        emit(result)
        return
    STATE.console.print(f"updated: {', '.join(result.get('updated') or [])}")
    restart = result.get("restart_required") or []
    if restart:
        STATE.console.print(
            f"restart required for: {', '.join(restart)}  (sfctl recover --restart)"
        )


# ---------------------------------------------------------------------------
# update
# ---------------------------------------------------------------------------


@app.command()
def update(
    engine: str | None = typer.Option(
        None, "--engine", help="Install this llama.cpp engine tag instead of updating the app."
    ),
    check: bool = typer.Option(False, "--check", help="Only report current vs latest."),
    yes: bool = typer.Option(False, "--yes", help="Skip the confirmation prompt."),
    json_out: bool = JSON_OPTION,
) -> None:
    """Update the llama.cpp engine (--engine TAG) or the server itself.

    Installing either restarts things, so it needs confirmation; ``--check``
    never changes anything.
    """
    if not check and not yes:
        target = f"install llama.cpp engine {engine}" if engine else "install the server update"
        _confirm(f"{target} (restarts the server)?", yes=yes)

    async def work(client: StudioForgeClient) -> Any:
        if engine:
            info = await client.engine()
            if check:
                releases: Any
                try:
                    releases = await client.engine_releases(10)
                except CompanionError as exc:
                    releases = {"error": str(exc)}
                return {"mode": "engine-check", "engine": info, "releases": releases}
            if want_json(json_out):
                return {
                    "mode": "engine-install",
                    "result": await client.engine_install(engine),
                }
            with STATE.console.status(
                f"installing engine {engine} (downloads, extracts, smoke-tests)...", spinner="dots"
            ):
                return {"mode": "engine-install", "result": await client.engine_install(engine)}

        if check:
            return {"mode": "app-check", "status": await client.update_status(check=True)}
        if want_json(json_out):
            return {"mode": "app-install", "result": await client.update_install(confirm=True)}
        with STATE.console.status("installing update (drains, verifies, can roll back)..."):
            return {"mode": "app-install", "result": await client.update_install(confirm=True)}

    result = with_client(work)
    if want_json(json_out):
        emit(result)
        return

    console = STATE.console
    mode = result["mode"]
    if mode == "engine-check":
        info = result["engine"] or {}
        active = info.get("active") or {}
        table = _table("Field", "Value", title="llama.cpp engine")
        table.add_row("pinned tag", str(info.get("pinned_tag")))
        table.add_row("active tag", str(active.get("tag") or "not installed"))
        table.add_row("variant", str(active.get("variant") or "-"))
        table.add_row(
            "installed", ", ".join(str(e.get("tag")) for e in info.get("installed") or []) or "-"
        )
        releases = result.get("releases")
        tags = _release_tags(releases)
        if tags:
            table.add_row("latest available", tags[0])
            table.add_row("recent", ", ".join(tags[:5]))
        elif isinstance(releases, dict) and releases.get("error"):
            table.add_row("latest available", f"unavailable: {releases['error']}")
        console.print(table)
        return

    if mode == "app-check":
        payload = result["status"] or {}
        table = _table("Field", "Value", title="server update")
        for key in (
            "current_version",
            "current_release",
            "latest_version",
            "latest_tag",
            "update_available",
            "previous_release",
            "checked_at",
            "error",
        ):
            if payload.get(key) is not None:
                table.add_row(key, str(payload[key]))
        console.print(table)
        if payload.get("update_available"):
            console.print("run 'sfctl update --yes' to install it")
        return

    console.print(json.dumps(result.get("result"), indent=2, default=str))


def _release_tags(releases: Any) -> list[str]:
    """Tag list from either shape a releases endpoint may return.

    ``engine/releases`` yields plain tag strings and ``update/releases`` yields
    objects; both spellings show up depending on which endpoint answered.
    """
    if isinstance(releases, dict):
        items = releases.get("releases") or []
    elif isinstance(releases, list):
        items = releases
    else:
        return []
    tags: list[str] = []
    for item in items:
        if isinstance(item, dict):
            tag = item.get("tag") or item.get("version") or item.get("name")
            if tag:
                tags.append(str(tag))
        elif item:
            tags.append(str(item))
    return tags


# ---------------------------------------------------------------------------
# chat
# ---------------------------------------------------------------------------


@app.command()
def chat(
    model: str,
    system: str | None = typer.Option(None, "--system", help="System prompt."),
    temp: float | None = typer.Option(None, "--temp", help="Temperature."),
) -> None:
    """Interactive streaming chat. '/exit' quits; Ctrl-C exits 0.

    Goes through the OpenAI endpoint on purpose, so this exercises the same
    just-in-time load path any real client would.
    """
    console = STATE.console
    messages: list[dict[str, Any]] = []
    if system:
        messages.append({"role": "system", "content": system})

    async def work(client: StudioForgeClient) -> None:
        console.print(f"chat with {model} -- /exit to quit, Ctrl-C to abort")
        while True:
            try:
                # Off-thread so the event loop is free while the user types.
                line = await asyncio.to_thread(input, "you> ")
            except EOFError:
                return
            text = line.strip()
            if not text:
                continue
            if text in ("/exit", "/quit"):
                return
            messages.append({"role": "user", "content": text})
            prompt_label = "assistant> " if STATE.no_color else "[bold]assistant>[/bold] "
            console.print(prompt_label, end="")
            started = time.perf_counter()
            chunks = 0
            reply: list[str] = []
            async for piece in client.chat_stream(model, messages, temperature=temp):
                chunks += 1
                reply.append(piece)
                console.print(piece, end="", highlight=False, markup=False)
            elapsed = max(time.perf_counter() - started, 1e-6)
            tokens = int(client.last_usage.get("completion_tokens") or 0) or chunks
            console.print()
            console.print(
                f"  [{tokens} tok in {elapsed:.1f}s = {tokens / elapsed:.1f} tok/s]",
                highlight=False,
            )
            messages.append({"role": "assistant", "content": "".join(reply)})

    with_client(work)


# ---------------------------------------------------------------------------
# recover (watchdog)
# ---------------------------------------------------------------------------


@app.command()
def search(
    query: str = typer.Argument(..., help="What to look for on Hugging Face."),
    limit: int = typer.Option(20, "--limit", help="How many repos to return (max 100)."),
    author: str | None = typer.Option(None, "--author", help="Restrict to one publisher."),
    sort: str = typer.Option("downloads", "--sort", help="downloads | likes | updated."),
    newer_than_days: int | None = typer.Option(
        None, "--newer-than", help="Only repos touched within this many days."
    ),
    json_out: bool = JSON_OPTION,
) -> None:
    """Search Hugging Face for GGUF repos.

    The listing carries no file sizes -- that is a limit of the search API, not
    of this command -- so it is the first half of a pair: `sfctl search` to find
    the repo, then `sfctl models repo <id>` to read the GGUF headers and get a
    real fit verdict per quant.
    """

    async def work(client: StudioForgeClient) -> Any:
        return await client.hf_search(
            query, limit=limit, author=author, sort=sort, newer_than_days=newer_than_days
        )

    payload = with_client(work)
    if want_json(json_out):
        emit(payload)
        return
    repos = payload.get("repos") or []
    if not repos:
        STATE.console.print(f"nothing found for {query!r}")
        return
    # Deliberately NO fit column. The search API reports no file sizes, so
    # every verdict here comes back "unknown" -- a column that is always the
    # same word is noise, and pretending otherwise would be worse. The fit
    # question is answered by `models repo`, which reads the GGUF headers.
    table = _table("Repo", "Downloads", "Likes", "Updated", "Quants", title=f"search: {query}")
    for entry in repos:
        quants = entry.get("quants") or []
        days = entry.get("updated_days_ago")
        table.add_row(
            str(entry.get("repo_id") or "-"),
            f"{entry['downloads']:,}" if isinstance(entry.get("downloads"), int) else "-",
            str(entry.get("likes") if entry.get("likes") is not None else "-"),
            f"{days:.0f}d ago" if isinstance(days, (int, float)) else "-",
            str(len(quants)) if quants else "-",
        )
    STATE.console.print(table)
    if payload.get("truncated"):
        STATE.console.print("(truncated -- raise --limit for more)")
    STATE.console.print("per-quant sizes and fit detail: sfctl models repo <repo-id>")


# ---------------------------------------------------------------------------
# leases (D43)
# ---------------------------------------------------------------------------


@leases_app.command("list")
def leases_list(json_out: bool = JSON_OPTION) -> None:
    """Every standing GPU lease: which cards, held by whom, for what."""

    async def work(client: StudioForgeClient) -> Any:
        return await client.leases()

    payload = with_client(work)
    if want_json(json_out):
        emit(payload)
        return
    _warn_lease_table(payload)
    standing = payload.get("leases") or []
    if not standing:
        STATE.console.print("no GPU leases standing")
        return
    table = _table(
        "Lease",
        "GPUs",
        "Holder",
        "Prio",
        "State",
        "For",
        "Instances",
        "Reason",
        "Idle",
        "Expires in",
    )
    for lease in standing:
        model_ids = lease.get("model_ids") or []
        expires = lease.get("expires_at")
        table.add_row(
            str(lease.get("id")),
            ",".join(str(d) for d in lease.get("devices") or []),
            str(lease.get("holder") or "?"),
            # Pre-D56 servers send neither: "-" rather than a made-up class.
            str(lease.get("priority") or "-"),
            str(lease.get("state") or "-"),
            ", ".join(model_ids) if model_ids else "nothing may load",
            # D91: the lease's own copies, with their cards and state.
            instances_cell(lease.get("instances")),
            str(lease.get("reason") or ""),
            fmt_duration(lease.get("idle_s")),
            fmt_duration(expires - time.time()) if isinstance(expires, (int, float)) else "never",
        )
    STATE.console.print(table)


def instances_cell(rows: Any) -> str:
    """``pub/x:2 [0,1] loaded; pub/x@b [2,3] unloaded`` -- a lease's instances (D91)."""
    if not rows:
        return "-"
    parts = []
    for row in rows:
        cards = ",".join(str(d) for d in row.get("devices") or [])
        parts.append(f"{row.get('id')} [{cards}] {row.get('state') or '?'}")
    return "; ".join(parts)


def parse_instance_option(value: str) -> dict[str, Any]:
    """One ``--instance``: a model id, or a JSON object ``{"model": ..., "launch": {...}}``."""
    text = value.strip()
    if text.startswith("{"):
        try:
            parsed = json.loads(text)
        except ValueError as exc:
            raise ValueError(f"--instance {value!r} is not valid JSON: {exc}") from exc
        if not isinstance(parsed, dict):
            raise ValueError(f"--instance {value!r} must be a JSON object")
        return parsed
    if not text:
        raise ValueError("--instance needs a model id")
    return {"model": text}


@leases_app.command("add")
def leases_add(
    devices: str = typer.Option(
        ...,
        "--devices",
        help="CUDA indices, comma separated: 0,1. Or auto: the server picks free cards that fit.",
    ),
    count: int | None = typer.Option(None, "--count", help="With auto: how many cards."),
    min_free: float | None = typer.Option(
        None, "--min-free", help="With auto: GiB that must be free on each card."
    ),
    card_class: str | None = typer.Option(
        None, "--class", help="Card classes that will do, comma separated (see sfctl plan)."
    ),
    duration: str | None = typer.Option(
        None, "--for", help="How long you expect to need them: 45m, 2h. Shown in the plan only."
    ),
    memory: float | None = typer.Option(
        None, "--memory", help="System memory in GiB it will use. Shown in the plan only."
    ),
    models: str | None = typer.Option(
        None, "--models", help="Comma-separated model ids allowed on these cards. Omit for none."
    ),
    holder: str = typer.Option("sfctl", "--holder", help="Who is holding them."),
    reason: str = typer.Option("", "--reason", help="Why, for whoever reads the lease book."),
    ttl: float | None = typer.Option(
        3600.0, "--ttl", help="Release after this many idle seconds. 0 means never."
    ),
    force: bool = typer.Option(
        False, "--force", help="Take the cards even if a resident must be evicted."
    ),
    instance: list[str] | None = typer.Option(
        None,
        "--instance",
        help=(
            "A copy of a model on these cards (repeatable): a model id, or JSON like "
            '\'{"model": "<id>", "tag": "b", "launch": {"ctx_size": 32768, "parallel": 4}}\'. '
            "Each becomes <id>:<n> (or <id>@<tag>), is loaded now, and ends with the lease."
        ),
    ),
    json_out: bool = JSON_OPTION,
) -> None:
    """Claim GPUs so nothing else is planned onto them.

    ``--instance`` (D91) asks for copies of a model on the claimed cards -- two
    holders of one model each get their own instead of fighting over one. The
    reply lists each copy's id: send THAT as ``model`` in chat requests.

    With no ``--models`` the cards are held for something OUTSIDE this server
    (an image-generation run, a training job) and nothing at all may load on
    them -- which is the stronger claim, not the weaker one.

    The idle TTL is the safety net: a crashed benchmark cannot hold a card
    forever. ``--ttl 0`` disables it, so use it only for a holder that
    something is watching.
    """
    from studioforge_companion.broker import needs_of

    auto = devices.strip().lower() == "auto"
    try:
        device_list = [] if auto else [int(part) for part in devices.split(",") if part.strip()]
    except ValueError:
        STATE.err.print(f"error: --devices must be CUDA indices like '0,1', got {devices!r}")
        raise typer.Exit(EXIT_USAGE) from None
    needs = needs_of(count, card_class, min_free, memory, duration)
    if not device_list and not auto:
        STATE.err.print("error: --devices needs at least one CUDA index")
        raise typer.Exit(EXIT_USAGE)
    model_ids = [m.strip() for m in models.split(",") if m.strip()] if models else None
    try:
        instances = [parse_instance_option(value) for value in instance or []]
    except ValueError as exc:
        STATE.err.print(f"error: {exc}")
        raise typer.Exit(EXIT_USAGE) from None

    async def work(client: StudioForgeClient) -> Any:
        return await client.create_lease(
            devices="auto" if auto else device_list,
            model_ids=model_ids,
            holder=holder,
            reason=reason,
            # `--ttl 0` is the wire form of "no expiry"; the API wants null.
            idle_ttl_s=ttl or None,
            force=force,
            instances=instances or None,
            needs=needs,
        )

    payload = with_client(work)
    if want_json(json_out):
        emit(payload)
        return
    STATE.console.print(
        f"lease {payload.get('id')} holds GPU "
        f"{','.join(str(d) for d in payload.get('devices') or [])} for "
        f"{payload.get('holder')}"
    )
    for row in payload.get("instances") or []:
        STATE.console.print(
            f"  instance {row.get('id')} on GPU "
            f"{','.join(str(d) for d in row.get('devices') or [])}: {row.get('state')}"
            f" (send model={row.get('model')!r})"
        )
    STATE.console.print(f"release it with: sfctl leases release {payload.get('id')}")


def _warn_lease_table(payload: Any) -> None:
    table = payload.get("lease_table") if isinstance(payload, dict) else None
    if table == "unreadable":
        STATE.console.print(
            "THE LEASE TABLE CANNOT BE READ: every GPU counts as leased, nothing loads. Look at "
            "the server's disk and database. If no program holds a GPU: "
            "sfctl leases declare-empty",
            style="bold red",
            markup=False,
        )
    elif table == "damaged_rows":
        STATE.console.print(
            "STORED LEASES ARE DAMAGED: their GPUs count as leased by somebody unknown (see the "
            "leases). If no program uses them: sfctl leases declare-empty",
            style="bold red",
            markup=False,
        )
    elif table is not None:
        STATE.console.print(
            "the lease table cannot be read and was declared empty; leases do not survive a "
            "restart until it can",
            style="bold yellow",
            markup=False,
        )


@leases_app.command("declare-empty")
def leases_declare_empty(
    yes: bool = typer.Option(False, "--yes", "-y", help="Do not ask."),
    json_out: bool = JSON_OPTION,
) -> None:
    """While the lease table cannot be read: say that no program holds a GPU."""
    if not yes:
        typer.confirm(
            "Is no program using a GPU under a lease? One that is would lose it to the next load",
            abort=True,
        )

    async def work(client: StudioForgeClient) -> Any:
        return await client.declare_leases_empty()

    payload = with_client(work)
    if want_json(json_out):
        emit(payload)
        return
    STATE.console.print(
        f"declared empty; {payload.get('standing', 0)} known lease(s) stand. Models load again."
    )


@leases_app.command("release")
def leases_release(lease_id: str, json_out: bool = JSON_OPTION) -> None:
    """Give the cards back."""

    async def work(client: StudioForgeClient) -> Any:
        return await client.release_lease(lease_id)

    payload = with_client(work)
    if want_json(json_out):
        emit(payload)
        return
    released = payload.get("released") or {}
    STATE.console.print(
        f"released {released.get('id', lease_id)}: GPU "
        f"{','.join(str(d) for d in released.get('devices') or [])} free"
    )


# ---------------------------------------------------------------------------
# tenants (D77)
# ---------------------------------------------------------------------------


def _tenants_table(tenants: list[dict[str, Any]]) -> Table:
    table = _table(
        "Tenant", "Kind", "Health", "Version", "Class", "GPUs", "Leases", "Checked", title="Tenants"
    )
    for row in tenants:
        health = row.get("health") or {}
        checked = health.get("checked_at")
        state = str(health.get("state") or "unpolled")
        code = health.get("status_code")
        if code is not None:
            state = f"{state} ({code})"
        elif health.get("error"):
            state = f"{state} ({health['error']})"
        table.add_row(
            str(row.get("name") or "?"),
            str(row.get("kind") or "tenant") + (" *" if row.get("registered") else ""),
            state,
            str(row.get("version") or "-"),
            str(row.get("default_priority") or "-"),
            ",".join(str(d) for d in row.get("devices") or []) or "-",
            str(row.get("lease_count") or 0),
            (
                f"{fmt_duration(time.time() - checked)} ago"
                if isinstance(checked, (int, float))
                else "-"
            ),
        )
    return table


@tenants_app.command("list")
def tenants_list(json_out: bool = JSON_OPTION) -> None:
    """Every known tenant: kind, health, version, the cards it leases.

    A ``*`` after the kind means the program registered itself this session
    (``POST /api/tenants/register``); the others are the operator's declarations
    in ``tenants.registry``. StudioForge never starts or stops one (D79): an
    ``unreachable`` tenant is not running, and starting it is yours.
    """

    async def work(client: StudioForgeClient) -> Any:
        return await client.tenants()

    payload = with_client(work)
    if want_json(json_out):
        emit(payload)
        return
    tenants = payload.get("tenants") or []
    if not tenants:
        STATE.console.print(
            "no tenants known (declare one in tenants.registry, or have it register itself)"
        )
        return
    STATE.console.print(_tenants_table(tenants))


@tenants_app.command("warm")
def tenants_warm(name: str, json_out: bool = JSON_OPTION) -> None:
    """Ask a module to warm up (load its models) through its own warm endpoint.

    Relayed by the server; nothing is launched. A tenant that is not a module,
    or registered no warm URL, is refused; a module that does not answer is
    reported as unreachable.
    """

    async def work(client: StudioForgeClient) -> Any:
        return await client.warm_tenant(name)

    payload = with_client(work)
    if want_json(json_out):
        emit(payload)
        return
    STATE.console.print(
        f"{payload.get('tenant', name)} answered {payload.get('status_code')} to the warm request"
    )


@leases_app.command("touch")
def leases_touch(lease_id: str, json_out: bool = JSON_OPTION) -> None:
    """Restart the idle clock on a lease that is still in use.

    For a holder outside this server: the server cannot see that an image job
    is still running, so a long one has to say so or the sweep reclaims its
    cards mid-run.
    """

    async def work(client: StudioForgeClient) -> Any:
        return await client.touch_lease(lease_id)

    payload = with_client(work)
    if want_json(json_out):
        emit(payload)
        return
    expires = payload.get("expires_at")
    when = fmt_duration(expires - time.time()) if isinstance(expires, (int, float)) else "never"
    STATE.console.print(f"lease {payload.get('id', lease_id)} touched; expires in {when}")


@app.command()
def recover(
    restart: bool = typer.Option(False, "--restart", help="Restart the main server process."),
    kill: str | None = typer.Option(None, "--kill", help="Kill one model's llama-server child."),
    nuke: bool = typer.Option(False, "--nuke", help="Kill every model child."),
    gpus: bool = typer.Option(False, "--gpus", help="Read GPU state THROUGH the watchdog."),
    show_logs: int | None = typer.Option(
        None, "--logs", help="Tail this many server log lines through the watchdog."
    ),
    log_model: str | None = typer.Option(
        None, "--log-model", help="With --logs: one model's log instead of the server's."
    ),
    show_config: bool = typer.Option(
        False, "--config", help="Read the server config through the watchdog."
    ),
    yes: bool = typer.Option(False, "--yes", help="Skip the confirmation prompt."),
    json_out: bool = JSON_OPTION,
) -> None:
    """Talk to the WATCHDOG, which answers when the main server is wedged.

    With no flags this prints the watchdog's own health diagnosis. The watchdog
    is a separate process on a separate port (default 1235) precisely so this
    command still works when nothing else does.

    ``--gpus``, ``--logs`` and ``--config`` are the READ side of that. They
    exist because the diagnostics with the same names on the main server are
    served by the process that is not answering: without them this command
    offered a health check and three ways to kill things, and no way to LOOK
    at the box before deciding which. Nothing here changes anything.
    """
    diagnostics = [gpus, show_logs is not None, show_config]
    actions = [restart, kill is not None, nuke]
    if sum(bool(f) for f in diagnostics + actions) > 1:
        STATE.err.print(
            "error: pick one thing at a time -- each of --restart/--kill/--nuke/--gpus/"
            "--logs/--config is a single watchdog tool call."
        )
        raise typer.Exit(EXIT_USAGE)
    if log_model is not None and show_logs is None:
        STATE.err.print("error: --log-model needs --logs <n>")
        raise typer.Exit(EXIT_USAGE)
    from studioforge_companion.mcp_proxy import (
        call_watchdog_tool,
        describe_exception,
        probe_watchdog_auth,
        result_text,
    )

    if restart:
        _confirm("restart the StudioForge server (drops in-flight requests)?", yes=yes)
    if nuke:
        _confirm("kill every loaded model?", yes=yes)
    if kill:
        # The watchdog resolves this alias exact -> case-insensitive -> substring,
        # so "gemma" can match more than one loaded model. Name what was asked
        # for; the operator is the only one who knows which they meant.
        _confirm(f"SIGKILL the model child matching {kill!r}?", yes=yes)

    profile = _resolve_profile()
    # The user already confirmed above (or passed --yes), so the watchdog's own
    # confirm gate is satisfied here. Sending {} made the tool return its
    # "needs confirmation" refusal -- printed as success with exit 0, i.e. a
    # recover command that never recovered anything. And the kill tool's
    # parameter is model_name, not model_id; the wrong name failed schema
    # validation.
    tool, arguments = "health", {}
    if restart:
        tool, arguments = "restart_server", {"confirm": True}
    elif kill:
        tool, arguments = "kill_model", {"model_name": kill}
    elif nuke:
        tool, arguments = "nuke_all_models", {"confirm": True}
    elif gpus:
        tool, arguments = "gpu_status", {}
    elif show_logs is not None:
        tool, arguments = "tail_logs", {"n": show_logs}
        if log_model:
            arguments["model_id"] = log_model
    elif show_config:
        tool, arguments = "get_config", {}

    async def work() -> Any:
        try:
            result = await call_watchdog_tool(profile, tool, arguments)
        except Exception as exc:
            detail = describe_exception(exc)
            lowered = detail.lower()
            refused = "401" in detail or "credential" in lowered or "unauthor" in lowered
            if not refused:
                # The MCP client hides the status code; ask the watchdog directly.
                refused = await probe_watchdog_auth(profile) == "unauthorized"
            if refused:
                # The watchdog guards the recovery tools with the same
                # credential as the main server: server.api_key, or the MCP
                # pairing PIN when no key is set. "Cannot reach" would send the
                # user off to check a process that is up and answering.
                have = "this profile has a key" if profile.api_key else "this profile has no key"
                raise CompanionError(
                    f"the StudioForge watchdog at {profile.watchdog_mcp_url} needs a credential "
                    f"({have}).\n"
                    "  - it accepts the server's API key, or the MCP pairing PIN when no key "
                    "is set\n"
                    "  - the PIN is on the control panel: Setup -> Network & access -> the eye "
                    "button next to 'MCP pairing PIN' (or `studioforge config` on the host)\n"
                    f"  - pair this profile with it: sfctl servers add {profile.name} "
                    f"{profile.url} --api-key <PIN> --use"
                ) from None
            raise CompanionError(
                f"cannot reach the StudioForge watchdog at {profile.watchdog_mcp_url} "
                f"({detail}).\n"
                f"  - the watchdog is a separate process: check it is running on the host\n"
                f"  - it defaults to port 1235; set 'servers.<name>.watchdog_url' if it moved"
            ) from None
        return {
            "tool": tool,
            "is_error": bool(result.is_error),
            "text": result_text(result),
            "structured": result.structured_content,
        }

    payload = run(work())
    if want_json(json_out):
        emit(payload)
        if payload["is_error"]:
            raise typer.Exit(1)
        return
    STATE.console.print(Panel(payload["text"] or "(no output)", title=f"watchdog: {tool}"))
    if payload["is_error"]:
        raise typer.Exit(1)


# ---------------------------------------------------------------------------
# openclaw-setup
# ---------------------------------------------------------------------------


@app.command("openclaw-setup")
def openclaw_setup(
    reveal_key: bool = typer.Option(
        False, "--reveal-key", help="Print the API key in full instead of redacted."
    ),
    json_out: bool = JSON_OPTION,
) -> None:
    """Print the snippets that point OpenClaw at this server.

    The key is redacted unless ``--reveal-key`` is passed: the default has to be
    safe to paste into a chat or an issue.
    """

    async def work(client: StudioForgeClient) -> Any:
        return await client.openclaw_setup()

    payload = with_client(work)
    if not reveal_key:
        payload = _redact_tree(payload)
        inference = payload.get("inference") or {}
        if isinstance(inference, dict) and inference.get("OPENAI_API_KEY") is None:
            inference["OPENAI_API_KEY"] = "not-required"

    if want_json(json_out):
        emit(payload)
        return

    console = STATE.console
    inference = payload.get("inference") or {}
    env_lines = "\n".join(f"{key}={value}" for key, value in inference.items())
    console.print(Panel(env_lines or "(none)", title="1. inference endpoint", expand=False))
    console.print(
        Panel(
            json.dumps(payload.get("mcp") or {}, indent=2),
            title="2. MCP registration (stdio, merges management + recovery tools)",
            expand=False,
        )
    )
    companion = payload.get("companion_config") or {}
    # With auth disabled the server sends the "not-required" sentinel; printing
    # ``sfctl config-local set server.api_key=not-required`` would have the user
    # store that literal string as a key. Skip the line instead.
    lines = "\n".join(
        f"sfctl config-local set {key}={value}"
        for key, value in companion.items()
        if not (key.endswith("api_key") and value == _NO_KEY_SENTINEL)
    )
    if lines:
        console.print(Panel(lines, title="3. companion profile", expand=False))
    key_redacted = (
        not reveal_key
        and isinstance(inference, dict)
        and inference.get("OPENAI_API_KEY") not in (None, _NO_KEY_SENTINEL)
    )
    if key_redacted:
        console.print("(API key redacted -- re-run with --reveal-key to paste the real one)")


# ---------------------------------------------------------------------------
# mcp
# ---------------------------------------------------------------------------


@app.command()
def mcp() -> None:
    """Run the stdio MCP server OpenClaw registers.

    Merges the main app's 36 management tools with the watchdog's 10 recovery
    tools into one 43-tool list. Watchdog tools stay available when the main
    server is down, which is the entire reason the two planes are separate.

    Watchdog tools are exposed with a 'recovery_' prefix unless they are on the
    proxy's allowlist of watchdog-only names -- an allowlist, not collision
    detection, so 'health' becomes 'recovery_health' even though nothing on the
    management plane is called that. Prefixing a name needlessly costs nothing;
    failing to prefix one that collides would let a recovery tool shadow a
    management tool.
    """
    from studioforge_companion.mcp_proxy import McpProxy

    profile = _resolve_profile()
    proxy = McpProxy(profile)
    try:
        asyncio.run(proxy.serve_stdio())
    except KeyboardInterrupt:
        raise typer.Exit(0) from None


# ---------------------------------------------------------------------------
# servers (local profiles)
# ---------------------------------------------------------------------------


@servers_app.command("list")
def servers_list(json_out: bool = JSON_OPTION) -> None:
    """List local server profiles (keys redacted)."""
    cfg = _load_local()
    rows = [profile.describe() for _, profile in sorted(cfg.servers.items())]
    if want_json(json_out):
        emit({"default": cfg.default, "config_path": str(config_path()), "servers": rows})
        return
    table = _table("Name", "URL", "API key", "Watchdog", "Default", title=str(config_path()))
    for row in rows:
        table.add_row(
            str(row["name"]),
            str(row["url"]),
            str(row["api_key"] or "-"),
            str(row["watchdog_url"]) + ("" if row["watchdog_url_explicit"] else " (derived)"),
            fmt_bool(row["name"] == cfg.default),
        )
    STATE.console.print(table)
    if not rows:
        STATE.console.print("no servers yet: sfctl servers add rig http://<host>:1234")


def _load_local() -> CompanionConfig:
    try:
        return load_companion_config()
    except CompanionConfigError as exc:
        _report(exc)
        raise typer.Exit(exc.exit_code) from None


@servers_app.command("add")
def servers_add(
    name: str,
    url: str,
    api_key: str | None = typer.Option(None, "--api-key", help="API key for this server."),
    api_key_stdin: bool = typer.Option(
        False,
        "--api-key-stdin",
        help="Read the API key from stdin, so it stays out of the shell history.",
    ),
    watchdog_url: str | None = typer.Option(
        None, "--watchdog-url", help="Override the derived watchdog URL (default: port 1235)."
    ),
    timeout: float | None = typer.Option(None, "--timeout", help="Request timeout in seconds."),
    use: bool = typer.Option(False, "--use", help="Also make this the default server."),
    json_out: bool = JSON_OPTION,
) -> None:
    """Add or update a local server profile."""
    if api_key_stdin:
        if api_key:
            STATE.err.print("error: use --api-key or --api-key-stdin, not both")
            raise typer.Exit(EXIT_USAGE)
        api_key = sys.stdin.readline().strip()
        if not api_key:
            STATE.err.print("error: --api-key-stdin was given but stdin held no key")
            raise typer.Exit(EXIT_USAGE)
    cfg = _load_local()
    try:
        profile = ServerProfile(
            name=name,
            url=url,
            api_key=api_key,
            watchdog_url=watchdog_url,
            **({"timeout_s": timeout} if timeout is not None else {}),
        )
    except CompanionConfigError as exc:
        _report(exc)
        raise typer.Exit(exc.exit_code) from None
    except Exception as exc:
        STATE.err.print(f"error: {exc}")
        raise typer.Exit(EXIT_USAGE) from None

    cfg.servers[name] = profile
    if use or cfg.default is None:
        cfg.default = name
    path = save_companion_config(cfg)
    if want_json(json_out):
        emit({"saved": profile.describe(), "default": cfg.default, "config_path": str(path)})
        return
    STATE.console.print(f"saved server '{name}' -> {profile.url} (default={cfg.default}) in {path}")


@servers_app.command("remove")
def servers_remove(name: str, json_out: bool = JSON_OPTION) -> None:
    """Remove a local server profile."""
    cfg = _load_local()
    if name not in cfg.servers:
        STATE.err.print(
            f"error: unknown server {name!r}. Known: {', '.join(sorted(cfg.servers)) or '(none)'}"
        )
        raise typer.Exit(EXIT_USAGE)
    del cfg.servers[name]
    if cfg.default == name:
        cfg.default = next(iter(sorted(cfg.servers)), None)
    path = save_companion_config(cfg)
    if want_json(json_out):
        emit({"removed": name, "default": cfg.default, "config_path": str(path)})
        return
    STATE.console.print(f"removed '{name}' (default={cfg.default})")


@servers_app.command("use")
def servers_use(name: str, json_out: bool = JSON_OPTION) -> None:
    """Set the default server profile."""
    cfg = _load_local()
    if name not in cfg.servers:
        STATE.err.print(
            f"error: unknown server {name!r}. Known: {', '.join(sorted(cfg.servers)) or '(none)'}"
        )
        raise typer.Exit(EXIT_USAGE)
    cfg.default = name
    save_companion_config(cfg)
    if want_json(json_out):
        emit({"default": name})
        return
    STATE.console.print(f"default server is now '{name}'")


@app.command("config-local")
def config_local(
    action: str = typer.Argument(..., help="'set' or 'path'."),
    pairs: list[str] = typer.Argument(None, help="key=value, e.g. servers.rig.api_key=sf-..."),
    json_out: bool = JSON_OPTION,
) -> None:
    """Edit the LOCAL companion config (as opposed to 'sfctl config', the server's)."""
    from studioforge_companion.config import set_value

    if action == "path":
        path = str(config_path())
        if want_json(json_out):
            emit({"config_path": path})
        else:
            typer.echo(path)
        return
    if action != "set":
        STATE.err.print("error: action must be 'set' or 'path'")
        raise typer.Exit(EXIT_USAGE)
    try:
        items = _split_pairs(pairs or [])
        for key, value in items:
            set_value(key, value)
    except CompanionConfigError as exc:
        _report(exc)
        raise typer.Exit(exc.exit_code) from None
    if want_json(json_out):
        emit({"updated": [key for key, _ in items], "config_path": str(config_path())})
        return
    STATE.console.print(f"updated {', '.join(key for key, _ in items)} in {config_path()}")


# ---------------------------------------------------------------------------
# engines (several llama.cpp builds side by side, D98)
# ---------------------------------------------------------------------------

engine_app = typer.Typer(
    help="The llama.cpp engines on the server: install several, and choose which model uses which.",
    no_args_is_help=True,
)
engine_rules_app = typer.Typer(
    help="Rules that give every matching model an engine.", no_args_is_help=True
)
app.add_typer(engine_app, name="engine")
engine_app.add_typer(engine_rules_app, name="rules")

_ENGINE_POLL_S = 1.0


def _engine_uses(used_by: Any) -> str:
    """``{"pinned": [...], "rules": [...], ...}`` as ``2 pinned, 1 rule``."""
    used = used_by if isinstance(used_by, dict) else {}
    counts = [
        (len(used.get("running") or []), "running"),
        (len(used.get("pinned") or []), "pinned"),
        (len(used.get("rules") or []), "rule" if len(used.get("rules") or []) == 1 else "rules"),
        (len(used.get("automatic") or []), "automatic"),
    ]
    return ", ".join(f"{count} {word}" for count, word in counts if count)


def _engine_table(*columns: str, title: str | None = None) -> Table:
    """Light rules and tight padding: seven columns have to fit an ordinary terminal."""
    table = Table(
        title=title, header_style="bold", box=box.SIMPLE_HEAD, pad_edge=False, padding=(0, 1, 0, 0)
    )
    for column in columns:
        # A tag or an id is there to be copied into the next command: never broken in two.
        table.add_column(column, overflow="fold", no_wrap=column in ("", "Engine", "Rule"))
    return table


def _engine_name(row: dict[str, Any]) -> str:
    """The display name without the tag that stands beside it (``llama.cpp b13400``)."""
    name, tag = str(row.get("name") or "-"), str(row.get("tag") or "")
    return name.removesuffix(f" {tag}") if name != tag else "-"


def _print_health(health: Any) -> None:
    checks = (health or {}).get("checks") or []
    if checks:
        table = _engine_table("Check", "Result", "Found")
        for entry in checks:
            table.add_row(
                str(entry.get("check")), str(entry.get("state")), str(entry.get("text") or "-")
            )
        STATE.console.print(table)
    STATE.console.print(
        f"health: {(health or {}).get('state') or 'unknown'}"
        f" ({(health or {}).get('summary') or 'not checked yet'})"
    )


async def _with_engine_progress(
    client: StudioForgeClient, call: Awaitable[Any], *, quiet: bool
) -> Any:
    """Await a long install, drawing the server's ``install_progress`` while it runs.

    The server keeps one such snapshot, the latest install's, so whatever was in
    it before this call started is remembered and not shown as this one's. A poll
    that fails is skipped: the call itself is what decides the outcome.
    """
    if quiet:
        return await call
    before: Any = None
    with contextlib.suppress(CompanionError):
        before = ((await client.engine()).get("install_progress") or {}).get("updated_at")
    task = asyncio.ensure_future(call)
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TextColumn("{task.percentage:>3.0f}%"),
        console=STATE.err,
        transient=True,
    ) as progress:
        row = progress.add_task("starting", total=1.0)
        while not task.done():
            await asyncio.wait({task}, timeout=_ENGINE_POLL_S)
            if task.done():
                break
            with contextlib.suppress(CompanionError):
                seen = (await client.engine()).get("install_progress") or {}
                if seen and seen.get("updated_at") != before and not seen.get("done"):
                    progress.update(
                        row,
                        description=f"{seen.get('tag')}: {seen.get('phase')}",
                        completed=float(seen.get("fraction") or 0.0),
                    )
    return await task


def _print_new_default(result: dict[str, Any]) -> None:
    console = STATE.console
    previous = result.get("previous")
    console.print(
        f"default engine: {result.get('tag')}" + (f" (was {previous})" if previous else "")
    )
    for entry in result.get("offenders") or []:
        STATE.err.print(
            f"warning: {entry.get('model_id')}: its extra flags do not fit this engine: "
            f"{'; '.join(str(e) for e in entry.get('errors') or [])}"
        )
    console.print("Loaded models stay on the engine they started with until they are reloaded.")


@engine_app.command("list")
def engine_list(json_out: bool = JSON_OPTION) -> None:
    """Every installed engine; * marks the default."""

    async def work(client: StudioForgeClient) -> Any:
        return await client.engines()

    payload = with_client(work)
    if want_json(json_out):
        emit(payload)
        return
    rows = payload.get("engines") or []
    console = STATE.console
    if not rows:
        console.print("no engine is installed; see: sfctl engine releases")
        return
    table = _engine_table("", "Engine", "Name", "Version", "Source", "Backend", "Health", "Used by")
    for row in rows:
        table.add_row(
            "*" if row.get("is_default") else "",
            str(row.get("tag")),
            _engine_name(row),
            str(row.get("version") or "-"),
            str(row.get("source") or "-"),
            str(row.get("backend") or "-"),
            str((row.get("health") or {}).get("state") or "unknown"),
            _engine_uses(row.get("used_by")) or ("the default" if row.get("is_default") else "-"),
        )
    console.print(table)
    for row in rows:
        health = row.get("health") or {}
        if health.get("state") in ("warning", "failed"):
            console.print(f"{row.get('tag')}: {health['state']}: {health.get('summary')}")
    if payload.get("previous_default"):
        console.print(f"previous default: {payload['previous_default']} (sfctl engine rollback)")
    if payload.get("rules"):
        console.print(f"{len(payload['rules'])} rule(s): sfctl engine rules list")


@engine_app.command("show")
def engine_show(tag: str, json_out: bool = JSON_OPTION) -> None:
    """One engine in full: where it came from, its health, what it can do, who uses it."""

    async def work(client: StudioForgeClient) -> Any:
        return await client.engine_detail(tag)

    row = with_client(work)
    if want_json(json_out):
        emit(row)
        return
    abilities = row.get("capabilities") or {}
    facts = _engine_table("Field", "Value", title=str(row.get("tag")))
    for label, value in (
        ("default", "yes" if row.get("is_default") else "no"),
        ("name", row.get("name")),
        ("version", row.get("version")),
        ("reports itself as", row.get("version_string")),
        ("source", row.get("source")),
        ("from", row.get("origin")),
        ("backend", row.get("backend")),
        ("variant", row.get("variant")),
        ("checksum", _engine_checksum(row)),
        ("size", f"{fmt_bytes(row.get('size_bytes'))} in {len(row.get('files') or {})} file(s)"),
        ("speculative decoding", ", ".join(abilities.get("spec_types") or [])),
        ("split modes", ", ".join(abilities.get("split_modes") or [])),
        ("notes", row.get("notes")),
    ):
        if value:
            facts.add_row(label, str(value))
    used = row.get("used_by") or {}
    for key, label in (
        ("running", "running now"),
        ("pinned", "pinned by"),
        ("rules", "rules"),
        ("automatic", "chosen automatically by"),
    ):
        if used.get(key):
            facts.add_row(label, "\n".join(str(item) for item in used[key]))
    STATE.console.print(facts)
    for warning in row.get("warnings") or []:
        STATE.console.print(f"warning: {warning}")
    _print_health(row.get("health"))


def _engine_checksum(row: dict[str, Any]) -> str:
    if row.get("verified"):
        return f"verified ({row.get('verified_by') or 'published checksum'})"
    if row.get("verified") is False:
        return "not verified: nothing was published or given to compare with"
    return "not recorded"


@engine_app.command("releases")
def engine_releases_list(
    limit: int = typer.Option(20, "--limit", min=1, help="How many to list."),
    json_out: bool = JSON_OPTION,
) -> None:
    """The official llama.cpp builds this server could install, newest first."""

    async def work(client: StudioForgeClient) -> Any:
        listing = await client.engine_releases(limit)
        try:
            installed = [str(r.get("tag")) for r in (await client.engines()).get("engines") or []]
        except CompanionError:
            installed = []
        return {"releases": _release_tags(listing), "installed": installed}

    result = with_client(work)
    if want_json(json_out):
        emit(result)
        return
    if not result["releases"]:
        STATE.console.print("no release has a build for this server's system and GPU backend")
        return
    for tag in result["releases"]:
        STATE.console.print(f"{tag}{'  installed' if tag in result['installed'] else ''}")
    STATE.console.print("install one beside the others: sfctl engine install <tag>")


@engine_app.command("install")
def engine_install(
    tag: str,
    default: bool = typer.Option(False, "--default", help="Also make it the default engine."),
    force: bool = typer.Option(False, "--force", help="Download it again if it is installed."),
    json_out: bool = JSON_OPTION,
) -> None:
    """Install an official llama.cpp build beside the others. The default does not change."""
    use_json = want_json(json_out)

    async def work(client: StudioForgeClient) -> Any:
        info = await _with_engine_progress(
            client, client.engine_install(tag, force=force), quiet=use_json
        )
        if not default:
            return {"installed": info}
        return {"installed": info, "default": await client.engine_default(tag)}

    result = with_client(work)
    if use_json:
        emit(result)
        return
    STATE.console.print(f"installed {tag}")
    if default:
        _print_new_default(result["default"])
        return
    STATE.console.print(
        f"use it for one model: sfctl engine pin <model> {tag}\n"
        f"or for all of them:   sfctl engine default {tag}"
    )


def _engine_name_from(github: str | None, url: str | None, path: str | None) -> str:
    """A display name when none is given: the fork's owner, or the archive or folder name."""
    if github:
        return github.split("/", 1)[0]
    text = (url or "").split("?", 1)[0] or str(path or "")
    parts = [part for part in re.split(r"[\\/]+", text) if part]
    last = parts[-1] if parts else ""
    if last.lower() in ("llama-server", "llama-server.exe") and len(parts) > 1:
        last = parts[-2]  # the program itself: its folder says more
    return re.sub(r"(\.tar)?\.(zip|gz|tgz|xz)$", "", last, flags=re.IGNORECASE)


@engine_app.command("add")
def engine_add(
    github: str | None = typer.Option(None, "--github", help="A fork's repository: owner/name."),
    release: str | None = typer.Option(None, "--release", help="With --github: the release tag."),
    asset: str | None = typer.Option(
        None, "--asset", help="With --github: which archive, when the release has several."
    ),
    url: str | None = typer.Option(None, "--url", help="An https archive; needs --sha256."),
    sha256: str | None = typer.Option(
        None, "--sha256", help="The archive's checksum. Required with --url."
    ),
    path: str | None = typer.Option(
        None, "--path", help="On the server's disk: llama-server, its folder, or an archive."
    ),
    name: str | None = typer.Option(
        None, "--name", help="What to call it. Default: the fork's owner, or the file name."
    ),
    version: str = typer.Option("", "--version", help="Default: the release tag, or today."),
    notes: str = typer.Option("", "--notes", help="Why it is here."),
    json_out: bool = JSON_OPTION,
) -> None:
    """Add an engine that is not an official release: a fork, an archive, or your own build.

    It is a program the server will run, so by default this only works on the
    server's own machine. It is copied, checked and kept beside the others; it
    never becomes the default and no model uses it until you say so.

    \b
      sfctl engine add --github owner/llama.cpp --release v1.2
      sfctl engine add --url https://example.com/build.zip --sha256 <hex>
      sfctl engine add --path /opt/llama.cpp/build/bin --name mine
    """
    if sum(1 for value in (github, url, path) if value) != 1:
        raise typer.BadParameter("give exactly one of --github, --url and --path")
    if github and not release:
        raise typer.BadParameter("--github needs --release, the tag of the release to install")
    if (release or asset) and not github:
        raise typer.BadParameter("--release and --asset go with --github")
    if url and not sha256:
        raise typer.BadParameter("--url needs --sha256: an unknown archive is never run")
    body: dict[str, Any] = {
        "source": "github" if github else "url" if url else "local",
        "name": name or _engine_name_from(github, url, path),
        "version": version,
        "notes": notes,
    }
    for key, value in (
        ("repo", github),
        ("release", release),
        ("asset", asset),
        ("url", url),
        ("sha256", sha256),
        ("path", path),
    ):
        if value:
            body[key] = value
    use_json = want_json(json_out)

    async def work(client: StudioForgeClient) -> Any:
        return await _with_engine_progress(client, client.engine_add(body), quiet=use_json)

    row = with_client(work)
    if use_json:
        emit(row)
        return
    STATE.console.print(f"added {row.get('tag')} ({row.get('name')} {row.get('version')})")
    for warning in row.get("warnings") or []:
        STATE.console.print(f"warning: {warning}")
    _print_health(row.get("health"))
    STATE.console.print(f"use it for a model: sfctl engine pin <model> {row.get('tag')}")


@engine_app.command("edit")
def engine_edit(
    tag: str,
    name: str | None = typer.Option(None, "--name", help="The new display name."),
    notes: str | None = typer.Option(None, "--notes", help='The new note; "" clears it.'),
    json_out: bool = JSON_OPTION,
) -> None:
    """Rename an engine or write a note on it. Its tag stays the same."""
    changes = {k: v for k, v in (("name", name), ("notes", notes)) if v is not None}
    if not changes:
        raise typer.BadParameter("give --name, --notes or both")

    async def work(client: StudioForgeClient) -> Any:
        return await client.engine_describe(tag, changes)

    row = with_client(work)
    if want_json(json_out):
        emit(row)
        return
    STATE.console.print(f"{row.get('tag')}: {row.get('name')}")
    if row.get("notes"):
        STATE.console.print(str(row["notes"]))


@engine_app.command("default")
def engine_default(tag: str, json_out: bool = JSON_OPTION) -> None:
    """Make an installed engine the default: every model without a pin or rule uses it."""

    async def work(client: StudioForgeClient) -> Any:
        return await client.engine_default(tag)

    result = with_client(work)
    if want_json(json_out):
        emit(result)
        return
    _print_new_default(result)


@engine_app.command("rollback")
def engine_rollback(json_out: bool = JSON_OPTION) -> None:
    """Go back to the previous default engine. Doing it twice returns to this one."""

    async def work(client: StudioForgeClient) -> Any:
        return await client.engine_rollback()

    result = with_client(work)
    if want_json(json_out):
        emit(result)
        return
    _print_new_default(result)


@engine_app.command("check")
def engine_check(
    tag: str,
    load_test: bool = typer.Option(
        False, "--load-test", help="Also load a small model on a GPU for a few seconds."
    ),
    json_out: bool = JSON_OPTION,
) -> None:
    """Is an engine intact, and does it run here? Exits 1 when it failed a check."""
    use_json = want_json(json_out)

    async def work(client: StudioForgeClient) -> Any:
        if use_json:
            return await client.engine_check(tag, load_test=load_test)
        with STATE.console.status(f"checking {tag}...", spinner="dots"):
            return await client.engine_check(tag, load_test=load_test)

    result = with_client(work)
    if use_json:
        emit(result)
    else:
        _print_health(result.get("health"))
    if (result.get("health") or {}).get("state") == "failed":
        raise typer.Exit(1)


@engine_app.command("remove")
def engine_remove(
    tag: str,
    yes: bool = typer.Option(False, "--yes", help="Skip the confirmation prompt."),
    json_out: bool = JSON_OPTION,
) -> None:
    """Delete an installed engine. Refused while it is the default or anything uses it."""
    _confirm(f"delete engine '{tag}' from the server?", yes=yes)

    async def work(client: StudioForgeClient) -> Any:
        return await client.engine_remove(tag)

    result = with_client(work)
    if want_json(json_out):
        emit(result)
        return
    STATE.console.print(f"removed {tag}, {fmt_bytes(result.get('freed_bytes'))} freed")
    if result.get("leftovers"):
        STATE.err.print(
            f"some of its files are in use and stayed in the folder {result['leftovers']} "
            "beside the other engines; delete that folder later"
        )


@engine_app.command("prune")
def engine_prune(
    keep: int | None = typer.Option(
        None, "--keep", min=1, help="Newest official builds to keep. Default: engine.keep_versions."
    ),
    dry_run: bool = typer.Option(False, "--dry-run", help="Only show what would go."),
    yes: bool = typer.Option(False, "--yes", help="Skip the confirmation prompt."),
    json_out: bool = JSON_OPTION,
) -> None:
    """Free disk space: remove old official engines nothing uses.

    The default, the one before it, custom engines and everything a model, a
    rule or a running server uses always stay. Shows the list and asks first.
    """
    use_json = want_json(json_out)

    async def ask(client: StudioForgeClient) -> Any:
        return await client.engine_prune(keep, dry_run=True)

    plan = with_client(ask)
    doomed = plan.get("removed") or []
    if not use_json:
        for row in doomed:
            STATE.console.print(f"  {row.get('tag')}  {fmt_bytes(row.get('size_bytes'))}")
        for row in plan.get("kept") or []:
            STATE.console.print(f"  {row.get('tag')}  stays: {row.get('why')}")
        STATE.console.print(
            f"{len(doomed)} engine(s) to remove, {fmt_bytes(plan.get('freed_bytes') or 0)}"
            if doomed
            else "nothing to remove"
        )
    if dry_run or not doomed:
        if use_json:
            emit(plan)
        return
    _confirm(f"remove {len(doomed)} old engine(s) from the server?", yes=yes)

    async def work(client: StudioForgeClient) -> Any:
        return await client.engine_prune(keep, dry_run=False)

    result = with_client(work)
    failed = result.get("failed") or []
    if use_json:
        emit(result)
    else:
        STATE.console.print(
            f"removed {len(result.get('removed') or [])} engine(s), "
            f"{fmt_bytes(result.get('freed_bytes') or 0)} freed"
        )
        for row in failed:
            STATE.err.print(f"not removed: {row.get('tag')}: {row.get('why')}")
    if failed:
        raise typer.Exit(1)


@engine_rules_app.command("list")
def engine_rules_list(json_out: bool = JSON_OPTION) -> None:
    """The rules, in the order they are tried. A model's own pin comes before all of them."""

    async def work(client: StudioForgeClient) -> Any:
        return await client.engine_rules()

    payload = with_client(work)
    if want_json(json_out):
        emit(payload)
        return
    rules = payload.get("rules") or []
    if not rules:
        STATE.console.print("no rules: models use the default engine unless they are pinned")
        return
    table = _engine_table("Rule", "Architecture", "Model name", "Engine", "Note")
    for rule in rules:
        table.add_row(
            str(rule.get("id")),
            str(rule.get("architecture") or "any"),
            str(rule.get("model") or "any"),
            str(rule.get("engine_tag"))
            + ("" if rule.get("engine_installed") else " (not installed: rule is skipped)"),
            str(rule.get("note") or "-"),
        )
    STATE.console.print(table)


@engine_rules_app.command("add")
def engine_rules_add(
    tag: str = typer.Argument(..., help="The engine those models should use."),
    architecture: str = typer.Option("", "--arch", help="Exact GGUF architecture, e.g. qwen3."),
    model: str = typer.Option("", "--model", help="Model id pattern, e.g. 'publisher/Name-*'."),
    note: str = typer.Option("", "--note", help="Why."),
    json_out: bool = JSON_OPTION,
) -> None:
    """Give every model of an architecture, or whose id fits a pattern, an engine."""
    if not architecture and not model:
        raise typer.BadParameter("give --arch, --model or both")

    async def work(client: StudioForgeClient) -> Any:
        return await client.engine_rule_add(
            {"engine_tag": tag, "architecture": architecture, "model": model, "note": note}
        )

    rule = with_client(work)
    if want_json(json_out):
        emit(rule)
        return
    affects = rule.get("affects") or []
    STATE.console.print(f"rule {rule.get('id')} added; {len(affects)} model(s) match now")
    for model_id in affects:
        STATE.console.print(f"  {model_id}")
    if affects:
        STATE.console.print("They use it from their next load.")
    cannot_load = rule.get("cannot_load") or []
    if cannot_load:
        STATE.err.print(
            f"warning: {tag} does not include the architecture of {', '.join(cannot_load)}: with "
            f"this rule they will not load. Undo: sfctl engine rules remove {rule.get('id')}"
        )


@engine_rules_app.command("remove")
def engine_rules_remove(rule_id: str, json_out: bool = JSON_OPTION) -> None:
    """Remove a rule; its models use the default engine from their next load."""

    async def work(client: StudioForgeClient) -> Any:
        return await client.engine_rule_remove(rule_id)

    result = with_client(work)
    if want_json(json_out):
        emit(result)
        return
    STATE.console.print(f"removed rule {rule_id}")


def _print_model_engine(payload: dict[str, Any]) -> None:
    """Which engine, why, and what is left to do."""
    console = STATE.console
    choice = payload.get("choice") or {}
    console.print(
        f"{payload.get('model_id')} uses {choice.get('engine_tag') or 'no engine'}: "
        f"{choice.get('reason') or 'no reason given'}"
    )
    if payload.get("reload_needed"):
        console.print(
            f"it is running on {payload.get('running')} now; reload it to apply: "
            f"sfctl models load {payload.get('model_id')} --force"
        )
    suggestion = payload.get("suggestion") or {}
    if suggestion.get("text"):
        console.print(f"this engine cannot load it. {suggestion['text']}")


@engine_app.command("for")
def engine_for(model: str, json_out: bool = JSON_OPTION) -> None:
    """Which engine a model uses, why, and which others could load it."""

    async def work(client: StudioForgeClient) -> Any:
        return await client.model_engine(model)

    payload = with_client(work)
    if want_json(json_out):
        emit(payload)
        return
    _print_model_engine(payload)
    chosen = (payload.get("choice") or {}).get("engine_tag")
    architecture = payload.get("architecture") or "this architecture"
    table = _engine_table("", "Engine", "Name", "Health", f"Includes {architecture}")
    for row in payload.get("engines") or []:
        includes = row.get("includes_architecture")
        table.add_row(
            ">" if row.get("tag") == chosen else "",
            str(row.get("tag")) + (" (default)" if row.get("is_default") else ""),
            _engine_name(row),
            str(row.get("health") or "unknown"),
            "cannot tell" if includes is None else "yes" if includes else "no",
        )
    STATE.console.print(table)


@engine_app.command("pin")
def engine_pin(model: str, tag: str, json_out: bool = JSON_OPTION) -> None:
    """Make one model use one engine, whatever the default is."""
    _set_model_engine(model, tag, json_out)


@engine_app.command("unpin")
def engine_unpin(model: str, json_out: bool = JSON_OPTION) -> None:
    """Let a model use the default engine (or a rule's) again."""
    _set_model_engine(model, None, json_out)


def _set_model_engine(model: str, tag: str | None, json_out: bool) -> None:
    async def work(client: StudioForgeClient) -> Any:
        return await client.pin_model_engine(model, tag)

    payload = with_client(work)
    if want_json(json_out):
        emit(payload)
        return
    _print_model_engine(payload)


if __name__ != "__main__":
    # Last, because it builds on everything above.
    from studioforge_companion.keys_cli import keys_app

    app.add_typer(keys_app, name="keys")


# At the end: the module uses this one's helpers, adds its commands to `app`, and `status` uses it.
from studioforge_companion import broker  # noqa: E402


def main() -> None:
    # Redirected on Windows, stdout takes the ANSI code page only: a model with a name
    # outside it must not end `sfctl models > models.txt` in a traceback.
    with contextlib.suppress(Exception):
        sys.stdout.reconfigure(errors="backslashreplace")  # type: ignore[union-attr]
    app()


if __name__ == "__main__":
    from studioforge_companion.cli import main as _main  # the importable module, commands and all

    _main()

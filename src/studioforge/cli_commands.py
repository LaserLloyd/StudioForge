"""The ``studioforge`` command line, ``lms``-style: the commands people reach for.

``setup``, ``ls``, ``ps``, ``load``, ``unload``, ``get``, ``server``, ``log``,
``keys``, ``secrets``, ``users``, ``update``, ``doctor``, ``audit``, ``support-bundle``,
``migrate``.

Commands that act on the running service (``ls``, ``ps``, ``load``, ``unload``,
``get``, ``update``, ``log stream``, ``server stop``) are thin clients of the
local HTTP API (:class:`studioforge.cli_client.LocalClient`), so they work against
the live process. Commands that are about *who may log in* (``keys``, ``users``)
and the offline ones (``doctor``, ``audit``, ``support-bundle``, ``migrate``) work straight on
the data directory, so they work with the server stopped -- which is exactly when
you need ``keys create`` to fix a ``refusing to start`` message.

Registered onto the main app by :func:`register`; kept in its own module so
``__main__`` stays the process entry point and these stay testable.
"""

from __future__ import annotations

import contextlib
import hmac
import json
import os
import re
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import typer

from studioforge.authkeys import iso_time, key_warnings
from studioforge.cli_client import CliError, LocalClient
from studioforge.errors import BadRequestError

CONFIG_OPTION = typer.Option(None, "--config", "-c", help="Path to config.yaml")
JSON_OPTION = typer.Option(False, "--json", help="Print machine-readable JSON.")

keys_app = typer.Typer(help="API keys: named, scoped, revocable.", no_args_is_help=True)
secrets_app = typer.Typer(
    help="The secrets the server itself holds: list, set, test, remove.", no_args_is_help=True
)
users_app = typer.Typer(help="Owner accounts for the control panel.", no_args_is_help=True)
server_app = typer.Typer(help="Start, stop and inspect the local server.", no_args_is_help=True)
log_app = typer.Typer(help="Server logs.", no_args_is_help=True)
update_app = typer.Typer(help="Check for, install and roll back updates.", no_args_is_help=True)
backup_app = typer.Typer(
    help="Back up and restore settings. Secrets are never in the zip.", no_args_is_help=True
)


# ---------------------------------------------------------------------------
# shared plumbing
# ---------------------------------------------------------------------------


def locate_install(config_path: Path | None) -> Any:
    """Decide which install an account-managing command acts on (D81).

    A foreign install -- a launcher for a different Python environment, or a data
    directory owned by another user -- is never adopted silently: when that is all
    there is, say where it is and stop, so the command is never run against the wrong
    database (or quietly against an empty one).
    """
    from studioforge.install_locator import locate

    located = locate(config_path)
    if located.config_path is None and located.foreign:
        typer.echo(
            "error: StudioForge is installed here, but not as this command's own install:", err=True
        )
        for item in located.foreign:
            typer.echo(f"  {item.describe()}", err=True)
        typer.echo(
            "  fix: pass --config <data dir>/config.yaml (or set SF_DATA_DIR) to say which "
            "install to act on.",
            err=True,
        )
        raise typer.Exit(2)
    return located


def _config(config_path: Path | None, *, announce: bool = False) -> Any:
    """Load the config of the install this command is about.

    ``announce`` marks the commands that manage credentials or open the database
    directly (``users``, ``keys``, ``doctor``, ``migrate``, ``support-bundle``). Those
    find the installed data directory (:func:`studioforge.install_locator.locate`) when
    no ``--config`` / ``SF_CONFIG`` / ``SF_DATA_DIR`` is given -- so a plain
    ``studioforge users passwd`` acts on the live install and not on an empty
    ``<checkout>/data`` (D81) -- and print, on stderr so ``--json`` stays clean, which
    data directory and database they are about to act on. Every other command (``server``,
    ``setup``, the model commands) resolves the directory exactly as before.
    """
    from studioforge.__main__ import _load

    if not announce:
        return _load(config_path)
    from studioforge.install_locator import describe

    located = locate_install(config_path)
    config = _load(located.config_path)
    typer.echo(describe(config.data_dir, config.db_path, located.source), err=True)
    return config


def _emit(data: Any) -> None:
    typer.echo(json.dumps(data, indent=2, default=str))


def _fail(exc: CliError) -> typer.Exit:
    typer.echo(f"error: {exc.message}", err=True)
    if exc.fix:
        typer.echo(f"  fix: {exc.fix}", err=True)
    return typer.Exit(1)


def _run[R](config_path: Path | None, work: Callable[[LocalClient, Any], R]) -> R:
    """Run ``work(client, config)`` against the local server, turning errors into one line."""
    config = _config(config_path)
    try:
        with LocalClient(config) as client:
            return work(client, config)
    except CliError as exc:
        raise _fail(exc) from exc


def _gib(value: Any) -> str:
    try:
        return f"{float(value) / 1024**3:.1f} GiB"
    except (TypeError, ValueError):
        return "-"


def _table(rows: list[list[str]], headers: list[str]) -> str:
    widths = [len(h) for h in headers]
    for row in rows:
        widths = [max(w, len(cell)) for w, cell in zip(widths, row, strict=True)]
    line = "  ".join(h.ljust(w) for h, w in zip(headers, widths, strict=True))
    out = [line, "  ".join("-" * w for w in widths)]
    out += ["  ".join(c.ljust(w) for c, w in zip(row, widths, strict=True)) for row in rows]
    return "\n".join(out)


def _read_password(
    *, password_env: str | None, from_stdin: bool, prompt: str, confirm: bool = True
) -> str:
    if password_env:
        value = os.environ.get(password_env, "")
        if not value:
            raise CliError(f"The environment variable {password_env} is empty or not set.")
        return value
    if from_stdin:
        return sys.stdin.readline().rstrip("\r\n")
    return str(typer.prompt(prompt, hide_input=True, confirmation_prompt=confirm))


# ---------------------------------------------------------------------------
# models: ls / ps / load / unload / get
# ---------------------------------------------------------------------------


def ls_cmd(
    loaded: bool = typer.Option(False, "--loaded", help="Only models that are loaded now."),
    json_out: bool = JSON_OPTION,
    config_path: Path | None = CONFIG_OPTION,
) -> None:
    """List the models in the library."""

    def work(client: LocalClient, _config: Any) -> Any:
        payload = client.get("/api/models")
        return payload.get("models", payload) if isinstance(payload, dict) else payload

    models = [m for m in _run(config_path, work) if not (loaded and not m.get("loaded"))]
    if json_out:
        _emit(models)
        return
    if not models:
        typer.echo("No models yet. Download one with `studioforge get <owner/repo>`.")
        return
    rows = [
        [
            str(m.get("id")),
            _gib(m.get("size_bytes")),
            str(m.get("quant") or "-"),
            str(m.get("architecture") or "-"),
            str(m.get("state") or ("loaded" if m.get("loaded") else "-")),
        ]
        for m in models
    ]
    typer.echo(_table(rows, ["MODEL", "SIZE", "QUANT", "ARCH", "STATE"]))


def ps_cmd(
    json_out: bool = JSON_OPTION,
    config_path: Path | None = CONFIG_OPTION,
) -> None:
    """Show the models loaded right now, where, and what they are doing."""
    status = _run(config_path, lambda client, _c: client.get("/api/status"))
    loaded = status.get("loaded", [])
    if json_out:
        _emit(loaded)
        return
    if not loaded:
        typer.echo("Nothing is loaded.")
        return
    rows = []
    for row in loaded:
        plan = row.get("plan") or {}
        rows.append(
            [
                str(row.get("model_id")),
                str(row.get("state")),
                ",".join(str(d) for d in plan.get("devices", [])) or "-",
                str(plan.get("ctx_size") or "-"),
                str(row.get("ttl_s") if row.get("ttl_s") is not None else "-"),
                str(row.get("active_requests", 0)),
            ]
        )
    typer.echo(_table(rows, ["MODEL", "STATE", "GPUS", "CONTEXT", "TTL(s)", "BUSY"]))


def load_cmd(
    key: str = typer.Argument(..., help="Model id (see `studioforge ls`)."),
    ttl: int | None = typer.Option(None, "--ttl", min=1, help="Idle seconds before it unloads."),
    context_length: int | None = typer.Option(
        None, "--context-length", "--ctx", min=1, help="Context window per conversation."
    ),
    gpu: str | None = typer.Option(None, "--gpu", help="GPU indices to use, e.g. 0 or 0,1."),
    preset: str | None = typer.Option(
        None, "--preset", help="Placement mode for the recommended load (see `GET /api/catalog`)."
    ),
    json_out: bool = JSON_OPTION,
    config_path: Path | None = CONFIG_OPTION,
) -> None:
    """Load a model. Without options the server picks the context and the cards."""
    devices = None
    if gpu is not None:
        try:
            devices = [int(part) for part in gpu.split(",") if part.strip() != ""]
        except ValueError as exc:
            raise typer.BadParameter("--gpu takes GPU indices like 0 or 0,1") from exc

    def work(client: LocalClient, config: Any) -> Any:
        if preset is not None:
            body: dict[str, Any] = {
                "ctx_size": context_length or int(config.models.default_ctx),
                "prefer_mode": preset,
            }
            if devices:
                body["allowed_devices"] = devices
            result = client.post(f"/api/models/{key}/load-recommended", body)
        elif devices:
            body = {"devices": devices}
            if context_length:
                body["ctx_size"] = context_length
            result = client.post(f"/api/models/{key}/load", body)
        else:
            body = {"model": key}
            if context_length:
                body["context_length"] = context_length
            if ttl:
                body["ttl"] = ttl
            return client.post("/api/v1/models/load", body)
        if ttl:
            # The per-request idle timeout only exists on the LM Studio native route;
            # the model is already resident, so this just records it.
            client.post("/api/v1/models/load", {"model": key, "ttl": ttl})
        return result

    result = _run(config_path, work)
    if json_out:
        _emit(result)
        return
    ctx = (
        (result.get("context_length") or result.get("ctx_size"))
        if isinstance(result, dict)
        else None
    )
    typer.echo(f"Loaded {key}" + (f" (context {ctx})" if ctx else "") + ".")
    for warning in (result.get("warnings") or []) if isinstance(result, dict) else []:
        typer.echo(f"warning: {warning}", err=True)


def unload_cmd(
    key: str | None = typer.Argument(None, help="Model id; omit with --all."),
    all_models: bool = typer.Option(False, "--all", help="Unload every loaded model."),
    json_out: bool = JSON_OPTION,
    config_path: Path | None = CONFIG_OPTION,
) -> None:
    """Unload a model (or every model with --all) and free its VRAM."""
    if bool(key) == all_models:
        raise typer.BadParameter("give a model id, or --all (not both, not neither)")

    def work(client: LocalClient, _config: Any) -> Any:
        if all_models:
            return client.post("/api/models/unload-all", {})
        return client.post("/api/v1/models/unload", {"model": key})

    result = _run(config_path, work)
    if json_out:
        _emit(result)
        return
    typer.echo("Unloaded every model." if all_models else f"Unloaded {key}.")


def get_cmd(
    repo: str = typer.Argument(..., help="Hugging Face repo, e.g. unsloth/Qwen3-8B-GGUF."),
    quant: str | None = typer.Option(
        None, "--quant", "-q", help="Quantization (default: best fit)."
    ),
    file: str | None = typer.Option(
        None,
        "--file",
        help="Pick the option containing this repo file (its path in the repo, or the "
        "basename when only one option has it).",
    ),
    group_id: str | None = typer.Option(
        None, "--group-id", help="Pick the option with exactly this group_id."
    ),
    revision: str | None = typer.Option(
        None,
        "--revision",
        help="Fetch every file from this commit (a full 40-character sha, or 'main').",
    ),
    no_wait: bool = typer.Option(False, "--no-wait", help="Queue it and return."),
    json_out: bool = JSON_OPTION,
    config_path: Path | None = CONFIG_OPTION,
) -> None:
    """Download a model from Hugging Face (resumable; the quant is picked to fit).

    --quant, --file and --group-id are exclusive. A quant two download options
    share is refused by the server (ambiguous_quant), listing them; pick one
    with --file or --group-id.
    """
    selectors = {"quant": quant, "file": file, "group_id": group_id}
    named = [f"--{key.replace('_', '-')}" for key, value in selectors.items() if value]
    if len(named) > 1:
        raise typer.BadParameter(f"{' and '.join(named)} are exclusive; pass one")

    def work(client: LocalClient, _config: Any) -> Any:
        # The API fetches a vision projector only when asked (D93); this
        # command always has, so it asks.
        body: dict[str, Any] = {
            "repo_id": repo,
            **{key: value for key, value in selectors.items() if value},
            "include_mmproj": True,
        }
        if revision:
            body["revision"] = revision
        started = client.post("/api/downloads", body)
        if no_wait:
            return started
        group = started["group_id"]
        typer.echo(
            f"Downloading {repo} ({started.get('quant')}, {_gib(started.get('total_bytes'))})"
        )
        last = -1
        while True:
            rows = [
                r
                for r in client.get("/api/downloads").get("downloads", [])
                if r["group_id"] == group
            ]
            statuses = {str(r.get("status")) for r in rows}
            if statuses & {"failed", "canceled", "paused"}:
                # Paused too: nothing resumes it on its own, so waiting on it
                # would hang forever.
                raise CliError(
                    f"The download {', '.join(sorted(statuses))}.",
                    "Re-run `studioforge get` to resume it; partial files are kept.",
                )
            done = sum(int(r.get("downloaded_bytes") or 0) for r in rows)
            total = sum(int(r.get("total_bytes") or 0) for r in rows) or 1
            percent = 100 * done // total
            if percent != last and not json_out:
                typer.echo(f"  {percent}%")
                last = percent
            if rows and statuses <= {"completed"}:
                return started
            time.sleep(2)

    result = _run(config_path, work)
    if json_out:
        _emit(result)
    elif not no_wait:
        typer.echo("Done. Load it with `studioforge load <id>`; `studioforge ls` lists the ids.")


# ---------------------------------------------------------------------------
# server / log / update
# ---------------------------------------------------------------------------


@server_app.command("status")
def server_status_cmd(
    json_out: bool = JSON_OPTION, config_path: Path | None = CONFIG_OPTION
) -> None:
    """Is the server running, and where?"""
    from studioforge.server_control import server_status

    status = server_status(_config(config_path))
    if json_out:
        _emit(status.to_dict())
    elif status.running:
        extra = f", up {status.uptime_s:.0f}s" if status.uptime_s else ""
        typer.echo(f"running at {status.url} (version {status.version}{extra}, pid {status.pid})")
    else:
        typer.echo(f"not running (would listen on {status.url})")
        raise typer.Exit(1)


@server_app.command("start")
def server_start_cmd(
    wait: float = typer.Option(90.0, "--wait", help="Seconds to wait for it to answer."),
    config_path: Path | None = CONFIG_OPTION,
) -> None:
    """Start the server in the background and wait until it answers."""
    from studioforge.server_control import start_server

    config = _config(config_path)
    try:
        status = start_server(config, wait_s=wait)
    except CliError as exc:
        raise _fail(exc) from exc
    typer.echo(f"started: {status.url} (version {status.version}, pid {status.pid})")


@server_app.command("stop")
def server_stop_cmd(
    ctx: typer.Context,
    wait: float = typer.Option(30.0, "--wait", help="Seconds to wait for a graceful stop."),
    config_path: Path | None = CONFIG_OPTION,
) -> None:
    """Stop the server (drains, unloads every model, exits)."""
    from studioforge.server_control import stop_server

    config = _config(config_path)
    # Not named: as long as this server's own drain takes, which may be longer.
    named = getattr(ctx.get_parameter_source("wait"), "name", "") != "DEFAULT"
    try:
        with LocalClient(config) as client:
            stopped = stop_server(config, wait_s=wait if named else None, client=client)
    except CliError as exc:
        raise _fail(exc) from exc
    typer.echo("stopped." if stopped else "not running.")


@log_app.command("stream")
def log_stream_cmd(
    n: int = typer.Option(50, "-n", help="Lines to show first."),
    follow: bool = typer.Option(True, "--follow/--no-follow", help="Keep printing new lines."),
    config_path: Path | None = CONFIG_OPTION,
) -> None:
    """Print the server log and keep following it. Ctrl-C exits."""
    config = _config(config_path)
    seen: list[str] = []
    try:
        with LocalClient(config) as client:
            while True:
                lines = list(client.log_lines(max(n, 200)))
                fresh = _new_lines(seen, lines)
                if not seen:
                    fresh = fresh[-n:]
                for line in fresh:
                    typer.echo(line)
                seen = lines
                if not follow:
                    return
                time.sleep(1.5)
    except KeyboardInterrupt:
        return
    except CliError as exc:
        raise _fail(exc) from exc


def _new_lines(previous: list[str], current: list[str]) -> list[str]:
    """Lines in ``current`` not already printed (the endpoint returns a tail, not a cursor)."""
    if not previous:
        return list(current)
    for size in range(min(len(previous), len(current)), 0, -1):
        if previous[-size:] == current[:size]:
            return current[size:]
    return list(current)


@update_app.command("check")
def update_check_cmd(
    json_out: bool = JSON_OPTION, config_path: Path | None = CONFIG_OPTION
) -> None:
    """Compare the running version with the latest release."""
    result = _run(config_path, lambda client, _c: client.get("/api/update", check="true"))
    if json_out:
        _emit(result)
        return
    if not result.get("configured", True):
        typer.echo(
            f"current {result.get('current_version')}: update checks are off "
            "(update.repo is not set). " + str(result.get("note") or "")
        )
        return
    if result.get("error"):
        typer.echo(f"current {result.get('current_version')}: the check failed: {result['error']}")
        raise typer.Exit(1)
    typer.echo(
        f"current {result.get('current_version')}, latest "
        f"{result.get('latest_version') or 'unknown'}: "
        + ("an update is available." if result.get("update_available") else "up to date.")
    )


@update_app.command("apply")
def update_apply_cmd(
    tag: str | None = typer.Option(
        None, "--tag", help="Install this release instead of the latest."
    ),
    yes: bool = typer.Option(False, "--yes", "-y", help="Do not ask first."),
    json_out: bool = JSON_OPTION,
    config_path: Path | None = CONFIG_OPTION,
) -> None:
    """Install the latest release (restarts the server)."""
    if not yes:
        typer.confirm("Installing an update restarts the server. Continue?", abort=True)
    result = _run(
        config_path,
        lambda client, _c: client.post("/api/update/install", {"tag": tag, "confirm": True}),
    )
    _emit(result) if json_out else typer.echo("Update installed; the server is restarting.")


@update_app.command("rollback")
def update_rollback_cmd(
    yes: bool = typer.Option(False, "--yes", "-y", help="Do not ask first."),
    json_out: bool = JSON_OPTION,
    config_path: Path | None = CONFIG_OPTION,
) -> None:
    """Go back to the previous release (restarts the server)."""
    if not yes:
        typer.confirm("Rolling back restarts the server. Continue?", abort=True)
    result = _run(
        config_path, lambda client, _c: client.post("/api/update/rollback", {"confirm": True})
    )
    _emit(result) if json_out else typer.echo("Rolled back; the server is restarting.")


# ---------------------------------------------------------------------------
# keys / users (straight on the data directory)
# ---------------------------------------------------------------------------


def _store(config: Any) -> tuple[Any, Any]:
    from studioforge.core.accounts import AccountStore
    from studioforge.db import Database

    db = Database(config.db_path)
    db.migrate_with_recovery()
    store = AccountStore(db, config.data_dir, min_password_length=config.server.min_password_length)
    store.audit = _audit_log(config)
    store.notice_hosts = lambda: list(config.tenants.allowed_hosts)
    return db, store


def _audit_log(config: Any) -> Any:
    from studioforge.auditlog import AuditLog

    return AuditLog(
        config.logs_dir,
        max_mb=config.logging.audit_file_max_mb,
        backups=config.logging.audit_file_backups,
    )


def _warn_not_told(store: Any) -> None:
    """After a change to a key: the watchdog's list of keys may not have it yet (D101)."""
    from studioforge.core.accounts import WATCHDOG_NOT_TOLD

    if not store.snapshot_current:
        typer.echo(f"warning: {WATCHDOG_NOT_TOLD}", err=True)


def _audit_cli(store: Any, action: str, target: str, *, result: str = "ok") -> None:
    """One audit line for a change made here. These commands write the database
    themselves, so the server never sees them and cannot record them (D101)."""
    store.audit.record(actor="cli", action=action, target=target, result=result, surface="cli")


@keys_app.command("create")
def keys_create_cmd(
    name: str = typer.Option(..., "--name", "-n", help="A label, e.g. openclaw or my-agent."),
    scope: str = typer.Option(
        "inference",
        "--scope",
        "-s",
        help="read (look only) | inference (chat, load) | models (inference + downloads) | admin.",
    ),
    expires_in_days: float | None = typer.Option(None, "--expires-in-days", min=0.01),
    rate_limit_rpm: int | None = typer.Option(None, "--rate-limit-rpm", min=1),
    json_out: bool = JSON_OPTION,
    config_path: Path | None = CONFIG_OPTION,
) -> None:
    """Create an API key. The token is printed once and cannot be shown again.

    Creating the first key turns authentication on: every client (on this machine
    too) then needs a key. The CLI, the tray and the panel on this machine get
    their own automatically.
    """
    config = _config(config_path, announce=True)
    db, store = _store(config)
    try:
        first = not store.has_active_keys()
        record, token = store.create_key(
            name,
            scope,
            expires_in_days=expires_in_days,
            rate_limit_rpm=rate_limit_rpm,
            created_by="cli",
        )
        _audit_cli(store, "cli.key.create", f"{record.name} ({record.scope}) id={record.id}")
        store.local_cli_key()
    except Exception as exc:  # noqa: BLE001 - one readable line, not a traceback
        message = getattr(exc, "message", str(exc))
        typer.echo(f"error: {message}", err=True)
        raise typer.Exit(1) from exc
    finally:
        db.close()
    if json_out:
        _emit({"key": record.public(), "token": token})
        return
    typer.echo(f"Created key '{record.name}' (id {record.id}, scope {record.scope}).")
    typer.echo("")
    typer.echo(f"  {token}")
    typer.echo("")
    typer.echo("Copy it now: it is not stored and cannot be shown again.")
    if first:
        typer.echo(
            "Authentication is now ON: clients must send this (or another) key as "
            "'Authorization: Bearer <key>'."
        )


@keys_app.command("list")
def keys_list_cmd(
    all_keys: bool = typer.Option(False, "--all", help="Include revoked keys."),
    json_out: bool = JSON_OPTION,
    config_path: Path | None = CONFIG_OPTION,
) -> None:
    """List keys (never the tokens)."""
    config = _config(config_path, announce=True)
    db, store = _store(config)
    try:
        keys = store.list_keys(include_revoked=all_keys)
    finally:
        db.close()
    if json_out:
        _emit([k.public() for k in keys])
        return
    if not keys:
        typer.echo("No keys. Create one with `studioforge keys create --name <label>`.")
        return

    def when(value: float | None) -> str:
        return time.strftime("%Y-%m-%d %H:%M", time.localtime(value)) if value else "-"

    rows = [
        [
            k.id,
            k.name,
            k.scope,
            k.prefix,
            when(k.last_used_at),
            when(k.expires_at),
            str(k.rate_limit_rpm or "-"),
            "revoked" if k.revoked else ("expired" if k.expired() else "active"),
        ]
        for k in keys
    ]
    typer.echo(
        _table(rows, ["ID", "NAME", "SCOPE", "PREFIX", "LAST USED", "EXPIRES", "RPM", "STATE"])
    )
    notes = [(k, warning) for k in keys for warning in key_warnings(k)]
    if notes:
        typer.echo("")
    for key, warning in notes:
        typer.echo(f"! {key.name} ({key.id}): {warning['message']}")


@keys_app.command("rotate")
def keys_rotate_cmd(
    key: str = typer.Argument(..., help="Key id (or its name)."),
    overlap_hours: float = typer.Option(
        24.0,
        "--overlap-hours",
        min=0,
        help="How long the old secret keeps working. 0 stops it now (a leaked key).",
    ),
    expires_in_days: float | None = typer.Option(
        None, "--expires-in-days", min=0.01, help="Also give the key a new expiry."
    ),
    replace_previous: bool = typer.Option(
        False,
        "--replace-previous",
        help="Rotate again inside an overlap, cutting off clients still on the older secret.",
    ),
    json_out: bool = JSON_OPTION,
    config_path: Path | None = CONFIG_OPTION,
) -> None:
    """Give a key a new secret, without downtime. The new token is printed once.

    The key keeps its id, name, scope and leases. Its old secret works until the
    overlap ends, so give the new one to each client in that time.
    """
    config = _config(config_path, announce=True)
    db, store = _store(config)
    try:
        record, token = store.rotate_key(
            key,
            overlap_hours=overlap_hours,
            expires_in_days=expires_in_days,
            replace_previous=replace_previous,
        )
        _audit_cli(
            store,
            "cli.key.rotate",
            f"{record.name} id={record.id} overlap_hours={overlap_hours:g}",
        )
        _warn_not_told(store)
    except Exception as exc:  # noqa: BLE001 - one readable line, not a traceback
        typer.echo(f"error: {getattr(exc, 'message', exc)}", err=True)
        raise typer.Exit(1) from exc
    finally:
        db.close()
    if json_out:
        _emit({"key": record.public(), "token": token})
        return
    typer.echo(f"Rotated '{record.name}' (id {record.id}, scope {record.scope}). New secret:")
    typer.echo("")
    typer.echo(f"  {token}")
    typer.echo("")
    typer.echo("Copy it now: it is not stored and cannot be shown again.")
    if record.previous_active() and record.prev_expires_at is not None:
        until = time.strftime("%Y-%m-%d %H:%M", time.localtime(record.prev_expires_at))
        typer.echo(f"The old secret keeps working until {until}.")
    else:
        typer.echo("The old secret no longer works.")


@keys_app.command("renew")
def keys_renew_cmd(
    key: str = typer.Argument(..., help="Key id (or its name)."),
    days: float | None = typer.Option(
        None,
        "--days",
        min=0.01,
        help="How long from now. Default: as long as the key was made for, else 30 days.",
    ),
    allow_shorter: bool = typer.Option(
        False, "--allow-shorter", help="Also when that is sooner than its present expiry."
    ),
    json_out: bool = JSON_OPTION,
    config_path: Path | None = CONFIG_OPTION,
) -> None:
    """Extend a key's life. The key itself, its scope and its leases stay the same.

    A key that has already lapsed works again. A revoked one cannot be renewed.
    """
    config = _config(config_path, announce=True)
    db, store = _store(config)
    try:
        done = store.renew_key(key, days=days, allow_shorter=allow_shorter)
        if done.changed:
            _audit_cli(store, "cli.key.renew", done.audit_target)
    except Exception as exc:  # noqa: BLE001 - one readable line, not a traceback
        typer.echo(f"error: {getattr(exc, 'message', exc)}", err=True)
        raise typer.Exit(1) from exc
    finally:
        db.close()
    if json_out:
        _emit(
            {
                "key": done.key.public(),
                "previous_expires_at": done.previous_expires_at,
                "had_lapsed": done.had_lapsed,
                "changed": done.changed,
                "message": done.message,
            }
        )
        return
    typer.echo(f"{'Renewed' if done.changed else 'Not changed:'} '{done.key.name}'. {done.message}")


@keys_app.command("update")
def keys_update_cmd(
    key: str = typer.Argument(..., help="Key id (or its name)."),
    name: str | None = typer.Option(None, "--name", "-n", help="A new name."),
    expires_in_days: float | None = typer.Option(
        None, "--expires-in-days", min=0.01, help="Expire this long from now (also renews)."
    ),
    never_expires: bool = typer.Option(False, "--never-expires", help="Remove the expiry."),
    rate_limit_rpm: int | None = typer.Option(None, "--rate-limit-rpm", min=1),
    no_rate_limit: bool = typer.Option(False, "--no-rate-limit", help="Remove the rate limit."),
    end_overlap: bool = typer.Option(
        False, "--end-overlap", help="After a rotation: stop the old secret now."
    ),
    notice_url: str | None = typer.Option(
        None, "--notice-url", help="POST here 14 and 3 days before it lapses, and when it does."
    ),
    no_notice_url: bool = typer.Option(False, "--no-notice-url", help="Stop those notices."),
    json_out: bool = JSON_OPTION,
    config_path: Path | None = CONFIG_OPTION,
) -> None:
    """Rename a key, change its expiry, rate limit or notices. Its secret stays the same."""
    if notice_url is not None and no_notice_url:
        raise typer.BadParameter("use --notice-url or --no-notice-url, not both")
    if expires_in_days is not None and never_expires:
        raise typer.BadParameter("use --expires-in-days or --never-expires, not both")
    if rate_limit_rpm is not None and no_rate_limit:
        raise typer.BadParameter("use --rate-limit-rpm or --no-rate-limit, not both")
    changes: dict[str, Any] = {}
    if name is not None:
        changes["name"] = name
    if expires_in_days is not None or never_expires:
        changes["expires_in_days"] = expires_in_days
    if rate_limit_rpm is not None or no_rate_limit:
        changes["rate_limit_rpm"] = rate_limit_rpm
    if end_overlap:
        changes["end_overlap"] = True
    if notice_url is not None or no_notice_url:
        changes["notice_url"] = notice_url
    if not changes:
        raise typer.BadParameter("nothing to change; see `studioforge keys update --help`")
    config = _config(config_path, announce=True)
    db, store = _store(config)
    try:
        before = store.find_key(key)
        record = store.update_key(key, **changes)
        renamed = f" (was {before.name})" if before and before.name != record.name else ""
        if before and before.expires_at != record.expires_at:
            renamed += f" (expires {iso_time(before.expires_at)} -> {iso_time(record.expires_at)})"
        _audit_cli(
            store,
            "cli.key.update",
            f"{record.name}{renamed} id={record.id}: {', '.join(sorted(changes))}",
        )
    except Exception as exc:  # noqa: BLE001 - one readable line, not a traceback
        typer.echo(f"error: {getattr(exc, 'message', exc)}", err=True)
        raise typer.Exit(1) from exc
    finally:
        db.close()
    if json_out:
        _emit(record.public())
        return
    typer.echo(f"Updated '{record.name}' ({record.id}).")


@keys_app.command("revoke")
def keys_revoke_cmd(
    key: str = typer.Argument(..., help="Key id (or its name)."),
    config_path: Path | None = CONFIG_OPTION,
) -> None:
    """Revoke a key. It stops working immediately."""
    config = _config(config_path, announce=True)
    db, store = _store(config)
    try:
        record = store.revoke_key(key)
        if record is not None:
            _audit_cli(store, "cli.key.revoke", f"{record.name} id={record.id}")
            _warn_not_told(store)
    except BadRequestError as exc:
        typer.echo(f"error: {exc.message}", err=True)
        raise typer.Exit(1) from exc
    finally:
        db.close()
    if record is None:
        typer.echo(
            f"error: no key '{key}', or several share that name (then use the id). "
            "List them with `studioforge keys list --all`.",
            err=True,
        )
        raise typer.Exit(1)
    typer.echo(f"Revoked '{record.name}' ({record.id}).")


@keys_app.command("test")
def keys_test_cmd(
    key_stdin: bool = typer.Option(False, "--stdin", help="Read the key from stdin."),
    json_out: bool = JSON_OPTION,
    config_path: Path | None = CONFIG_OPTION,
) -> None:
    """Does a key work here, and what may it do? Asks for the key; changes nothing."""
    from studioforge.authkeys import SCOPE_ADDS, scopes_of
    from studioforge.errors import AuthError

    token = (
        sys.stdin.readline().strip()
        if key_stdin
        else str(typer.prompt("Key to test", hide_input=True)).strip()
    )
    config = _config(config_path, announce=True)
    db, store = _store(config)
    try:
        found = store.authenticate(token, count=False)
        shared = config.server.api_key
        if found is None and shared and hmac.compare_digest(token.encode(), shared.encode()):
            found = store.authenticate_legacy(shared, count=False)
        if found is None:
            verdict, works = "The key does NOT work: this server does not know it.", False
        else:
            may = [text for scope in scopes_of(found.scope) for text in SCOPE_ADDS[scope]]
            verdict, works = f"The key '{found.name}' works. It may {'; '.join(may)}.", True
    except AuthError as exc:
        verdict, works = f"The key does NOT work. {exc.message}", False
    finally:
        db.close()
    if json_out:
        _emit({"works": works, "verdict": verdict})
    else:
        typer.echo(verdict)
    if not works:
        raise typer.Exit(1)


# ---------------------------------------------------------------------------
# secrets the server holds (through the running server, which has them in memory)
# ---------------------------------------------------------------------------

_SECRET_ARG = typer.Argument(
    ..., help="hf.token, server.api_key, mcp.pin, cli.key or github.token."
)


@secrets_app.command("list")
def secrets_list_cmd(
    json_out: bool = JSON_OPTION, config_path: Path | None = CONFIG_OPTION
) -> None:
    """Which secrets the server holds, where, and how the last test went. Never a value."""
    rows = _run(config_path, lambda client, _config: client.get("/api/secrets"))["secrets"]
    if json_out:
        _emit(rows)
        return
    for row in rows:
        typer.echo(f"{row['name']}: {'set' if row['set'] else 'not set'} - {row['purpose']}")
        typer.echo(f"    in {row['where']}")
        last = row["last_test"]
        if last:
            when = time.strftime("%Y-%m-%d %H:%M", time.localtime(last["at"]))
            typer.echo(f"    tested {when}: {last['message']}")
        if row["note"]:
            typer.echo(f"    {row['note']}")


@secrets_app.command("set")
def secrets_set_cmd(
    name: str = _SECRET_ARG,
    value_stdin: bool = typer.Option(False, "--stdin", help="Read the value from stdin."),
    generate: bool = typer.Option(
        False, "--generate", help="Let the server make one (mcp.pin, cli.key)."
    ),
    config_path: Path | None = CONFIG_OPTION,
) -> None:
    """Set or replace a secret. The value is asked for, or read from stdin, never an argument."""
    value: str | None = None
    if not generate:
        value = (
            sys.stdin.readline().strip()
            if value_stdin
            else str(typer.prompt(f"New value for {name}", hide_input=True)).strip()
        )
        if not value:
            raise typer.BadParameter("no value was given")
    answer = _run(
        config_path,
        lambda client, _config: client.request(
            "PUT", f"/api/secrets/{name}", json={"value": value}
        ),
    )
    typer.echo(f"Saved {name} in {answer['secret']['where']}.")
    if answer.get("generated"):
        typer.echo(f"\n  {answer['generated']}\n")
        typer.echo("Copy it now.")


@secrets_app.command("test")
def secrets_test_cmd(name: str = _SECRET_ARG, config_path: Path | None = CONFIG_OPTION) -> None:
    """Try a secret where it is used and say whether it works; changes nothing."""
    answer = _run(config_path, lambda client, _config: client.post(f"/api/secrets/{name}/test"))
    typer.echo(answer["message"])
    if answer["ok"] is False:
        raise typer.Exit(1)


@secrets_app.command("remove")
def secrets_remove_cmd(
    name: str = _SECRET_ARG,
    yes: bool = typer.Option(False, "--yes", "-y", help="Do not ask for confirmation."),
    config_path: Path | None = CONFIG_OPTION,
) -> None:
    """Forget a secret."""
    if not yes and not typer.confirm(f"Remove {name}?"):
        typer.echo("Nothing removed.")
        return
    _run(config_path, lambda client, _config: client.delete(f"/api/secrets/{name}"))
    typer.echo(f"Removed {name}.")


@users_app.command("create")
@users_app.command("add")
def users_create_cmd(
    username: str = typer.Argument(..., help="Username (the first account is the owner)."),
    password_env: str | None = typer.Option(
        None, "--password-env", help="Read it from this env var."
    ),
    password_stdin: bool = typer.Option(False, "--password-stdin", help="Read it from stdin."),
    config_path: Path | None = CONFIG_OPTION,
) -> None:
    """Create an account for the control panel (and satisfy the network-bind rule).

    ``add`` is the same command. The password is read from ``--password-env`` or
    ``--password-stdin`` (or prompted for), never taken as an argument.
    """
    config = _config(config_path, announce=True)
    db, store = _store(config)
    try:
        password = _read_password(
            password_env=password_env,
            from_stdin=password_stdin,
            prompt=f"Password ({store.min_password_length}+ characters)",
        )
        account = store.create_account(username, password)
        _audit_cli(store, "cli.account.create", f"{account.username} ({account.role})")
    except CliError as exc:
        raise _fail(exc) from exc
    except Exception as exc:  # noqa: BLE001
        typer.echo(f"error: {getattr(exc, 'message', exc)}", err=True)
        raise typer.Exit(1) from exc
    finally:
        db.close()
    typer.echo(f"Created account '{account.username}' ({account.role}).")


@users_app.command("passwd")
def users_passwd_cmd(
    username: str = typer.Argument(...),
    password_env: str | None = typer.Option(None, "--password-env"),
    password_stdin: bool = typer.Option(False, "--password-stdin"),
    config_path: Path | None = CONFIG_OPTION,
) -> None:
    """Change an account's password."""
    config = _config(config_path, announce=True)
    db, store = _store(config)
    try:
        password = _read_password(
            password_env=password_env,
            from_stdin=password_stdin,
            prompt=f"New password ({store.min_password_length}+ characters)",
        )
        account = store.set_password(username, password)
        _audit_cli(store, "cli.account.password", account.username)
    except CliError as exc:
        raise _fail(exc) from exc
    except Exception as exc:  # noqa: BLE001
        typer.echo(f"error: {getattr(exc, 'message', exc)}", err=True)
        raise typer.Exit(1) from exc
    finally:
        db.close()
    typer.echo(f"Changed the password of '{account.username}'.")


@users_app.command("list")
def users_list_cmd(json_out: bool = JSON_OPTION, config_path: Path | None = CONFIG_OPTION) -> None:
    """List accounts."""
    config = _config(config_path, announce=True)
    db, store = _store(config)
    try:
        accounts = store.list_accounts()
    finally:
        db.close()
    if json_out:
        _emit([a.public() for a in accounts])
        return
    if not accounts:
        typer.echo("No accounts. Create the owner with `studioforge users create <name>`.")
        return
    typer.echo(_table([[a.username, a.role] for a in accounts], ["USERNAME", "ROLE"]))


@users_app.command("delete")
def users_delete_cmd(
    username: str = typer.Argument(..., help="The account to remove."),
    yes: bool = typer.Option(False, "--yes", "-y", help="Do not ask for confirmation."),
    force: bool = typer.Option(
        False, "--force", help="Allow deleting the last account that can sign in."
    ),
    config_path: Path | None = CONFIG_OPTION,
) -> None:
    """Delete an account and its password. Its panel sessions end; API keys are kept.

    Refuses the last account that can sign in (with no admin key to fall back on) unless
    ``--force``: a network-bound server would refuse to start.
    """
    config = _config(config_path, announce=True)
    db, store = _store(config)
    try:
        account = store.get_account(username)
        if account is None:
            typer.echo(
                f"error: there is no account named '{username}'. "
                "List accounts with `studioforge users list`.",
                err=True,
            )
            raise typer.Exit(1)
        if not yes and not typer.confirm(f"Delete the account '{account.username}'?"):
            typer.echo("Nothing deleted.")
            return
        store.delete_account(account.username, force=force)
        _audit_cli(store, "cli.account.delete", account.username)
        remaining = len(store.list_accounts())
    except typer.Exit:
        raise
    except Exception as exc:  # noqa: BLE001 - one readable line, not a traceback
        typer.echo(f"error: {getattr(exc, 'message', exc)}", err=True)
        raise typer.Exit(1) from exc
    finally:
        db.close()
    typer.echo(f"Deleted the account '{account.username}'.")
    if remaining == 0:
        typer.echo("No accounts remain. Create one with `studioforge users add <name>`.")


# ---------------------------------------------------------------------------
# doctor / support-bundle / migrate
# ---------------------------------------------------------------------------


def audit_cmd(
    n: int = typer.Option(50, "-n", "--lines", min=1, max=2000, help="How many entries."),
    since: str | None = typer.Option(
        None, "--since", help="An age (30m, 24h, 7d) or an ISO date-time in UTC."
    ),
    until: str | None = typer.Option(None, "--until", help="The same forms as --since."),
    actor: str | None = typer.Option(None, "--actor", help="Part of who: key:3f9a, owner:, cli."),
    action: str | None = typer.Option(None, "--action", help="Part of what: /api/keys, mcp."),
    result: str | None = typer.Option(None, "--result", help="ok, denied, error or started."),
    surface: str | None = typer.Option(None, "--surface", help="api, panel, cli, watchdog, ..."),
    peer: str | None = typer.Option(None, "--peer", help="The caller's address."),
    text: str | None = typer.Option(None, "--text", help="Text anywhere in the entry."),
    json_out: bool = JSON_OPTION,
    config_path: Path | None = CONFIG_OPTION,
) -> None:
    """Show the audit log: who changed what, from where, and what was refused.

    Reads the files directly, so it works while the server is stopped.
    """
    from studioforge.auditlog import AuditFilter, parse_when

    try:
        where = AuditFilter(
            actor=actor,
            action=action,
            result=result,
            surface=surface,
            peer=peer,
            text=text,
            since=parse_when(since),
            until=parse_when(until),
        )
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc
    entries = _audit_log(_config(config_path, announce=True)).search(where, n)
    if json_out:
        _emit(entries)
        return
    if not entries:
        typer.echo("No audit entries match.")
        return
    typer.echo(
        _table(
            [
                [
                    str(e.get("ts", ""))[:19].replace("T", " "),
                    str(e.get("actor", "")),
                    str(e.get("result", "")),
                    str(e.get("action", "")),
                    str(e.get("target", "") or "-"),
                    str(e.get("peer", "") or e.get("surface", "")),
                ]
                for e in entries
            ],
            ["WHEN (UTC)", "WHO", "RESULT", "WHAT", "ON", "FROM"],
        )
    )


_MARK = {"ok": "ok  ", "info": "info", "warn": "WARN", "fail": "FAIL"}


def doctor_cmd(
    json_out: bool = JSON_OPTION,
    strict: bool = typer.Option(False, "--strict", help="Exit non-zero on warnings too."),
    config_path: Path | None = CONFIG_OPTION,
) -> None:
    """Check ports, GPU, engine, disk, permissions, certificate, migrations and auth."""
    from studioforge.core.doctor import run_doctor
    from studioforge.core.engine import EngineManager
    from studioforge.core.gpu import get_probe

    config = _config(config_path, announce=True)
    probe = get_probe()
    report = run_doctor(
        config,
        probe=probe,
        engine_manager=EngineManager(config, probe=probe),
        accounts=_doctor_accounts(config),
    )
    if json_out:
        _emit(report.to_dict())
    else:
        for finding in report.findings:
            typer.echo(f"[{_MARK[finding.severity]}] {finding.title}: {finding.message}")
            if finding.fix and finding.severity in {"warn", "fail"}:
                typer.echo(f"        fix: {finding.fix}")
        counts = report.counts()
        typer.echo(
            f"\n{counts['ok']} ok, {counts['info']} info, {counts['warn']} warnings, "
            f"{counts['fail']} failures."
        )
    if not report.ok or (strict and report.worst == "warn"):
        raise typer.Exit(1)


def _doctor_accounts(config: Any) -> Any:
    """An :class:`AccountStore` for the doctor, or ``None`` when there is no database yet."""
    if not Path(config.db_path).is_file():
        return None
    try:
        _db, store = _store(config)
        return store
    except Exception:  # noqa: BLE001 - the doctor reports around a database it cannot open
        return None


def support_bundle_cmd(
    output: Path | None = typer.Option(None, "--output", "-o", help="Where to write the zip."),
    lines: int = typer.Option(2000, "--log-lines", help="Log lines to include per file."),
    config_path: Path | None = CONFIG_OPTION,
) -> None:
    """Write a zip for bug reports: redacted config, doctor, versions, GPUs, log tails."""
    from studioforge.core.gpu import get_probe
    from studioforge.core.support_bundle import build_bundle

    config = _config(config_path, announce=True)
    payload = build_bundle(config, probe=get_probe(), log_lines=lines)
    target = output or Path(f"studioforge-support-{time.strftime('%Y%m%d-%H%M%S')}.zip")
    target.write_bytes(payload)
    typer.echo(
        f"Wrote {target} ({len(payload) // 1024} KiB). Credentials are removed; "
        "look before you share."
    )


# ---------------------------------------------------------------------------
# backup: create / inspect / restore (D102)
# ---------------------------------------------------------------------------


@backup_app.command("create")
def backup_create_cmd(
    output: Path | None = typer.Option(None, "--output", "-o", help="Where to write the zip."),
    force: bool = typer.Option(False, "--force", help="Overwrite an existing file."),
    config_path: Path | None = CONFIG_OPTION,
) -> None:
    """Write config.yaml, per-model settings, virtual models and benchmarks to one zip.

    Works with the server running or stopped. API keys, accounts and other
    secrets are left out.
    """
    from studioforge.core import backup as backups
    from studioforge.db import Database

    config = _config(config_path, announce=True)
    target = output or Path(backups.backup_name())
    if target.exists() and not force:
        typer.echo(f"error: {target} exists; pass --force to overwrite it", err=True)
        raise typer.Exit(1)
    db = Database(config.db_path)
    try:
        db.migrate_with_recovery()
        payload = backups.create_backup(config, db)
    except backups.BackupError as exc:
        typer.echo(f"error: {exc.message}", err=True)
        raise typer.Exit(1) from exc
    finally:
        db.close()
    try:
        target.write_bytes(payload)
    except OSError as exc:
        typer.echo(f"error: could not write {target}: {exc}", err=True)
        raise typer.Exit(1) from exc
    typer.echo(f"Wrote {target} ({len(payload) // 1024} KiB). No secrets are in it.")


def _read_archive(path: Path) -> bytes:
    from studioforge.core.backup import MAX_ARCHIVE_BYTES

    try:
        if path.stat().st_size > MAX_ARCHIVE_BYTES:
            raise CliError(f"{path} is larger than a settings backup can be.")
        return path.read_bytes()
    except OSError as exc:
        raise CliError(f"Could not read {path}: {exc}") from exc


def _backup_call(config: Any, data: bytes, *, mode: str, confirm: bool) -> dict[str, Any]:
    """Plan (and with ``confirm`` apply) on the running server, else on the files.

    A running server does it itself, so its in-memory settings follow. With the
    server stopped the files are changed directly.
    """
    from studioforge.core import backup as backups
    from studioforge.core.accounts import AccountStore
    from studioforge.core.instance_lock import InstanceLock
    from studioforge.db import Database
    from studioforge.errors import StudioForgeError

    with LocalClient(config, timeout_s=120.0) as client:
        if client.is_up():
            path = "/api/backup/restore" if confirm else "/api/backup/inspect"
            params: dict[str, Any] = {"mode": mode}
            if confirm:
                params["confirm"] = "true"
            result: dict[str, Any] = client.request("POST", path, content=data, params=params)
            return result
    lock = InstanceLock(config.data_dir)
    if confirm and not lock.acquire():
        raise CliError(
            "A StudioForge server owns this data directory but does not answer here.",
            "Stop it, or restore through its API.",
        )
    db = Database(config.db_path)
    try:
        db.migrate_with_recovery()
        plan = backups.plan_restore(
            backups.read_backup(data),
            config,
            db,
            mode=mode,
            accounts=AccountStore(db, config.data_dir),
            local_admin=True,
        )
        if confirm:
            return backups.apply_restore(plan, config, db)
        return {**plan.to_dict(), "applied": False}
    except StudioForgeError as exc:
        raise CliError(exc.message) from exc
    finally:
        db.close()
        if confirm:
            lock.release()


@backup_app.command("inspect")
def backup_inspect_cmd(
    archive: Path = typer.Argument(..., help="A zip made by `backup create`."),
    replace: bool = typer.Option(False, "--replace", help="Compare as `restore --replace` would."),
    json_out: bool = JSON_OPTION,
    config_path: Path | None = CONFIG_OPTION,
) -> None:
    """Check a backup and show what restoring it would change. Writes nothing."""
    from studioforge.core.backup import plan_to_text

    config = _config(config_path, announce=True)
    try:
        result = _backup_call(
            config, _read_archive(archive), mode="replace" if replace else "merge", confirm=False
        )
    except CliError as exc:
        raise _fail(exc) from exc
    if json_out:
        _emit(result)
        return
    typer.echo(plan_to_text(result))


@backup_app.command("restore")
def backup_restore_cmd(
    archive: Path = typer.Argument(..., help="A zip made by `backup create`."),
    replace: bool = typer.Option(
        False,
        "--replace",
        help="Also remove settings and virtual models the backup does not have.",
    ),
    yes: bool = typer.Option(False, "--yes", "-y", help="Do not ask for confirmation."),
    config_path: Path | None = CONFIG_OPTION,
) -> None:
    """Restore a backup, all of it or none of it, after showing what changes.

    The current settings are backed up into the data directory first.
    """
    from studioforge.core.backup import plan_to_text

    config = _config(config_path, announce=True)
    mode = "replace" if replace else "merge"
    try:
        data = _read_archive(archive)
        planned = _backup_call(config, data, mode=mode, confirm=False)
        typer.echo(plan_to_text(planned))
        if planned["nothing_to_change"]:
            return
        if not yes:
            if not sys.stdin.isatty():
                typer.echo("error: pass --yes to restore without being asked", err=True)
                raise typer.Exit(3)
            if not typer.confirm("Restore these changes?"):
                typer.echo("Nothing was changed.")
                raise typer.Exit(4)
        result = _backup_call(config, data, mode=mode, confirm=True)
    except CliError as exc:
        raise _fail(exc) from exc
    typer.echo("Restored." if result["applied"] else "Nothing was changed.")
    if result.get("auto_backup"):
        typer.echo(f"The previous settings were saved to {result['auto_backup']}")


def migrate_cmd(
    dry_run: bool = typer.Option(False, "--dry-run", help="Show what would change; touch nothing."),
    json_out: bool = JSON_OPTION,
    config_path: Path | None = CONFIG_OPTION,
) -> None:
    """Apply pending database migrations (after a backup), or preview them with --dry-run."""
    import sqlite3

    from studioforge.db import SCHEMA_VERSION, Database, _migration_sources, readonly_uri

    config = _config(config_path, announce=True)
    path = Path(config.db_path)
    applied: set[int] = set()
    if path.is_file():
        try:
            connection = sqlite3.connect(readonly_uri(path), uri=True, timeout=3)
            try:
                applied = {
                    r[0] for r in connection.execute("SELECT version FROM schema_migrations")
                }
            finally:
                connection.close()
        except sqlite3.Error as exc:
            typer.echo(f"error: the database could not be read: {exc}", err=True)
            raise typer.Exit(1) from exc
    pending = [(v, name) for v, name, _sql in _migration_sources() if v not in applied]
    summary: dict[str, Any] = {
        "database": str(path),
        "exists": path.is_file(),
        "current": max(applied, default=0),
        "target": SCHEMA_VERSION,
        "pending": [{"version": v, "name": n} for v, n in pending],
        "dry_run": dry_run,
    }
    if not dry_run and pending:
        backup = None
        if path.is_file():
            backup = _backup_database(path, summary["current"])
            summary["backup"] = str(backup)
        db = Database(path)
        try:
            db.migrate()
        finally:
            db.close()
        summary["applied"] = [v for v, _n in pending]
        summary["current"] = SCHEMA_VERSION
    if json_out:
        _emit(summary)
        return
    typer.echo(f"database: {path}" + ("" if path.is_file() else " (does not exist yet)"))
    typer.echo(f"schema:   {summary['current']} -> {SCHEMA_VERSION}")
    if not pending:
        typer.echo("Nothing to migrate: the database is current.")
    elif dry_run:
        typer.echo("Would apply:")
        for version, name in pending:
            typer.echo(f"  {version:03d}  {name}")
        typer.echo("(dry run: nothing was changed)")
    else:
        if summary.get("backup"):
            typer.echo(f"backup:   {summary['backup']}")
        typer.echo(f"Applied {len(pending)} migration(s).")


#: Pre-migration backups kept (newest first); older ones are removed.
BACKUPS_KEPT = 5
#: The folder names :func:`_backup_database` writes (and the only ones it prunes).
_MIGRATE_BACKUP_RE = re.compile(r"^.+-schema\d+-\d{8}-\d{6}$")


def _backup_database(path: Path, version: int) -> Path:
    """Copy the database to ``backups/<app version>-schema<N>-<time>/registry.sqlite3``.

    Uses SQLite's online backup API, so a database a running server holds open
    (WAL) is copied consistently. Keeps the newest :data:`BACKUPS_KEPT` folders.
    """
    import shutil
    import sqlite3

    from studioforge import __version__
    from studioforge.db import readonly_uri

    root = path.parent / "backups"
    folder = root / f"{__version__}-schema{version}-{time.strftime('%Y%m%d-%H%M%S')}"
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / path.name
    source = sqlite3.connect(readonly_uri(path), uri=True, timeout=5)
    try:
        destination = sqlite3.connect(str(target))
        try:
            source.backup(destination)
        finally:
            destination.close()
    finally:
        source.close()
    from studioforge.secure_files import restrict_to_owner

    restrict_to_owner(folder, directory=True)
    restrict_to_owner(target)
    # Only this command's own folders (``<version>-schema<N>-<time>``): the same
    # ``backups/`` holds the container entrypoint's pre-migration snapshots
    # (rotated by the entrypoint) and whatever the operator put there.
    own = (d for d in root.iterdir() if d.is_dir() and _MIGRATE_BACKUP_RE.match(d.name))
    for old in sorted(own, key=lambda d: d.stat().st_mtime)[:-BACKUPS_KEPT]:
        with contextlib.suppress(OSError):
            shutil.rmtree(old)
    return target


# ---------------------------------------------------------------------------
# setup (the first-run wizard)
# ---------------------------------------------------------------------------


class _TyperPrompter:
    def ask(self, question: str, default: str | None = None, *, secret: bool = False) -> str:
        return str(
            typer.prompt(question, default=default, hide_input=secret, confirmation_prompt=secret)
        )

    def confirm(self, question: str, default: bool = True) -> bool:
        return bool(typer.confirm(question, default=default))

    def choose(self, question: str, options: list[str], default: int = 0) -> int:
        typer.echo(question)
        for i, option in enumerate(options, 1):
            typer.echo(f"  {i}) {option}")
        picked = typer.prompt("Choose", default=str(default + 1))
        try:
            index = int(picked) - 1
        except ValueError:
            return default
        return index if 0 <= index < len(options) else default


def setup_cmd(
    non_interactive: bool = typer.Option(
        False, "--non-interactive", "-y", help="Never ask; use the flags (for scripts and CI)."
    ),
    username: str | None = typer.Option(None, "--username", help="Owner account username."),
    password_env: str | None = typer.Option(
        None, "--password-env", help="Env var holding the owner password."
    ),
    password_stdin: bool = typer.Option(
        False, "--password-stdin", help="Read the password on stdin."
    ),
    skip_account: bool = typer.Option(False, "--skip-account", help="Local-only: no account."),
    library: str | None = typer.Option(
        None, "--library", help="'lmstudio', 'auto', or a folder to use as the model library."
    ),
    engine_tag: str | None = typer.Option(None, "--engine-tag", help="llama.cpp build to install."),
    skip_engine: bool = typer.Option(False, "--skip-engine"),
    model: str | None = typer.Option(
        None, "--model", help="Hugging Face repo to download, or a model id already in the library."
    ),
    skip_model: bool = typer.Option(False, "--skip-model"),
    skip_chat: bool = typer.Option(False, "--skip-chat"),
    exposure: str | None = typer.Option(
        None,
        "--exposure",
        help=(
            "local | lan (HTTPS on the network) | peer (later). Default: keep a network "
            "binding that is already configured, else local."
        ),
    ),
    no_start: bool = typer.Option(
        False, "--no-start", help="Do not start the server for steps 5-6."
    ),
    json_out: bool = JSON_OPTION,
    config_path: Path | None = CONFIG_OPTION,
) -> None:
    """Guided first run: account, hardware, engine, library, starter model, test chat, exposure."""
    from studioforge.setup_wizard import LiveServices, SetupWizard, WizardOptions

    config = _config(config_path)
    password: str | None = None
    if password_env or password_stdin:
        try:
            password = _read_password(
                password_env=password_env, from_stdin=password_stdin, prompt="", confirm=False
            )
        except CliError as exc:
            raise _fail(exc) from exc
    options = WizardOptions(
        username=username,
        password=password,
        skip_account=skip_account,
        library=library,
        engine_tag=engine_tag,
        skip_engine=skip_engine,
        model=model,
        skip_model=skip_model,
        skip_chat=skip_chat,
        exposure=exposure,
        interactive=not non_interactive and sys.stdin.isatty(),
        start_server=not no_start,
    )
    say = (lambda _m: None) if json_out else (lambda message: typer.echo(message))
    wizard = SetupWizard(
        LiveServices(config, say=say),
        options,
        prompter=_TyperPrompter() if options.interactive else None,
        say=say,
    )
    wizard.run()
    summary = wizard.summary()
    if json_out:
        _emit(summary)
    else:
        _print_setup_summary(wizard)
    if not wizard.ok:
        raise typer.Exit(1)


def _print_setup_summary(wizard: Any) -> None:
    typer.echo("")
    for result in wizard.results:
        if result.key == "connect":
            snippets = result.data.get("snippets", {})
            typer.echo("Connect your tools")
            typer.echo(f"  base URL: {snippets.get('base_url')}")
            typer.echo(
                "  snippets for OpenClaw, the OpenAI and Anthropic SDKs, curl and MCP are in "
                "the panel under Integrations."
            )
        if result.key == "exposure" and result.data.get("admin_key"):
            typer.echo("")
            typer.echo("Admin key for your network clients (shown once, not stored):")
            typer.echo(f"  {result.data['admin_key']}")
    failed = [r for r in wizard.results if r.status == "failed"]
    typer.echo("")
    typer.echo(
        "Setup finished with problems: " + "; ".join(f"{r.title}: {r.detail}" for r in failed)
        if failed
        else "Setup complete."
    )


# ---------------------------------------------------------------------------
# registration
# ---------------------------------------------------------------------------


def register(app: typer.Typer) -> None:
    """Attach every command and sub-command group to the main ``studioforge`` app."""
    app.command("setup")(setup_cmd)
    app.command("ls")(ls_cmd)
    app.command("ps")(ps_cmd)
    app.command("load")(load_cmd)
    app.command("unload")(unload_cmd)
    app.command("get")(get_cmd)
    app.command("doctor")(doctor_cmd)
    app.command("audit")(audit_cmd)
    app.command("support-bundle")(support_bundle_cmd)
    app.command("migrate")(migrate_cmd)
    app.add_typer(server_app, name="server")
    app.add_typer(log_app, name="log")
    app.add_typer(keys_app, name="keys")
    app.add_typer(secrets_app, name="secrets")
    app.add_typer(users_app, name="users")
    app.add_typer(update_app, name="update")
    app.add_typer(backup_app, name="backup")

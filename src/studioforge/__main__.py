"""``studioforge`` entrypoint.

Runs the gateway and (optionally) the GUI as two uvicorn servers inside ONE
process on separate ports, plus the watchdog as a genuinely separate child
process.

The GUI shares the process because it reads the live registry/supervisor/planner
objects by reference -- an out-of-process GUI would need an IPC layer to show
state the gateway already holds. The watchdog is deliberately the opposite: its
entire job is to answer when this process cannot, so it must not share a fate
with it. See DECISIONS.md D1 and the watchdog module docstring.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import signal
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

import typer

from studioforge import __version__, cli_commands
from studioforge.build import build_id
from studioforge.config import Config, find_config_path, load_config
from studioforge.errors import AuthError, ConfigError
from studioforge.logfiles import MB
from studioforge.logging import configure_logging, get_logger
from studioforge.tlsutil import TlsError, load_listeners, resolve_tls, scheme_for

if TYPE_CHECKING:
    from studioforge.core.ports import PortConflict

log = get_logger(__name__)

app = typer.Typer(
    name="studioforge",
    help="GPU-only OpenAI-compatible LLM server built on llama.cpp llama-server.",
    no_args_is_help=True,
    add_completion=False,
)


def _load(config_path: Path | None, *, owns_log: bool = False) -> Config:
    """Load config for a CLI command, turning a bad file into one readable line.

    ``load_config`` already raises :class:`ConfigError` with the YAML error and
    its location, but nothing caught it here, so a stray tab in ``config.yaml``
    greeted the user with a forty-line traceback ending in ``ConfigError``
    (WP17 F8). Exit code 2 = "usage/config problem"; the traceback is still
    available with ``SF_DEBUG=1`` for the case where the message is not enough.

    ``owns_log`` is true for ``serve`` only: the server holds and rotates
    ``studioforge.log``. Every other command -- the weeks-long tray above all --
    appends to it a record at a time, so it never pins the file against the
    server's rename (D69 §15, :mod:`studioforge.logfiles`).
    """
    try:
        config = load_config(config_path, create=True)
    except ConfigError as exc:
        if os.environ.get("SF_DEBUG"):
            raise
        typer.echo(f"error: {exc.message}", err=True)
        typer.echo("  (set SF_DEBUG=1 for the full traceback)", err=True)
        raise typer.Exit(2) from exc
    configure_logging(
        config.logging.level,
        json_logs=config.logging.json_logs,
        log_dir=config.logs_dir,
        owner=owns_log,
        max_bytes=config.logging.file_max_mb * MB,
        backup_count=config.logging.file_backups,
    )
    return config


@app.command()
def serve(
    config_path: Path | None = typer.Option(None, "--config", "-c", help="Path to config.yaml"),
    host: str | None = typer.Option(None, help="Override server.host"),
    port: int | None = typer.Option(None, help="Override server.port"),
    no_gui: bool = typer.Option(False, "--no-gui", help="Do not start the web GUI"),
    no_watchdog: bool = typer.Option(
        False, "--no-watchdog", help="Do not spawn the recovery watchdog sidecar"
    ),
    open_gui: bool = typer.Option(
        False, "--open", help="Open the control panel in your browser once it is up"
    ),
) -> None:
    """Run the gateway (and GUI + watchdog unless disabled)."""
    config = _load(config_path, owns_log=True)
    if host:
        config.server.host = host
    if port:
        config.server.port = port
    if no_gui:
        config.gui.enabled = False
    if no_watchdog:
        config.watchdog.enabled = False

    _preflight_ports(config)
    _apply_login_reset(config)
    _enforce_security_start(config)
    from studioforge.netports import server_loop_factory

    exit_code = asyncio.run(
        _serve_and_leave(config, open_gui=open_gui), loop_factory=server_loop_factory()
    )
    if exit_code:
        # A restart the server left to whoever launched it (D28): the tray
        # reads EXIT_RESTART_REQUESTED and respawns without counting a crash.
        raise typer.Exit(exit_code)


#: Seconds a finished server waits for its worker threads before it ends without them.
THREAD_GRACE_S = 5.0


async def _serve_and_leave(config: Config, *, open_gui: bool) -> int:
    """Run the server; once it is down, end the process whatever its threads are doing.

    Everything is closed by then, but ``asyncio.run`` and the interpreter both join
    every pool thread: one that hashes a finished download, or that hangs in a dead
    driver or drive, kept the process there for minutes or for good, with its ports
    closed. The tray waits for that exit before it starts the server again.
    """
    exit_code = 1
    try:
        exit_code = await _serve(config, open_gui=open_gui)
        return exit_code
    finally:
        threading.Thread(
            target=_leave_after, args=(exit_code, asyncio.get_running_loop()), daemon=True
        ).start()


def _leave_after(exit_code: int, loop: asyncio.AbstractEventLoop) -> None:
    deadline = time.monotonic() + THREAD_GRACE_S
    while time.monotonic() < deadline:
        if loop.is_closed():
            return  # asyncio.run has joined the threads: the ordinary way out
        time.sleep(0.05)
    log.warning("leaving with a worker thread still busy", exit_code=exit_code)
    logging.shutdown()
    os._exit(exit_code)


def _apply_login_reset(config: Config) -> None:
    """Consume ``<data>/RESET_LOGIN`` if it is there (D81): the lockout recovery.

    Runs once per start, here and nowhere else -- no route, tool or watcher reads
    the sentinel, so it cannot be triggered over the network. It never stops the
    server from starting: a reset that fails says why and the boot goes on.
    """
    from studioforge.login_reset import apply_sentinel, sentinel_path

    path = sentinel_path(config.data_dir)
    if not path.exists() and not path.is_symlink():
        return
    from studioforge.core.accounts import AccountStore
    from studioforge.db import Database

    try:
        db = Database(config.db_path)
        try:
            db.migrate_with_recovery()
            result = apply_sentinel(
                config.data_dir,
                AccountStore(
                    db,
                    config.data_dir,
                    min_password_length=config.server.min_password_length,
                ),
            )
        finally:
            db.close()
    except Exception as exc:  # noqa: BLE001 - recovery must never be the reason a boot fails
        log.error("RESET_LOGIN was not applied", error=str(exc))
        _console(f"error: RESET_LOGIN was not applied: {exc}", err=True)
        return
    if result is not None:
        from studioforge.auditlog import AuditLog

        AuditLog(config.logs_dir).record(
            actor="server",
            action="login.reset",
            target=result.username or "",
            result="ok" if result.applied else "denied",
            surface="internal",
        )
        _console(result.describe(), err=not result.applied)


def _enforce_security_start(config: Config) -> None:
    """Refuse to start unsafe or broken: the bind rule, then the TLS settings.

    * A listener reachable from the network with no owner account and no admin
      key is not started (``auth_required_for_remote_bind``): the message names
      the services and the two commands that fix it, and the exit code
      (:data:`~studioforge.core.ports.EXIT_AUTH_REQUIRED`) tells the tray this is
      not a crash to respawn.
    * ``server.tls`` that cannot be honoured (a missing certificate file) stops
      the start with ``invalid_tls_config`` instead of silently serving plain HTTP.
    """
    from studioforge.api.auth import check_bind_rule
    from studioforge.core.accounts import AccountStore
    from studioforge.core.ports import EXIT_AUTH_REQUIRED
    from studioforge.db import Database

    db = Database(config.db_path)
    try:
        db.migrate_with_recovery()
        check_bind_rule(config, AccountStore(db, config.data_dir))
    except AuthError as exc:
        log.error("refusing to start", code=exc.code, error=exc.message)
        _console(f"error: {exc.message}", err=True)
        raise typer.Exit(EXIT_AUTH_REQUIRED) from exc
    finally:
        db.close()
    try:
        resolve_tls(config)
    except TlsError as exc:
        problem = ConfigError(
            f"TLS is misconfigured: {exc}. Set server.tls.mode to off, self_signed or cert; with "
            "cert, point server.tls.cert_file and key_file at readable PEM files.",
            code="invalid_tls_config",
        )
        log.error("refusing to start", code=problem.code, error=problem.message)
        _console(f"error: {problem.message}", err=True)
        raise typer.Exit(2) from exc


def _stdout_is_a_terminal() -> bool:
    """Whether stdout is an interactive terminal (a human) rather than a log sink."""
    stream = sys.stdout
    try:
        return bool(stream is not None and stream.isatty())
    except (OSError, ValueError, AttributeError):  # closed, detached or dead stream
        return False


def _console(message: str, *, err: bool = False) -> None:
    """Write to the console, if this process still has a usable one.

    A banner is a courtesy to a human at a terminal. When there is no terminal
    it must be a no-op, never a fatal -- and it *was* fatal, in a way that left
    no traceback anywhere: the last log line was "management MCP mounted" and the
    process was simply gone.

    Two different windowless cases, and only one of them is safe by default:

    * ``sys.stdout is None`` (``pythonw.exe``). Measured on CPython 3.12 with
      click 8.4: ``print`` and ``typer.echo`` both no-op here. Safe *today*, and
      relied upon by nothing -- click has changed this behaviour across major
      versions and the app must not be one dependency bump from dying at
      startup.
    * The stream exists but is dead -- detached console, closed handle, a
      redirect whose far end went away. ``print`` raises
      ``ValueError: I/O operation on closed file`` and takes the process with
      it. This is the one that actually bites, and nothing in the stdlib guards
      it for us.
    """
    stream = sys.stderr if err else sys.stdout
    if stream is None:
        return
    try:
        stream.write(message + "\n")
        stream.flush()
    except (OSError, ValueError, AttributeError):  # closed, detached or dead stream
        return


def _drop_adoptable_watchdog(config: Config, conflicts: list[PortConflict]) -> list[PortConflict]:
    """Remove the watchdog port from ``conflicts`` when we can adopt its owner.

    See DECISIONS.md D21: exactly one watchdog exists per config and it outlives
    main-process restarts, so the watchdog restarting us finds its own port
    "busy" by design. Treating that as a startup conflict is what made a
    watchdog-driven restart impossible.
    """
    from studioforge.core.ports import inspect_running_watchdog

    if not any(c.role == "watchdog" for c in conflicts):
        return conflicts
    presence = inspect_running_watchdog(config)
    if not presence.adoptable:
        log.info("the watchdog port is taken and not adoptable", reason=presence.reason)
        return conflicts
    log.info(
        "adopting the watchdog already running for this config",
        port=config.watchdog.port,
        pid=presence.pid,
        uptime_s=presence.uptime_s,
    )
    return [c for c in conflicts if c.role != "watchdog"]


def _preflight_ports(config: Config) -> None:
    """Refuse to start on a busy port, with a sentence instead of a traceback.

    Runs before uvicorn so the failure names the port, the process holding it
    (LM Studio and another StudioForge are called out by name) and the fix --
    rather than surfacing as a bare ``OSError: [WinError 10048]`` from inside
    the server. See :mod:`studioforge.core.ports`.

    Two conflicts are *expected* rather than fatal, and both were previously
    fatal (DECISIONS.md D21): the watchdog we are about to adopt, and the ports
    still held by the process we were spawned to replace, which is exiting right
    now. Everything else still fails, with the same message as before.
    """
    from studioforge.core.ports import (
        ENV_RESPAWN_PARENT_PID,
        EXIT_PORT_CONFLICT,
        check_startup_ports,
        describe_conflicts,
        respawn_parent_pid,
        respawn_wait_s,
        wait_for_ports,
    )

    conflicts = _drop_adoptable_watchdog(config, check_startup_ports(config))
    parent = respawn_parent_pid()
    # Consume it. The variable is inherited by everything we spawn from here --
    # the watchdog, and through it every future replacement -- and a stale one
    # naming a pid that died days ago would make a genuine port conflict sit in
    # a 45-second wait before reporting itself. It describes one startup only.
    os.environ.pop(ENV_RESPAWN_PARENT_PID, None)
    if conflicts and parent is not None:
        timeout_s = respawn_wait_s()
        log.info(
            "waiting for the process being replaced to release its ports",
            parent_pid=parent,
            ports=[c.port for c in conflicts],
            timeout_s=timeout_s,
        )
        conflicts = wait_for_ports(conflicts, timeout_s)
        conflicts = _drop_adoptable_watchdog(config, conflicts)
        if not conflicts:
            log.info("the process being replaced released its ports", parent_pid=parent)
        else:
            log.error(
                "the process being replaced still holds its ports",
                parent_pid=parent,
                ports=[c.port for c in conflicts],
                waited_s=timeout_s,
            )
    if not conflicts:
        if parent is not None:
            _wait_for_data_dir(config, respawn_wait_s())
        return
    message = describe_conflicts(conflicts)
    log.error("startup port conflict", ports=[c.port for c in conflicts])
    _console(message, err=True)
    # The tray reads this code back: a port conflict is not a crash, and a
    # respawn cannot fix it (D28).
    raise typer.Exit(EXIT_PORT_CONFLICT)


def _wait_for_data_dir(config: Config, timeout_s: float) -> None:
    """Wait until the process being replaced has let go of the data directory.

    It closes its ports first and only then drains, unloads its models and releases
    the instance lock. A replacement that started in between found the ports free and
    the lock held, and ran as a *secondary* for as long as it lived: no idle unload,
    no downloads, no pinned models (D24). Running out of time changes nothing: the
    app then takes that same decision, and logs it.
    """
    from studioforge.core.instance_lock import InstanceLock

    lock = InstanceLock(config.data_dir)
    try:
        if not lock.acquire(blocking=True, timeout_s=timeout_s):
            log.error(
                "the process being replaced still owns the data directory", waited_s=timeout_s
            )
    except OSError:
        pass  # no working locks here; create_app says so
    finally:
        lock.release()


#: Seconds uvicorn waits for open connections at shutdown when no inference
#: request is in flight (D69 §18). Enough for an ordinary response already being
#: written to finish; what is left after that is idle by definition: an MCP
#: client's standing SSE stream, a browser tab's socket.io long-poll, a
#: keep-alive connection. On 2026-09-22 09:26:49 one of those held a restart for
#: the full 30 s ("Cancel 0 running task(s), timeout graceful shutdown
#: exceeded") with nothing in flight; the 09-04 and 09-10 restarts did the same.
IDLE_DRAIN_S = 2


def _inference_in_flight(api_state: Any) -> int | None:
    """Requests the model children are serving right now, or ``None`` if unknown.

    ``None`` is read as busy: a shutdown cut short on a guess could cut a
    stream, which is the one thing the full drain exists to protect.
    """
    supervisor = getattr(api_state, "supervisor", None)
    if supervisor is None:
        return 0  # no supervisor, no children, nothing to drain
    try:
        return sum(int(getattr(i, "active_requests", 0) or 0) for i in supervisor.list())
    except Exception:  # noqa: BLE001 - unknown means "drain fully"
        return None


def _draining_server_class() -> Any:
    """``uvicorn.Server`` whose shutdown drain fits the work in flight (D69 §18).

    Built lazily so importing this module does not import uvicorn.
    """
    import uvicorn

    class DrainingServer(uvicorn.Server):
        """Waits the full drain only while inference is in flight.

        uvicorn reads ``config.timeout_graceful_shutdown`` inside ``shutdown()``,
        so it is set there, from what is true at that moment. That covers every
        way in: a restart route flipping ``should_exit``, Ctrl+C, SIGTERM. Every
        restart route drains the models first (``manager.stop()``), so by then
        nothing is in flight and the drain is :data:`IDLE_DRAIN_S`. A shutdown
        that arrives mid-stream -- Ctrl+C, a service stop -- still gets the full
        ``server.drain_timeout_s``, read live because it can be changed while
        the server runs.
        """

        def __init__(
            self,
            config: uvicorn.Config,
            *,
            name: str,
            full_drain_s: Any,
            in_flight: Any,
        ) -> None:
            super().__init__(config)
            self.drain_name = name
            self._full_drain_s = full_drain_s
            self._in_flight = in_flight
            #: What the last shutdown decided, for the log line and the tests.
            self.drain_s: int | None = None

        async def shutdown(self, sockets: Any = None) -> None:
            # The decision is an optimisation and the shutdown is not: if
            # anything in it fails, uvicorn keeps the configured drain.
            with contextlib.suppress(Exception):
                busy = self._in_flight()
                full = max(0, int(self._full_drain_s()))
                drain = full if busy is None or busy > 0 else min(IDLE_DRAIN_S, full)
                self.config.timeout_graceful_shutdown = drain
                self.drain_s = drain
                log.info(
                    "draining connections before exit",
                    server=self.drain_name,
                    inference_in_flight=busy,
                    drain_s=drain,
                )
            await super().shutdown(sockets)

    return DrainingServer


async def _serve(config: Config, *, open_gui: bool = False) -> int:
    """Run the API (and GUI) servers until they stop; returns the exit code.

    ``0`` for an ordinary shutdown. Non-zero only when a request handler set
    ``state.exit_code`` before asking for shutdown -- today that is
    ``EXIT_RESTART_REQUESTED``, the tray-supervised restart (D28).
    """
    import uvicorn

    from studioforge.api.app import create_app

    api = create_app(config)
    servers: list[uvicorn.Server] = []
    tls = resolve_tls(config)
    ssl_kwargs: dict[str, Any] = dict(tls.uvicorn_kwargs()) if tls is not None else {}
    scheme = scheme_for(config)
    draining_server = _draining_server_class()

    def full_drain_s() -> float:
        return float(config.server.drain_timeout_s)

    # log_config=None on both servers: uvicorn's default dictConfig installs
    # its own handlers on sys.stderr/sys.stdout with propagate=False, outside
    # the hardened root handlers -- so under a dead console (see
    # configure_logging) uvicorn's own "Started server process" line could
    # still kill the process. Its loggers now propagate to the root instead.
    api_server = draining_server(
        uvicorn.Config(
            api,
            host=config.server.host,
            port=config.server.port,
            log_level=config.logging.level.lower(),
            log_config=None,
            access_log=False,
            # The identity middleware owns the Server header (D90); without
            # this uvicorn adds its own "Server: uvicorn" beside it.
            server_header=False,
            timeout_graceful_shutdown=int(config.server.drain_timeout_s),
            **ssl_kwargs,
        ),
        name="api",
        full_drain_s=full_drain_s,
        # The full drain only while a child is serving somebody (D69 §18).
        in_flight=lambda: _inference_in_flight(api.state),
    )
    servers.append(api_server)

    gui_server: uvicorn.Server | None = None
    if config.gui.enabled:
        try:
            from studioforge.gui.app import create_gui_app

            gui_app = create_gui_app(config, api_state=api.state)
            gui_server = draining_server(
                uvicorn.Config(
                    gui_app,
                    host=config.gui.host,
                    port=config.gui.port,
                    log_level="warning",
                    log_config=None,
                    access_log=False,
                    # Without this uvicorn waits for every NiceGUI websocket to
                    # close before it exits -- an unbounded wait, and because
                    # the GUI's signal handler is installed last it is the one
                    # that runs first on Ctrl+C, so a single wedged browser tab
                    # held the whole process (and the API's drain window never
                    # even started).
                    timeout_graceful_shutdown=int(config.server.drain_timeout_s),
                    **ssl_kwargs,
                ),
                name="gui",
                full_drain_s=full_drain_s,
                # Always the short drain: the panel's connections are browser
                # tabs, and nothing a click started runs in a request here --
                # GUI actions are tasks on the shared manager. This server is
                # what held the 09-10 03:31 and 09-22 09:26 restarts for 30 s:
                # the API side had shut its MCP sessions down within 3 s
                # (D69 §18).
                in_flight=lambda: 0,
            )
            servers.append(gui_server)
        except Exception as exc:
            # The GUI is a convenience; the API is the product. A GUI import
            # failure must never stop the server from serving inference.
            log.error("gui failed to start; continuing without it", error=str(exc))

    # Bind here rather than leaving it to uvicorn, which does not ask Windows
    # for exclusive use of the port. Before the watchdog starts, so a lost race
    # leaves nothing behind.
    from studioforge.core.ports import (
        EXIT_PORT_CONFLICT,
        describe_conflicts,
        port_conflict,
    )
    from studioforge.netports import bind_listeners, is_address_in_use

    listeners: list[list[socket.socket] | None] = []
    for server in servers:
        role = "server" if server is api_server else "gui"
        host, port = server.config.host, server.config.port
        try:
            listeners.append(bind_listeners(host, port))
        except OSError as exc:
            if not is_address_in_use(exc):
                listeners.append(None)  # not a clash: uvicorn reports it, as before
                continue
            for sock in (s for bound in listeners if bound for s in bound):
                sock.close()
            log.error("startup port conflict", ports=[port], error=str(exc))
            _console(describe_conflicts([port_conflict(role, host, port)]), err=True)
            return EXIT_PORT_CONFLICT

    watchdog_proc = _spawn_watchdog(config) if config.watchdog.enabled else None
    # The restart path needs to reach these: a process handing over to its own
    # replacement must leave the watchdog running (D21).
    api.state.watchdog_proc = watchdog_proc
    api.state.handing_over = False
    api.state.exit_code = 0

    def request_shutdown() -> None:
        """Stop both servers the way Ctrl+C does: graceful, then the lifespan.

        The restart routes used ``os.kill(os.getpid(), SIGINT)`` for this, which
        on Windows is not a signal at all -- ``os.kill`` with anything but the
        two CTRL events is ``TerminateProcess``, so the process died with exit
        code 2, no drain, no lifespan shutdown, and an exit code the tray read
        as a crash. Setting ``should_exit`` is what uvicorn's own signal
        handler does, on every platform.
        """
        for server in servers:
            server.should_exit = True

    api.state.request_shutdown = request_shutdown

    log.info(
        "studioforge starting",
        version=__version__,
        build=build_id(),
        api=f"{scheme}://{config.server.host}:{config.server.port}",
        gui=(f"{scheme}://{config.gui.host}:{config.gui.port}" if gui_server else "disabled"),
        watchdog=(
            f"{scheme}://{config.watchdog.host}:{config.watchdog.port}"
            if watchdog_proc
            else "disabled"
        ),
        tls=(tls.fingerprint_sha256 if tls is not None else "off"),
        models_dir=str(config.models.dir),
        data_dir=str(config.data_dir),
    )

    _log_mcp_banner(config)

    if open_gui and gui_server is not None:
        asyncio.create_task(_open_gui_when_ready(config), name="studioforge-open-gui")
    elif open_gui:
        log.warning("--open was requested but the GUI is disabled")

    # uvicorn reads the certificate pair under the same lock a regeneration
    # takes, so a pair rewritten by the watchdog starting beside us is never
    # read half-old (tlsutil.load_listeners).
    load_listeners(config, [getattr(server, "config", None) for server in servers])
    try:
        await asyncio.gather(
            *(server.serve(sockets=bound) for server, bound in zip(servers, listeners, strict=True))
        )
    finally:
        if watchdog_proc is not None and watchdog_proc.poll() is None:
            if getattr(api.state, "handing_over", False):
                # We are exiting so a replacement can take our place. Killing the
                # watchdog on the way out would leave the new process with no
                # supervisor and a port that frees a moment too late; the
                # replacement adopts this one instead (D21).
                log.info(
                    "leaving the watchdog running for the replacement process",
                    pid=watchdog_proc.pid,
                )
            else:
                with contextlib.suppress(Exception):
                    watchdog_proc.terminate()
                    watchdog_proc.wait(timeout=10)
    return int(getattr(api.state, "exit_code", 0) or 0)


def _log_mcp_banner(config: Config) -> None:
    """Print where the MCP endpoint is and the PIN needed to pair with it.

    The PIN is printed **deliberately** -- it is a LAN/tailnet pairing code
    whose entire purpose is to be read off this banner and typed into a client,
    in the way a Chromecast shows a code on the TV. It goes through
    ``_console`` (the human's stdout), not the logger: it *is* registered as a
    redacted secret, so the structured log line below shows it as
    ``***REDACTED***`` and a PIN embedded in any later logged string (a
    ``?pin=`` URL, an error) is scrubbed too. ``server.api_key`` remains the
    strong credential and is never printed anywhere.

    Tailscale is listed first because it is the address that keeps working: a
    tailnet IP survives a network change, where a LAN address silently stops
    resolving.
    """
    mcp = getattr(config, "mcp", None)
    if mcp is None or not mcp.enabled or not mcp.advertise:
        return

    from studioforge.core.netinfo import reachable_urls

    endpoints = reachable_urls(
        config.server.port, mcp.path, host=config.server.host, scheme=scheme_for(config)
    )
    if not endpoints:
        return

    log.info(
        "mcp endpoint",
        recommended=endpoints[0]["url"],
        pin=(mcp.pin if mcp.pin_required and mcp.pin else "not required"),
        alternatives=[e["url"] for e in endpoints[1:]],
    )
    lines = ["", "  MCP control plane", "  " + "-" * 44]
    for entry in endpoints:
        marker = "->" if entry is endpoints[0] else "  "
        lines.append(f"  {marker} {entry['url']}  ({entry['label']})")
    if mcp.pin_required and mcp.pin:
        if _stdout_is_a_terminal():
            lines.append(f"     PIN: {mcp.pin}    (header 'X-MCP-Pin', or bearer) - deprecated;")
        else:
            # Not a terminal: stdout is a container log, a journal or a file,
            # where a credential would persist. The panel's Integrations page
            # and GET /api/mcp/info (admin) show it.
            lines.append(
                "     PIN: set, not shown here (stdout is not a terminal; see the panel's "
                "Integrations page or GET /api/mcp/info) - deprecated;"
            )
        lines.append("          prefer a scoped key: studioforge keys create --scope admin")
    else:
        lines.append("     PIN: not required")
    lines.append("     ask the 'connection_info' tool for a direct LAN address")
    lines.append("")
    for line in lines:
        _console(line)


def _spawn_watchdog(config: Config) -> subprocess.Popen[bytes] | None:
    """Start the watchdog as a separate process, unless one is already running.

    Deliberately not a thread or task: its whole purpose is to stay responsive
    when this process is wedged, which an in-process server cannot do.

    Exactly one watchdog exists per config file, and it outlives us (D21). When
    the watchdog is the thing that restarted us it is still on its port, so
    spawning here would either fail to bind or -- worse -- succeed on a second
    port and give the deployment two supervisors with different ideas about
    which process is the server.
    """
    from studioforge.core.ports import inspect_running_watchdog

    presence = inspect_running_watchdog(config)
    if presence.adoptable:
        log.info(
            "adopted the running watchdog instead of starting a second one",
            port=config.watchdog.port,
            pid=presence.pid,
            uptime_s=presence.uptime_s,
        )
        return None
    try:
        creationflags = 0
        kwargs: dict[str, Any] = {}
        if os.name == "nt":
            creationflags = subprocess.CREATE_NEW_PROCESS_GROUP
            kwargs["creationflags"] = creationflags
        else:
            kwargs["start_new_session"] = True
        from studioforge.core.ports import env_without_supervisor

        return subprocess.Popen(
            [sys.executable, "-m", "studioforge.watchdog", "--config", str(config.config_path)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            # The tray's SF_SUPERVISOR describes US, not the watchdog or the
            # replacements it spawns (D28); a replacement that inherited it
            # exited 75 into the void on its next restart.
            env=env_without_supervisor(),
            **kwargs,
        )
    except Exception as exc:
        log.error("could not spawn watchdog sidecar", error=str(exc))
        return None


def gui_url(config: Config) -> str:
    """Browsable URL for the control panel.

    ``gui.host`` is a *bind* address and is usually ``0.0.0.0``, which no
    browser can open -- so a wildcard bind is reported as loopback.
    """
    host = config.gui.host
    if host in {"0.0.0.0", "::", ""}:
        host = "127.0.0.1"
    return f"{scheme_for(config)}://{host}:{config.gui.port}/"


async def _gui_is_up(config: Config, *, timeout_s: float = 120.0) -> bool:
    """Poll the GUI until it answers, so we never open a dead tab."""
    import httpx

    url = gui_url(config)
    deadline = asyncio.get_running_loop().time() + timeout_s
    while asyncio.get_running_loop().time() < deadline:
        try:
            # https here is our own panel on this machine (server.tls): nothing to verify.
            async with httpx.AsyncClient(
                timeout=2.0, verify=scheme_for(config) == "http"
            ) as client:
                response = await client.get(url, follow_redirects=False)
            # A redirect to /login still means the GUI is serving.
            if response.status_code < 500:
                return True
        except Exception:
            pass
        await asyncio.sleep(0.5)
    return False


async def _open_gui_when_ready(config: Config) -> None:
    import webbrowser

    if not await _gui_is_up(config):
        log.warning("gui did not come up in time; not opening a browser", url=gui_url(config))
        return
    url = gui_url(config)
    log.info("opening control panel", url=url)
    try:
        webbrowser.open(url)
    except Exception as exc:  # pragma: no cover - platform dependent
        log.warning("could not open a browser", error=str(exc), url=url)


@app.command("gui")
def gui_cmd(
    config_path: Path | None = typer.Option(None, "--config", "-c"),
    print_only: bool = typer.Option(False, "--print", help="Print the URL, do not open"),
    wait: bool = typer.Option(False, "--wait", help="Wait for the GUI to come up first"),
) -> None:
    """Open the control panel of a running server in your browser."""
    import webbrowser

    config = _load(config_path)
    url = gui_url(config)
    if print_only:
        typer.echo(url)
        return
    if wait and not asyncio.run(_gui_is_up(config)):
        typer.echo(f"the GUI at {url} is not responding; is the server running?", err=True)
        raise typer.Exit(4)
    typer.echo(url)
    if not webbrowser.open(url):
        typer.echo("could not open a browser; paste the URL above", err=True)
        raise typer.Exit(1)


@app.command()
def scan(
    config_path: Path | None = typer.Option(None, "--config", "-c"),
    force: bool = typer.Option(False, "--force", help="Ignore the metadata cache"),
) -> None:
    """Scan the model directories and print what was found."""
    from studioforge.core.registry import Registry
    from studioforge.db import Database

    config = _load(config_path)
    config.ensure_dirs()
    db = Database(config.db_path)
    db.migrate()
    registry = Registry(config, db)
    result = registry.scan(force=force)
    typer.echo(
        f"scanned in {result.duration_s:.2f}s: "
        f"{len(result.added)} added, {len(result.removed)} removed, "
        f"{result.unchanged} unchanged, {len(result.errors)} errors"
    )
    for path, error in result.errors:
        typer.echo(f"  ERROR {path}: {error}")
    for record in registry.all():
        flags = "".join(
            [
                "V" if record.capabilities.vision else "-",
                "T" if record.capabilities.tools else "-",
                "M" if record.capabilities.multi_part else "-",
            ]
        )
        typer.echo(
            f"  {record.id:<70} {record.kind:<6} {record.quant:<9} "
            f"{record.size_bytes / 2**30:6.1f} GiB {flags}"
        )
    db.close()


def _registry_records(config: Config) -> list[Any]:
    """Every model record, for the extra-flags sweep. ``[]`` when unavailable.

    The CLI has no long-lived object graph, and an engine update must not fail
    because the registry could not be opened -- the sweep is a warning pass, so
    "could not check" degrades to "checked nothing" with a line saying so.
    """
    if not config.db_path.exists():
        return []
    try:
        from studioforge.core.registry import Registry
        from studioforge.db import Database

        db = Database(config.db_path)
        try:
            return list(Registry(config, db).all())
        finally:
            db.close()
    except Exception as exc:  # noqa: BLE001 - a warning pass must not break the update
        typer.echo(f"  (could not read the model registry to re-check saved flags: {exc})")
        return []


async def _activate_and_pin(manager: Any, config: Config, tag: str) -> None:
    """Activate ``tag``, pin it, and re-check every saved extra-flags string.

    The three steps that D49-5 keeps together everywhere: ``active.json`` is
    what loads read, ``engine.pinned_tag`` is what survives a restart, and the
    sweep (D49-6) is the only thing that notices a flag the new build no longer
    honours -- llama-server ignores what it does not recognise, so nothing else
    ever would.
    """
    await manager.activate(tag)
    config.engine.pinned_tag = tag
    config.save()
    typer.echo(f"engine {tag} is now active and pinned in {config.config_path}")
    offenders = await manager.revalidate_extra_flags(tag, _registry_records(config))
    for entry in offenders:
        typer.echo(f"  WARNING {entry['model_id']}: {'; '.join(entry['errors'])}")
    if offenders:
        typer.echo(
            "  those flags are saved per model and llama-server would ignore them "
            "silently; fix them in the Models tab"
        )
    typer.echo(
        "running instances keep their current engine; reload a model (Dashboard -> "
        "Restart engines) to pick up the new one"
    )


def _engine_records(manager: Any) -> list[dict[str, Any]]:
    from studioforge.core.engine import engine_record

    return [engine_record(entry) for entry in manager.installed()]


def _smoke_cell(result: str) -> str:
    """The table spelling of ``smoke_result`` (the JSON keeps the full string)."""
    from studioforge.core.engine import SMOKE_BINARY_ONLY

    return "binary-only" if result == SMOKE_BINARY_ONLY else result


def _print_engines(manager: Any) -> None:
    """The installed-engine table: backend, checksum verdict, smoke result, install date."""
    records = _engine_records(manager)
    if not records:
        typer.echo("no engines installed")
        return
    typer.echo(
        f"   {'TAG':<16} {'BACKEND':<8} {'VARIANT':<14} {'VERIFIED':<9} {'SMOKE':<11} INSTALLED"
    )
    for record in records:
        marker = "*" if record["active"] else " "
        verified = record["verified"]
        by = str(record.get("verified_by") or "")
        if verified is None:
            shown = "unknown"
        elif verified:
            shown = "yes"
        elif by.startswith("source-build"):
            shown = "source"
        else:
            shown = "NO"
        installed = time.strftime("%Y-%m-%d", time.localtime(record["installed_at"]))
        typer.echo(
            f" {marker} {record['tag']:<16} {record['backend']:<8} {record['variant']:<14} "
            f"{shown:<9} {_smoke_cell(record['smoke_result']):<11} {installed}"
        )
        for warning in record["warnings"]:
            typer.echo(f"     ! {warning}")


async def _engine_run(
    config: Config,
    manager: Any,
    *,
    install: str | None = None,
    activate: str | None = None,
    activate_after_install: bool = False,
    smoke_test: bool = False,
    check: bool = False,
    update: bool = False,
    list_releases: bool = False,
) -> None:
    """The body of ``studioforge engine`` and of ``engine install|update``."""
    from studioforge.core.engine import describe_release_filter, describe_stable_channel

    if list_releases:
        tags = await manager.list_releases(limit=20)
        typer.echo(" ".join(tags) or "no installable releases were returned")
        # A list that silently differs from GitHub's front page has to say
        # so, and say by how much: "none" and "all 100 were filtered" are
        # very different problems (D49-3).
        summary = describe_release_filter(getattr(manager, "last_release_scan", None))
        note = (
            "drafts and non-bNNNN tags are hidden; prereleases are NOT, "
            "because upstream tags ordinary builds that way"
        )
        typer.echo(f"({summary}; {note})" if summary else f"({note})")
        return
    if activate:
        await _activate_and_pin(manager, config, activate)
        return
    if check or update:
        status = await manager.check_update(limit=10)
        latest = status["latest"]
        # The ACTIVE tag, not the pin: active.json wins at load time, so
        # comparing against the pin can report an update for a build that is
        # not the one running.
        current = status["current"]
        variant = status.get("latest_variant")
        suffix = f" ({variant})" if variant else ""
        typer.echo(f"active: {current}    newest installable: {latest or 'none'}{suffix}")
        # D62: the stable channel beside the newest build, and which of the
        # two this box follows -- the target of --update is the channel's.
        # A payload from before the channel existed (no ``recommended_tag``
        # key at all) recommends what it always did: ``latest``. A present
        # ``None`` is the stable channel saying it has nothing to offer.
        channel = status.get("update_channel") or "latest"
        has_verdict = "recommended_tag" in status
        target = status["recommended_tag"] if has_verdict else latest
        target_variant = status.get("recommended_variant") if has_verdict else variant
        target_suffix = f" ({target_variant})" if target_variant else ""
        recommended = status["update_recommended"] if has_verdict else status["update_available"]
        stable_text = describe_stable_channel(status)
        if stable_text:
            typer.echo(f"  stable channel: {stable_text}")
        typer.echo(
            f"  engine.update_channel: {channel} -> recommended: {target or 'none'}{target_suffix}"
        )
        filtered_line = status.get("filter_summary")
        if filtered_line:
            typer.echo(f"  {filtered_line}")
        for entry in status.get("skipped") or []:
            typer.echo(f"  skipped {entry['tag']}: {entry['reason']}")
        if target is None:
            typer.echo(
                f"no llama.cpp release on the {channel} channel offers a build this "
                "box can install",
                err=True,
            )
            raise typer.Exit(1)
        if not recommended:
            typer.echo(f"already on the newest {channel} release")
            if not smoke_test:
                return
        elif check:
            typer.echo(f"run 'studioforge engine --update' to move to {target}")
            return
        else:
            # Install, smoke-test, and only THEN activate and pin (D49-4).
            # The old order installed *and activated* in one call and ran
            # the smoke test afterwards, so this branch printed "keeping
            # b10425" while active.json already said b10488 -- the failed
            # build was live, and the message said the opposite.
            typer.echo(f"installing {target} (not activating it yet) ...")
            info = await manager.install(target, activate=False)
            ok, result, detail = await manager.smoke_check(info.tag)
            if not ok:
                typer.echo(
                    f"smoke test FAILED for {target}; keeping {current} active. "
                    f"{target} stays installed but unused -- 'studioforge engine "
                    f"--activate {target}' would switch to it anyway.\n{detail}"
                )
                raise typer.Exit(1)
            if result != "passed":
                typer.echo(f"smoke test: {result} -- {detail}")
            await _activate_and_pin(manager, config, info.tag)
    if install:
        info = await manager.install(install, activate=activate_after_install)
        typer.echo(f"installed {info.tag} ({info.variant}) at {info.path}")
        if activate_after_install:
            await _activate_and_pin(manager, config, info.tag)
        else:
            typer.echo(
                f"the active engine is unchanged; run 'studioforge engine "
                f"--activate {info.tag}' to switch to it"
            )
    else:
        info = await manager.ensure_engine()
        typer.echo(f"active engine: {info.tag} ({info.variant})")
    _print_engines(manager)
    if smoke_test:
        ok, result, detail = await manager.smoke_check(info.tag)
        verdict = "PASS" if ok and result == "passed" else ("PASS (binary-only)" if ok else "FAIL")
        typer.echo(f"smoke test: {verdict}\n{detail}")


engine_app = typer.Typer(
    help="Inspect, install, activate or update llama.cpp engine builds.",
    invoke_without_command=True,
    no_args_is_help=False,
    add_completion=False,
)
app.add_typer(engine_app, name="engine")


@engine_app.callback()
def engine_cmd(
    ctx: typer.Context,
    config_path: Path | None = typer.Option(None, "--config", "-c"),
    install: str | None = typer.Option(None, help="Install a specific llama.cpp tag"),
    activate: str | None = typer.Option(
        None, "--activate", help="Make an installed build the live engine and pin it"
    ),
    activate_after_install: bool = typer.Option(
        False,
        "--activate-after-install",
        help="With --install: activate and pin the build once it is installed",
    ),
    smoke_test: bool = typer.Option(False, "--smoke-test", help="Smoke-test the active engine"),
    check: bool = typer.Option(False, "--check", help="Report the newest release, install nothing"),
    update: bool = typer.Option(
        False, "--update", help="Install the newest llama.cpp release and make it the default"
    ),
    list_releases: bool = typer.Option(
        False, "--list", help="List the installable llama.cpp release tags and exit"
    ),
) -> None:
    """Inspect, install, activate or update llama.cpp engine builds.

    Subcommands: `engine list` (installed engines with backend, checksum and
    smoke-test status), `engine install TAG`, `engine update`, `engine select`
    and `engine benchmark`. The flags below are the original single-command
    interface and keep working.

    Installing and activating are separate (D49-4): `--install` unpacks a
    build and leaves the live engine alone, `--activate` switches to one that
    is already installed, and `--update` does both in the only safe order --
    install, smoke-test, and activate only if the test passed.
    """
    if ctx.invoked_subcommand is not None:
        return
    from studioforge.core.engine import EngineManager

    config = _load(config_path)
    config.ensure_dirs()
    manager = EngineManager(config, probe=_engine_probe(config))
    asyncio.run(
        _engine_run(
            config,
            manager,
            install=install,
            activate=activate,
            activate_after_install=activate_after_install,
            smoke_test=smoke_test,
            check=check,
            update=update,
            list_releases=list_releases,
        )
    )


def _engine_probe(config: Config) -> Any:
    from studioforge.core.gpu import probe_for_config

    return probe_for_config(config)


@engine_app.command("list")
def engine_list_cmd(
    config_path: Path | None = typer.Option(None, "--config", "-c"),
    as_json: bool = typer.Option(False, "--json", help="Print the records as JSON"),
) -> None:
    """List installed engines: backend, checksum verification, smoke test, install date.

    Read-only: nothing is downloaded, installed or started. VERIFIED is `yes`
    (archive matched a published SHA-256), `NO` (installed without one -- see
    the warning under the row), `source` (compiled locally) or `unknown`
    (installed before checksums were recorded).
    """
    import json

    from studioforge.core.engine import EngineManager

    config = _load(config_path)
    manager = EngineManager(config)
    if as_json:
        typer.echo(json.dumps(_engine_records(manager), indent=2))
        return
    _print_engines(manager)


@engine_app.command("install")
def engine_install_cmd(
    tag: str = typer.Argument(..., help="llama.cpp release tag, e.g. b10425"),
    config_path: Path | None = typer.Option(None, "--config", "-c"),
    activate: bool = typer.Option(
        False, "--activate", help="Make it the live engine and pin it once installed"
    ),
) -> None:
    """Install one llama.cpp build for the detected GPU backend (does not switch to it)."""
    from studioforge.core.engine import EngineManager

    config = _load(config_path)
    config.ensure_dirs()
    manager = EngineManager(config, probe=_engine_probe(config))
    asyncio.run(_engine_run(config, manager, install=tag, activate_after_install=activate))


@engine_app.command("update")
def engine_update_cmd(
    config_path: Path | None = typer.Option(None, "--config", "-c"),
    check: bool = typer.Option(False, "--check", help="Report the newest release, install nothing"),
) -> None:
    """Install the newest release on the configured channel, smoke-test it, then activate it."""
    from studioforge.core.engine import EngineManager

    config = _load(config_path)
    config.ensure_dirs()
    manager = EngineManager(config, probe=_engine_probe(config))
    asyncio.run(_engine_run(config, manager, check=check, update=not check))


@engine_app.command("select")
def engine_select_cmd(
    config_path: Path | None = typer.Option(None, "--config", "-c"),
    preference: str | None = typer.Option(
        None,
        "--preference",
        help="balanced | fastest_replies | fastest_long_prompts (default: engine.preference)",
    ),
) -> None:
    """Show which backend the cached benchmark results recommend per GPU.

    Read-only. Results come from `engine benchmark`; with none cached this
    says so and recommends nothing.
    """
    from studioforge.core.backend_select import BackendBenchCache, select_backend_per_gpu

    config = _load(config_path)
    chosen = preference or config.engine.preference
    cache = BackendBenchCache.for_engines_dir(config.engines_dir)
    try:
        picks = select_backend_per_gpu(cache.results(), chosen)
    except ValueError as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(2) from exc
    if not picks:
        typer.echo(
            "no benchmark results cached: run `studioforge engine benchmark --model <gguf> --yes`"
        )
        return
    for gpu, pick in picks.items():
        typer.echo(f"{gpu}: {pick.reason}")


@engine_app.command("benchmark")
def engine_benchmark_cmd(
    model: Path = typer.Option(..., "--model", help="A GGUF that fits the GPU entirely"),
    config_path: Path | None = typer.Option(None, "--config", "-c"),
    device: str | None = typer.Option(
        None, "--device", help="llama.cpp device name (see `llama-server --list-devices`)"
    ),
    model_class: str = typer.Option("", "--model-class", help="Label stored with the result"),
    yes: bool = typer.Option(
        False, "--yes", help="Confirm: this loads the model onto the GPU and runs llama-bench"
    ),
) -> None:
    """Measure pp512 / tg128 for the ACTIVE engine on this box and cache the result.

    SPAWNS llama-bench ON THE GPU for up to several minutes, so it needs
    --yes. Stop the models you care about first. STRICT_GPU applies
    (-ngl 999). Nothing else in StudioForge ever runs this.
    """
    from studioforge.core.backend_bench import (
        describe,
        find_bench_binary,
        run_backend_benchmark,
    )
    from studioforge.core.backend_select import BackendBenchCache
    from studioforge.core.engine import EngineError, EngineManager

    if not yes:
        typer.echo(
            "refusing to run: this loads the model onto the GPU and saturates it. "
            "Re-run with --yes.",
            err=True,
        )
        raise typer.Exit(2)
    config = _load(config_path)
    manager = EngineManager(config, probe=_engine_probe(config))
    info = manager.active()
    if info is None:
        typer.echo("error: no engine installed (`studioforge engine install <tag>`)", err=True)
        raise typer.Exit(1)
    binary = find_bench_binary(info.server_binary)
    if binary is None:
        typer.echo(
            f"error: engine {info.tag} ships no llama-bench (a source build compiles only "
            "llama-server); install a prebuilt engine to benchmark",
            err=True,
        )
        raise typer.Exit(1)
    gpus = manager._gpus()
    gpu_key = (gpus[0].gfx_target or gpus[0].name) if gpus else "unknown"

    async def go() -> Any:
        return await run_backend_benchmark(
            binary,
            model,
            backend=info.backend or "unknown",
            gpu=gpu_key,
            engine_tag=info.tag,
            model_class=model_class,
            device=device,
            confirm=True,
        )

    try:
        result = asyncio.run(go())
    except EngineError as exc:
        typer.echo(f"error: {exc.message}", err=True)
        raise typer.Exit(1) from exc
    BackendBenchCache.for_engines_dir(config.engines_dir).put(result)
    typer.echo(f"cached: {describe(result)}")


config_app = typer.Typer(
    help="Print the effective configuration (secrets redacted), or check config.yaml.",
    invoke_without_command=True,
    add_completion=False,
)
app.add_typer(config_app, name="config")


@config_app.callback()
def config_cmd(
    ctx: typer.Context,
    config_path: Path | None = typer.Option(None, "--config", "-c"),
    show_path: bool = typer.Option(False, "--path", help="Print the config file path only"),
) -> None:
    """Print the effective configuration (secrets redacted).

    ``config check`` validates ``config.yaml`` without starting anything.
    """
    if ctx.invoked_subcommand is not None:
        ctx.obj = config_path  # `config --config X check` must honour X
        return
    import yaml

    from studioforge.api.auth import redact_config_dict

    located = cli_commands.locate_install(config_path)
    if show_path:
        typer.echo(str(find_config_path(located.config_path)))
        return
    config = _load(located.config_path)
    data = redact_config_dict(config.to_yaml_dict())
    typer.echo(f"# {config.config_path}")
    typer.echo(yaml.safe_dump(data, sort_keys=False))


@config_app.command("check")
def config_check_cmd(
    ctx: typer.Context,
    config_path: Path | None = typer.Option(None, "--config", "-c", help="Path to config.yaml"),
) -> None:
    """Validate config.yaml the way `serve` will load it; name every key that is wrong.

    Writes nothing and starts nothing. Exit 0 when it loads (or is missing), else 1.
    """
    from studioforge.config import check_config_file

    located = cli_commands.locate_install(config_path or ctx.obj)
    result = check_config_file(located.config_path)
    typer.echo(f"studioforge: checking {result.path} (from {located.source})", err=True)
    if not result.exists:
        typer.echo("No config.yaml yet: the defaults apply and the first start writes one.")
        return
    if result.warnings:
        typer.echo(f"Worth a look ({len(result.warnings)}):")
        for key, reason in result.warnings:
            typer.echo(f"  {key}: {reason}")
        typer.echo("")
    if result.ok:
        typer.echo("OK: config.yaml loads cleanly.")
        return
    typer.echo(
        f"INVALID: `studioforge serve` will refuse to start ({len(result.problems)} problem(s)):"
    )
    for key, reason in result.problems:
        typer.echo(f"  {key}: {reason}")
    typer.echo("")
    typer.echo(f"Fix: edit {result.path} and correct the key(s) above, then run this again.")
    if result.backup is not None:
        typer.echo(f"The previous save is {result.backup}; copying it over config.yaml also works.")
    raise typer.Exit(1)


@app.command("open")
def open_link(
    url: str = typer.Argument(..., help="A studioforge:// or lmstudio:// deep link"),
    config_path: Path | None = typer.Option(None, "--config", "-c"),
    print_only: bool = typer.Option(False, "--print", help="Print the URL, do not open"),
) -> None:
    """Handle a deep link from HuggingFace's "Use this model" button.

    HuggingFace emits ``lmstudio://open_from_hf?model=<owner>/<repo>``; this
    resolves it to the StudioForge GUI's Download tab with that repo's quant
    picker open.
    """
    from studioforge.core.protocol import gui_url_for, open_in_browser, parse_deep_link

    config = _load(config_path)
    link = parse_deep_link(url)
    target = gui_url_for(link, config)
    typer.echo(target)
    if not print_only and not open_in_browser(target):
        typer.echo("could not open a browser; paste the URL above", err=True)
        raise typer.Exit(1)


@app.command("protocol")
def protocol_cmd(
    action: str = typer.Argument("status", help="status | register | unregister"),
    config_path: Path | None = typer.Option(None, "--config", "-c"),
    takeover_lmstudio: bool = typer.Option(
        False,
        "--takeover-lmstudio",
        help=(
            "Also claim lmstudio:// so HuggingFace's LM Studio button opens "
            "StudioForge. Reversible: the previous handler is backed up and "
            "restored by 'protocol unregister'."
        ),
    ),
) -> None:
    """Register StudioForge as a URL-scheme handler for model deep links."""
    import json as _json

    from studioforge.core import protocol

    config = _load(config_path)
    config.ensure_dirs()
    if action == "status":
        typer.echo(_json.dumps(protocol.status(config), indent=2))
        return
    if action == "register":
        result = protocol.register(config, takeover_lmstudio=takeover_lmstudio)
        typer.echo(_json.dumps(result, indent=2))
        if takeover_lmstudio:
            typer.echo(
                "\nlmstudio:// now opens StudioForge. Run "
                "'studioforge protocol unregister' to give it back to LM Studio."
            )
        return
    if action == "unregister":
        typer.echo(_json.dumps(protocol.unregister(config), indent=2))
        return
    typer.echo(f"unknown action {action!r}; expected status|register|unregister", err=True)
    raise typer.Exit(2)


@app.command("autostart")
def autostart_cmd(
    action: str = typer.Argument("status", help="status | enable | disable"),
    config_path: Path | None = typer.Option(None, "--config", "-c"),
    open_gui: bool = typer.Option(
        False, "--open", help="Also open the control panel when it starts at login"
    ),
    tray: bool = typer.Option(
        False,
        "--tray",
        help="Start the system tray at login, which brings the server up with it (Windows)",
    ),
) -> None:
    """Start StudioForge automatically when you log in."""
    from studioforge.core import autostart

    config = _load(config_path)
    config.ensure_dirs()
    if action == "status":
        typer.echo(autostart.status(config).describe())
        return
    if action == "enable":
        result = autostart.enable(config, open_gui=open_gui, tray=tray)
        typer.echo(result.describe())
        typer.echo("run 'studioforge autostart disable' to undo")
        return
    if action == "disable":
        typer.echo(autostart.disable(config).describe())
        return
    typer.echo(f"unknown action {action!r}; expected status|enable|disable", err=True)
    raise typer.Exit(2)


@app.command("tray")
def tray_cmd(
    config_path: Path | None = typer.Option(None, "--config", "-c"),
) -> None:
    """Run the system-tray app, which supervises the server for you."""
    if os.name != "nt":
        # The tray is a Windows feature: pystray's Linux backends need a
        # display and a GTK/X stack that a server box does not have, and the
        # import itself crashed on a headless Linux host (WP17 F7). The Linux
        # mechanism is the systemd user unit; say so instead of tracebacking.
        typer.echo(
            "error: the system tray is Windows-only. On Linux use the systemd units in "
            "deploy/ (see deploy/README.md) or run `studioforge serve` directly.",
            err=True,
        )
        raise typer.Exit(2)
    config = _load(config_path)
    config.ensure_dirs()
    try:
        from studioforge.tray.tray_app import main as tray_main
    except ImportError as exc:
        from studioforge.tray import MISSING_PYSTRAY_HINT

        typer.echo(f"{MISSING_PYSTRAY_HINT}\n  (import failed: {exc})", err=True)
        raise typer.Exit(5) from exc
    raise typer.Exit(tray_main(config))


@app.command("capabilities")
def capabilities_cmd(
    config_path: Path | None = typer.Option(None, "--config", "-c"),
    check_update: bool = typer.Option(
        False, "--check-update", help="Ask GitHub for a newer engine"
    ),
    show_architectures: bool = typer.Option(
        False, "--architectures", help="List every supported architecture"
    ),
) -> None:
    """Show the backend, what it can run, and what your hardware allows."""
    from studioforge.core.capabilities import build_report, format_bytes
    from studioforge.core.engine import EngineManager
    from studioforge.core.gpu import probe_for_config
    from studioforge.core.registry import Registry
    from studioforge.db import Database

    config = _load(config_path)
    config.ensure_dirs()
    db = Database(config.db_path)
    db.migrate()
    registry = Registry(config, db)
    registry.scan()
    probe = probe_for_config(config)
    report = build_report(
        config,
        gpus=probe.list_gpus(),
        records=registry.all(),
        engine_manager=EngineManager(config, probe=probe),
        probe=probe,
    )
    engine, hardware, library = report.engine, report.hardware, report.library

    typer.echo("")
    typer.echo("BACKEND")
    typer.echo(f"  engine          {engine.tag}  ({engine.variant})")
    if engine.version_string:
        typer.echo(f"  build           {engine.version_string}")
    typer.echo(f"  smoke tested    {'yes' if engine.smoke_tested else 'NO'}")
    typer.echo(
        f"  supports        {len(engine.architectures)} architectures, "
        f"{len(engine.quant_types)} quantizations"
    )
    typer.echo(f"  list source     {engine.source} ({engine.source_detail})")

    # What THIS BINARY advertises, as opposed to what the project supports at
    # the pinned tag. StudioForge refuses to pass a flag a build does not
    # declare (D2/D38), so "what does it declare?" is an operator question.
    from studioforge.core.capabilities import engine_feature_rows

    typer.echo("")
    typer.echo("ENGINE FEATURES")
    if not engine.features.get("known"):
        typer.echo("  the engine's --help could not be read; no optional flags will be passed")
    for row in engine_feature_rows(engine.features):
        typer.echo(f"  {row['name']:<20} {row['value']}")

    typer.echo("")
    typer.echo("HARDWARE")
    for gpu in hardware.gpus:
        typer.echo(
            f"  CUDA{gpu['index']}  {gpu['name']:<26} "
            f"{gpu['total_bytes'] / 2**30:5.0f} GiB  cc {gpu['compute_capability']}"
        )
    typer.echo(f"  driver          {hardware.driver_version} (CUDA {hardware.cuda_driver_version})")
    typer.echo(
        f"  usable now      {format_bytes(hardware.usable_largest_bytes)} on the largest GPU, "
        f"{format_bytes(hardware.usable_total_bytes)} across all"
    )

    typer.echo("")
    typer.echo("WHAT YOU CAN RUN")
    sizing = library["sizing"]
    typer.echo(f"  {sizing['fits_one_gpu']} of your {library['model_count']} models fit on one GPU")
    typer.echo(f"  {sizing['needs_multiple_gpus']} need a multi-GPU split")
    typer.echo(f"  {sizing['too_big']} are too big for this box")
    typer.echo(f"  ({sizing['note']})")
    caps = library["capabilities"]
    typer.echo(
        f"  features in your library: vision {caps['vision']}, tools {caps['tools']}, "
        f"thinking {caps['thinking']}, embedding {caps['embedding']}, "
        f"multi-part {caps['multi_part']}"
    )
    unsupported = library["unsupported_by_engine"]
    advisory = library.get("unknown_to_architecture_list") or []
    if unsupported:
        typer.echo(
            f"  !! {len(unsupported)} model(s) use an architecture this engine does not know:"
        )
        for entry in unsupported[:5]:
            typer.echo(f"       {entry['model_id']}  ({entry['architecture']})")
    elif advisory:
        # D49-8: the list is from another build, so this is a "check it",
        # not a verdict. Saying "unsupported" from a b10425 snapshot about a
        # b10549 engine is a claim the data cannot support.
        typer.echo(
            f"  ?  {len(advisory)} model(s) use an architecture missing from the "
            f"{engine.source} list ({engine.source_detail}), which does not describe "
            f"{engine.tag} -- they may load fine:"
        )
        for entry in advisory[:5]:
            typer.echo(f"       {entry['model_id']}  ({entry['architecture']})")
    else:
        typer.echo("  every model in your library uses an architecture this engine supports")

    typer.echo("")
    typer.echo("SUPPORTED FEATURES")
    for name, note in report.features.items():
        typer.echo(f"  {name:<14} {note}")

    if show_architectures:
        typer.echo("")
        typer.echo("ARCHITECTURES")
        line = "  "
        for arch in engine.architectures:
            if len(line) + len(arch) > 96:
                typer.echo(line)
                line = "  "
            line += arch + " "
        if line.strip():
            typer.echo(line)

    if check_update:
        from studioforge.core.engine import EngineManager as _EM
        from studioforge.core.engine import describe_stable_channel

        async def _check() -> None:
            manager = _EM(config, probe=probe)
            status = await manager.check_update(limit=5)
            latest = status["latest"]
            variant = status.get("latest_variant")
            typer.echo("")
            typer.echo("UPDATES")
            typer.echo(f"  active          {status['current']}")
            typer.echo(f"  pinned          {config.engine.pinned_tag}")
            typer.echo(f"  newest          {latest or 'none installable'}")
            if variant:
                typer.echo(f"  variant         {variant}")
            # D62: the stable channel, and the recommendation the channel makes.
            stable_text = describe_stable_channel(status)
            if stable_text:
                typer.echo(f"  stable          {stable_text}")
            channel = status.get("update_channel") or "latest"
            has_verdict = "recommended_tag" in status
            target = status["recommended_tag"] if has_verdict else latest
            recommended = (
                status["update_recommended"] if has_verdict else status["update_available"]
            )
            typer.echo(f"  channel         {channel} -> recommended {target or 'none'}")
            for entry in status.get("skipped") or []:
                typer.echo(f"  skipped         {entry['tag']}: {entry['reason']}")
            if recommended:
                typer.echo(f"  run 'studioforge engine --update' to move to {target}")
            else:
                typer.echo(f"  you are on the newest {channel} release")

        asyncio.run(_check())
    typer.echo("")
    db.close()


@app.command()
def version() -> None:
    """Print the version."""
    typer.echo(__version__)


cli_commands.register(app)


def main() -> None:
    # Windows lacks SIGTERM semantics for console apps; uvicorn handles SIGINT.
    if os.name != "nt":
        with contextlib.suppress(Exception):
            signal.signal(signal.SIGTERM, signal.default_int_handler)
    # Redirected on Windows, stdout takes the ANSI code page only, and one model with a
    # name outside it ended `studioforge scan > models.txt` in a traceback.
    with contextlib.suppress(Exception):
        sys.stdout.reconfigure(errors="backslashreplace")  # type: ignore[union-attr]
    app()


if __name__ == "__main__":
    main()

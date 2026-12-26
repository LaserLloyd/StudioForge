"""Parts of the Settings tab: the checklist, installing an engine, and small actions.

The checklist answers the only question a fresh checkout has: *what is still stopping this
from serving a model?* (DECISIONS.md D26). Its buttons do the one thing each open item needs.
The settings themselves are drawn by :mod:`studioforge.gui.tabs.settings_form`; every change
made here goes through the same :func:`studioforge.gui.tabs.apply_config_updates` as those.

Every rule (what counts as ready, what is required and what is optional) is a pure function in
:mod:`studioforge.gui.state` with a unit test.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from nicegui import ui

from studioforge.gui import state as st
from studioforge.gui.tabs import (
    REMOTE_VIEWER_NOTE,
    GuiContext,
    apply_config_updates,
    busy,
    element_alive,
    notify_error,
    panel_guard,
    require_local_admin,
    run_blocking,
    viewer_may_change_box,
)
from studioforge.gui.tabs import native as n
from studioforge.gui.tabs.server import (
    install_engine,
    list_releases,
    paint_engine_update,
)

#: Counting every ``*.gguf`` under a multi-terabyte library is slow enough to be
#: felt, and the checklist only needs "some / none / lots". Stop here and say
#: the count is a floor.
GGUF_COUNT_LIMIT = 2000


def checklist_cards(ctx: GuiContext, on_change: Any = None) -> None:
    """The "what is still stopping this from serving" checklist (Settings > About).

    ``on_change`` hears that a button of the checklist did something: it may have saved a
    setting that is also shown elsewhere on the page.
    """
    _checklist_card(ctx, on_change)


# ---------------------------------------------------------------------------
# 1. First-run checklist
# ---------------------------------------------------------------------------


def _checklist_card(ctx: GuiContext, on_change: Any = None) -> None:
    """What is still stopping this box from serving, and the button that fixes it.

    Deliberately not on a timer. Every item costs a syscall or two (a directory
    walk, a socket bind, a startup-folder stat) and none of them change on their
    own, so it is computed on the first paint and after anything that could have
    changed the answer.
    """
    card = n.Tag("div", cls="sf-box sf-checklist")

    def refresh() -> None:
        if not element_alive(card):
            return
        card.clear()
        with card, panel_guard("First-run checklist"):
            checks = _collect_checks(ctx)
            ready = st.checklist_is_ready(checks)
            with n.Tag("div", cls="sf-row"):
                n.markup(
                    n.icon_html("circle-check" if ready else "wrench"),
                    tag="span",
                    cls="sf-ico sf-good" if ready else "sf-ico sf-warn",
                )
                with n.Tag("div", cls="sf-row__text"):
                    n.Tag("strong", "Ready to serve" if ready else "Not ready yet")
                    n.Tag("p", st.checklist_headline(checks), cls="sf-note")
                n.button("Check again", refresh, icon="refresh-cw")
            open_items = [check for check in checks if not check.ok]
            for check in open_items:
                _check_row(ctx, check, changed)
            done = [check for check in checks if check.ok]
            if done:
                with n.Tag("details", cls="ui-details"):
                    n.markup(f"Done ({len(done)})", tag="summary")
                    with n.Tag("div", cls="ui-details__body"):
                        for check in done:
                            _check_row(ctx, check, changed)

    def changed() -> None:
        refresh()
        if on_change is not None:
            on_change()

    refresh()


def _check_row(ctx: GuiContext, check: st.SetupCheck, refresh: Any) -> None:
    kind = "sf-good" if check.ok else "sf-warn" if check.colour != "negative" else "sf-bad"
    with n.Tag("div", cls="sf-row"):
        n.markup(
            n.icon_html("circle-check" if check.ok else "info"),
            tag="span",
            cls=f"sf-ico {kind}",
            title=check.status_text,
        )
        with n.Tag("div", cls="sf-row__text", title=check.help):
            n.Tag("div", check.name)
            n.Tag("p", check.detail, cls="sf-note")
        if not check.ok and check.action:
            n.button(check.action_label, lambda: _run_action(ctx, check.action, refresh))


def _collect_checks(ctx: GuiContext) -> list[st.SetupCheck]:
    """Gather the live facts the checklist is a pure function of."""
    config = ctx.config
    models_dir = config.models.dir
    exists, gguf_count = _library_facts(models_dir)
    gpus = _safe(lambda: list(ctx.probe.list_gpus()) if ctx.probe is not None else [], [])
    engine = _safe(
        lambda: ctx.engine_manager.active() if ctx.engine_manager is not None else None, None
    )
    reachable, port_detail = _port_facts(config)
    autostart_enabled, autostart_mechanism = _autostart_facts(config)
    return st.first_run_checks(
        data_dir=config.data_dir,
        data_dir_writable=_is_writable(config.data_dir),
        models_dir=models_dir,
        models_dir_exists=exists,
        gguf_count=gguf_count,
        indexed_count=_safe(lambda: len(ctx.registry.all()) if ctx.registry is not None else 0, 0),
        gpu_count=len(gpus),
        driver_version=_safe(
            lambda: ctx.probe.driver_version() if ctx.probe is not None else None, None
        ),
        cuda_driver=_safe(
            lambda: ctx.probe.cuda_driver_version() if ctx.probe is not None else None, None
        ),
        excluded_devices=config.planner.excluded_devices,
        engine_tag=getattr(engine, "tag", None),
        engine_smoke_tested=bool(getattr(engine, "smoke_tested", False)),
        pinned_tag=config.engine.pinned_tag,
        api_port=config.server.port,
        api_reachable=reachable,
        api_port_detail=port_detail,
        mcp_pin_set=bool(config.mcp.pin),
        mcp_pin_required=bool(config.mcp.pin_required),
        hf_token_set=bool(config.hf.token),
        autostart_enabled=autostart_enabled,
        autostart_mechanism=autostart_mechanism,
        bind_host=config.server.host,
        api_key_set=bool(config.server.api_key),
        gui_host=config.gui.host if config.gui.enabled else None,
        watchdog_host=config.watchdog.host if config.watchdog.enabled else None,
        boot_phase=_boot_phase(ctx),
    )


def _boot_phase(ctx: GuiContext) -> str | None:
    """The boot's current phase while it is still running, else None (D33)."""
    boot = getattr(ctx.api_state, "boot", None)
    if boot is None or getattr(boot, "ready", True):
        return None
    return str(getattr(boot, "phase", "") or "") or None


def _safe(fn: Any, fallback: Any) -> Any:
    """A missing subsystem is a display gap on this tab, never an error card."""
    try:
        return fn()
    except Exception:  # noqa: BLE001
        return fallback


def _is_writable(path: Any) -> bool:
    """Can we actually write here? Proved by writing, not by ``os.access``.

    ``os.access(W_OK)`` lies on Windows -- it reports the read-only *attribute*
    and knows nothing about ACLs -- and the data dir is where config.yaml, the
    registry and every log go, so a wrong answer here is the least useful
    possible place for one.
    """
    try:
        target = Path(path)
        target.mkdir(parents=True, exist_ok=True)
        probe = target / ".sf-write-probe"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink(missing_ok=True)
    except OSError:
        return False
    return True


def _library_facts(models_dir: Any) -> tuple[bool, int]:
    """``(exists, gguf_count)`` for the library, with the walk capped."""
    if not models_dir:
        return (False, 0)
    try:
        root = Path(models_dir)
        if not root.is_dir():
            return (False, 0)
        count = 0
        for _ in root.rglob("*.gguf"):
            count += 1
            if count >= GGUF_COUNT_LIMIT:
                break
    except OSError:
        return (False, 0)
    return (True, count)


def _port_facts(config: Any) -> tuple[bool, str]:
    """Is the gateway port ours, someone else's, or nobody's?"""
    from studioforge.core import ports

    port = config.server.port
    host = config.server.host
    probe_host = "0.0.0.0" if host in ("", "::") else host
    try:
        free = ports.port_is_free(port, probe_host)
    except Exception:  # noqa: BLE001
        return (True, f"port {port} — could not be probed")
    if free:
        return (
            False,
            f"port {port} on {probe_host} is free — nothing is listening on the gateway port",
        )
    holder = _safe(lambda: ports.find_port_holder(port), None)
    if holder is not None and holder.pid == os.getpid():
        return (True, f"listening on {probe_host}:{port} (this process)")
    if holder is not None and holder.is_studioforge:
        return (
            False,
            f"port {port} is held by another StudioForge instance (pid {holder.pid})",
        )
    if holder is not None and holder.is_lmstudio:
        return (False, f"port {port} is held by LM Studio (pid {holder.pid}) — quit it or move")
    return (True, f"port {port} is in use, which is what a running gateway looks like")


def _autostart_facts(config: Any) -> tuple[bool, str]:
    try:
        from studioforge.core import autostart

        status = autostart.status(config)
    except Exception:  # noqa: BLE001
        return (False, "")
    return (bool(status.enabled), status.mechanism)


async def _run_action(ctx: GuiContext, action: str, refresh: Any) -> None:
    """Perform the one fix an unmet checklist item names."""
    if action == "scan":
        await _rescan(ctx, refresh)
    elif action == "detect-library":
        await _detect_library(ctx, refresh)
    elif action == "install-engine":
        # activate=True (D49-4): the checklist item exists because there is no
        # engine on this box, so the one it installs must become the active
        # one -- otherwise the item it was fixing stays red.
        await install_engine(ctx, ctx.config.engine.pinned_tag, refresh, activate=True)
    elif action == "generate-pin":
        await _generate_pin(ctx, refresh)
    elif action == "set-api-key":
        await _generate_api_key(ctx, refresh)
    elif action == "enable-autostart":
        await _set_autostart(ctx, True, refresh)
    elif action == "open-data-dir":
        _open_path(ctx, ctx.config.data_dir)
    elif action == "reprobe":
        await _reprobe_gpus(ctx)
        refresh()


async def _reprobe_gpus(ctx: GuiContext) -> int:
    """Forget what the probe found and look again; how many GPUs there are now (D99).

    The button used to repaint the card from the same remembered answer and
    report success, so it could never find a card the first look had missed.
    """

    def look() -> int:
        if ctx.probe is None:
            return 0
        ctx.probe.shutdown()
        return len(ctx.probe.list_gpus())

    count = await run_blocking(look)
    if count:
        ui.notify(f"Found {st.count_of(count, 'graphics card')}", type="positive")
    else:
        reason = getattr(ctx.probe, "blocked_reason", None)
        ui.notify(
            str(
                reason
                or "Still no graphics card. Check that nvidia-smi lists the card, then try again."
            ),
            type="warning",
            multi_line=True,
        )
    return count


# ---------------------------------------------------------------------------
# 2. Model library
# ---------------------------------------------------------------------------


def _disk_report(ctx: GuiContext) -> dict[str, Any] | None:
    from studioforge.core import diskspace

    if not ctx.config.models.dir:
        return None
    queued = 0
    downloader = ctx.downloader
    if downloader is not None:
        queued = int(_safe(downloader.queued_remaining_bytes, 0) or 0)
    return diskspace.disk_report(ctx.config.models.dir, queued)


async def _rescan(ctx: GuiContext, refresh: Any) -> None:
    if ctx.registry is None:
        ui.notify("no registry on this instance", type="warning")
        return
    with busy(message="Scanning the model library…"):
        try:
            result = await run_blocking(ctx.registry.scan)
        except Exception as exc:  # noqa: BLE001
            notify_error(exc, what="scan")
            return
    ui.notify(
        f"scan: {len(result.added)} added, {result.unchanged} unchanged, "
        f"{st.count_of(len(result.errors), 'error')}",
        type="positive",
    )
    refresh()


async def _detect_library(ctx: GuiContext, refresh: Any) -> None:
    from studioforge.config import detect_model_dir

    with busy(message="Looking for an LM Studio library…"):
        detected = await run_blocking(detect_model_dir)
    note = st.lmstudio_detection_note(detected, ctx.config.models.dir)
    if not detected or str(detected) == str(ctx.config.models.dir or ""):
        ui.notify(note, type="info" if detected else "warning", multi_line=True)
        return
    try:
        payload = await apply_config_updates(ctx, {"models.dir": str(detected)})
    except Exception as exc:  # noqa: BLE001
        notify_error(exc, what="set models.dir")
        return
    ui.notify(f"{note} ({st.save_result_text(payload)})", type="positive", multi_line=True)
    refresh()


def _show_candidates(ctx: GuiContext, target: Any) -> None:
    from studioforge.config import lmstudio_model_dir_candidates

    rows: list[dict[str, Any]] = []
    for candidate in lmstudio_model_dir_candidates():
        exists, count = _library_facts(candidate)
        rows.append({"path": str(candidate), "exists": exists, "gguf_count": count})
    lines = st.lmstudio_candidate_lines(rows)
    target.set_text("\n".join(lines) if lines else "nothing was probed")


# ---------------------------------------------------------------------------
# 3. GPUs and memory
# ---------------------------------------------------------------------------


def _holder_dicts(ctx: GuiContext) -> list[dict[str, Any]]:
    """VRAM holders per GPU, in the shape ``gpu_setup_rows`` expects.

    One dict per (gpu, pid) row, carrying ``device_bytes`` -- what the pid
    holds on that row's card, from the PDH per-adapter split joined to CUDA
    ordinals (D39) -- so the per-GPU "N process(es) holding X" line no longer
    counts a two-card model's whole total on each of its cards. Where the split
    is unavailable ``device_bytes`` is ``None`` and the summary falls back to
    ``used_bytes`` as before.
    """
    from studioforge.core.gpu import vram_processes
    from studioforge.core.vram_holders import pdh_process_gpu_bytes

    if ctx.probe is None:
        return []
    try:
        per_gpu = pdh_process_gpu_bytes()
    except Exception:  # noqa: BLE001 - the split is a bonus, the row is not
        per_gpu = {}
    out: list[dict[str, Any]] = []
    for entry in vram_processes(ctx.probe):
        split = per_gpu.get(entry.pid) or {}
        out.append(
            {
                "pid": entry.pid,
                "name": entry.name,
                "used_bytes": entry.used_bytes,
                "device_bytes": split.get(entry.gpu_index) if split else None,
                "gpu_indices": [entry.gpu_index],
                "is_ours": entry.is_ours,
            }
        )
    return out


# ---------------------------------------------------------------------------
# 4. Engine
# ---------------------------------------------------------------------------


def engine_card(ctx: GuiContext, on_change: Any = None) -> None:
    """Installing official llama.cpp builds (Settings > Engines; D98: it used to be two cards).

    ``on_change`` repaints what else shows the engines: the Installed engines list.
    """
    card = n.box()

    def refresh() -> None:
        # An install takes minutes; the page may be gone by the time it is done (D50).
        if not element_alive(card):
            return
        card.clear()
        with card, panel_guard("Engine"):
            _engine_body(ctx, refresh)
            if on_change is not None:
                ui.timer(0.05, on_change, once=True)

    refresh()


def _engine_body(ctx: GuiContext, refresh: Any) -> None:
    n.note(
        "Installing a build puts it beside the others in the list above. The default stays what "
        "it is until you change it there."
    )
    manager = ctx.engine_manager
    if manager is None:
        n.note("Engines cannot be installed on this server.")
        return
    # D49-9: one verdict for the card. Everything below it changes the box.
    may_change = viewer_may_change_box(ctx)
    active = _safe(manager.active, None)
    configured = ctx.config.engine.pinned_tag
    if active is None:
        n.line("triangle-alert", "warn", f"No engine is installed yet. Install {configured}.")
    elif st.engine_drift_badge(configured, active.tag):
        # D49-5: the configured tag is a setting below, and it is the one that does
        # nothing when the two disagree.
        with n.line(
            "info",
            "warn",
            f"The default engine is {active.tag}. The setting Build to use at start-up names "
            f"{configured}, which counts only while no default is chosen.",
        ) as row:
            row._props["title"] = st.ENGINE_DRIFT_NOTE

    update_row = n.Tag("div", cls="sf-row")
    paint_engine_update(ctx, update_row, None, refresh, may_change=may_change)

    async def check() -> None:
        update_row.clear()
        with update_row:
            n.note("Asking GitHub for a newer engine…")
        try:
            payload = await manager.check_update(limit=5)
        except Exception as exc:  # noqa: BLE001
            payload = {"checked": True, "error": str(exc)}
        paint_engine_update(ctx, update_row, payload, refresh, may_change=may_change)

    wanted = {"tag": str(configured)}
    with n.Tag("div", cls="sf-row"):
        n.button("Check for update", check, icon="refresh-cw")
        n.button("List releases", lambda: list_releases(ctx, releases, pick), icon="list")
    with n.Tag("div", cls="sf-row"):
        tag_input = n.text_input(
            wanted["tag"],
            label="Build to install",
            on_input=lambda value: wanted.update(tag=value.strip()),
        ).classes("sf-num")
        n.button(
            "Install this build",
            lambda: install_engine(ctx, wanted["tag"], refresh),
            icon="download",
            title="Downloads the build. The default engine does not change.",
        ).set_enabled(may_change)

    def pick(tag: Any) -> None:
        wanted.update(tag=str(tag))
        n.set_value(tag_input, str(tag))

    releases = ui.column().classes("w-full gap-1")


# ---------------------------------------------------------------------------
# 5. Network and access
# ---------------------------------------------------------------------------


def _endpoints(ctx: GuiContext) -> list[dict[str, str]]:
    from studioforge.core.netinfo import reachable_urls
    from studioforge.tlsutil import scheme_for

    return reachable_urls(
        ctx.config.server.port, host=ctx.config.server.host, scheme=scheme_for(ctx.config)
    )


async def _generate_api_key(ctx: GuiContext, refresh: Any) -> None:
    """The one-click fix for "reachable from the network with no key" (WP17 F4).

    Mints a random key and saves it as ``server.api_key``. Shown masked on the
    panel like every other secret; the user copies it from there into
    OpenClaw (``Authorization: Bearer <key>``). ``RESTART_REQUIRED_KEYS`` decides
    whether the change is live or needs a restart -- the save result says which.
    """
    import secrets

    try:
        payload = await apply_config_updates(ctx, {"server.api_key": secrets.token_urlsafe(24)})
    except Exception as exc:  # noqa: BLE001
        notify_error(exc, what="set API key")
        return
    ui.notify(
        f"an API key was generated and saved ({st.save_result_text(payload)}). "
        "Copy it from Settings > Network and access into your programs; the PIN is unchanged.",
        type="positive",
        multi_line=True,
    )
    refresh()


async def _generate_pin(ctx: GuiContext, refresh: Any) -> None:
    from studioforge.config import generate_pin

    try:
        payload = await apply_config_updates(ctx, {"mcp.pin": generate_pin()})
    except Exception as exc:  # noqa: BLE001
        notify_error(exc, what="generate PIN")
        return
    # The new PIN is deliberately not put in this notification: it is on the
    # panel, masked, and in the startup banner.
    ui.notify(
        f"a new MCP PIN was generated and saved ({st.save_result_text(payload)}). "
        "Re-pair any agent that used the old one.",
        type="positive",
        multi_line=True,
    )
    refresh()


# ---------------------------------------------------------------------------
# 6. Downloads and HuggingFace
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# 7. Startup and service
# ---------------------------------------------------------------------------


def _checkout_dir() -> Any:
    from studioforge.config import _checkout_data_dir

    return _checkout_data_dir()


def _open_path(ctx: GuiContext, path: Any) -> None:
    """Open a directory on the machine running the server. Never raises.

    D55: this runs ``os.startfile`` / ``xdg-open`` **on the operator's own
    desktop** and creates the directory if it is missing, which is a change to
    the box by any reading -- so it takes the same D32 rule every other
    box-changing control here takes. Before, a remote viewer on an open install
    could pop Explorer windows on the rig from the far side of the tailnet.
    """
    import subprocess
    import sys

    if not viewer_may_change_box(ctx):
        # Refused in place rather than raised: this function's contract is
        # "never raises", and it is wired straight to a click handler.
        ui.notify(
            "Opening a folder on the server's desktop: " + REMOTE_VIEWER_NOTE,
            type="negative",
            multi_line=True,
        )
        return
    try:
        target = Path(path)
        target.mkdir(parents=True, exist_ok=True)
        if sys.platform == "win32":
            os.startfile(str(target))  # noqa: S606 - a directory we own
        else:  # pragma: no cover - the panel is usually driven on Windows here
            subprocess.Popen(["xdg-open", str(target)])  # noqa: S603,S607
    except (OSError, AttributeError) as exc:
        ui.notify(f"could not open {path}: {exc}", type="warning", multi_line=True)
        return
    ui.notify(f"opened {path} on the server", type="positive")


async def _set_autostart(ctx: GuiContext, enable: bool, refresh: Any) -> None:
    from studioforge.core import autostart

    with busy(message="Updating the startup entry…"):
        try:
            # A startup entry on the box, with no API route behind it: the
            # panel is its only surface, so the D32 rule is applied here.
            require_local_admin(ctx, "autostart", "on" if enable else "off")
            if enable:
                status = await run_blocking(autostart.enable, ctx.config, tray=os.name == "nt")
            else:
                status = await run_blocking(autostart.disable, ctx.config)
        except Exception as exc:  # noqa: BLE001
            notify_error(exc, what="autostart")
            return
    ui.notify(status.describe(), type="positive", multi_line=True)
    refresh()


# ---------------------------------------------------------------------------
# 8. Advanced: every remaining key, generated from the config model
# ---------------------------------------------------------------------------

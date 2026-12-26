"""Work on the engines and on the links other programs open, shared by the panel's pages.

The engine actions (:func:`install_engine`, :func:`list_releases`, :func:`activate_engine`),
the update-row painter (:func:`paint_engine_update`) and the OpenClaw snippet builders
(:func:`openclaw_payload`, :func:`snippets`) are public because several pages use them. There
is one implementation of each; two panels calling it is the point -- two copies of the update
row had once drifted into passing different refresh callbacks for the same button (D49-9).
"""

from __future__ import annotations

from typing import Any

from nicegui import ui

from studioforge.gui import state as st
from studioforge.gui.tabs import (
    GuiContext,
    admin_control,
    api_request,
    busy,
    element_alive,
    notify_error,
    panel_guard,
    require_local_admin,
    run_blocking,
    single_flight,
    viewer_may_change_box,
)
from studioforge.gui.tabs import native as n


def engine_panels(ctx: GuiContext) -> None:
    """What the default engine can run on this machine (Engines)."""
    _capabilities_panel(ctx)


# ---------------------------------------------------------------------------
# First-run readiness
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# HuggingFace download button (URL scheme handler)
# ---------------------------------------------------------------------------


def protocol_body(ctx: GuiContext) -> None:
    """Register the URL schemes behind Hugging Face's download button.

    Taking over ``lmstudio://`` changes the behaviour of *another installed
    application*, so it is a separate, explicitly confirmed action rather than
    part of the normal registration -- and the dialog says plainly what it does
    and that it is reversible.
    """
    body = n.Tag("div", cls="sf-stack")
    may_change = viewer_may_change_box(ctx)

    def refresh() -> None:
        body.clear()
        with body, panel_guard("Download button"):
            from studioforge.core import protocol

            info: dict[str, Any] = dict(protocol.status(ctx.config))
            own = info.get("studioforge")
            lm = info.get("lmstudio")
            raw_backup = info.get("backup")
            backup: dict[str, Any] = raw_backup if isinstance(raw_backup, dict) else {}
            taken_over = bool(backup.get("lmstudio_command"))

            n.Tag(
                "p",
                "The button on Hugging Face opens "
                + ("StudioForge" if taken_over else "LM Studio, if it is installed")
                + (". studioforge:// links open StudioForge." if own else "."),
                cls="sf-note",
            )
            with n.Tag("div", cls="sf-actions"):
                n.button(
                    "Open studioforge:// links here",
                    lambda: _register_protocol(ctx, refresh, takeover=False),
                    icon="link",
                    title="Registers the studioforge:// links on this computer.",
                ).set_enabled(may_change)
                if taken_over:
                    n.button(
                        "Give the button back to LM Studio",
                        lambda: _restore_protocol(ctx, refresh),
                        icon="undo-2",
                    ).set_enabled(may_change)
                else:
                    n.button(
                        "Use the button for StudioForge…",
                        lambda: _takeover_dialog(ctx, refresh),
                        icon="download",
                        title="Takes over lmstudio:// links. LM Studio itself keeps working.",
                    ).set_enabled(may_change)
            if lm or taken_over:
                with n.Tag("details", cls="ui-details"):
                    n.markup("Details", tag="summary")
                    with n.Tag("div", cls="ui-details__body sf-stack"):
                        n.Tag("p", f"Platform: {info.get('platform')}", cls="sf-note")
                        if lm:
                            n.Tag("p", f"lmstudio:// now runs: {lm}", cls="sf-note sf-pre sf-mono")
                        if taken_over:
                            n.Tag(
                                "p",
                                "LM Studio's own command is backed up and will be put back: "
                                f"{backup.get('lmstudio_command')}",
                                cls="sf-note sf-pre sf-mono",
                            )

    refresh()


async def _register_protocol(ctx: GuiContext, refresh: Any, *, takeover: bool) -> None:
    from studioforge.core import protocol

    with busy(message="Registering the URL handler…"):
        try:
            # A per-user URL-handler registration on the box, with no API
            # route at all: the panel is its only surface, so the D32 rule
            # has to be applied here.
            require_local_admin(ctx, "register protocol handler")
            raw = await run_blocking(protocol.register, ctx.config, takeover_lmstudio=takeover)
            result: dict[str, Any] = dict(raw)
        except Exception as exc:  # noqa: BLE001
            notify_error(exc, what="register protocol handler")
            return
    ui.notify(
        "lmstudio:// links now open StudioForge"
        if result.get("lmstudio_taken_over")
        else "studioforge:// registered",
        type="positive",
    )
    refresh()


def _takeover_dialog(ctx: GuiContext, refresh: Any) -> None:
    with ui.dialog() as dialog, ui.card().classes("min-w-[min(32rem,95vw)]"):
        ui.label("Take over the LM Studio download button?").classes("font-medium")
        ui.label(
            "HuggingFace's button emits an lmstudio:// link. If StudioForge claims that "
            "scheme, clicking it on huggingface.co will open this panel's quant picker "
            "instead of LM Studio."
        ).classes("text-sm")
        ui.label(
            "This changes the behaviour of another application you have installed. "
            "LM Studio itself keeps working normally — only the browser button changes. "
            "The previous command is backed up first, and 'Give the button back to LM Studio' "
            "undoes it."
        ).classes("text-xs opacity-70")
        with ui.row().classes("justify-end w-full gap-2"):
            ui.button("Cancel", on_click=dialog.close).props("flat")

            async def confirm() -> None:
                dialog.close()
                await _register_protocol(ctx, refresh, takeover=True)

            ui.button("Take over lmstudio://", on_click=confirm).props("color=warning")
    dialog.open()


async def _restore_protocol(ctx: GuiContext, refresh: Any) -> None:
    from studioforge.core import protocol

    with busy(message="Restoring LM Studio's handler…"):
        try:
            require_local_admin(ctx, "restore LM Studio handler")
            result: dict[str, Any] = dict(await run_blocking(protocol.unregister, ctx.config))
        except Exception as exc:  # noqa: BLE001
            notify_error(exc, what="restore LM Studio handler")
            return
    restored = result.get("lmstudio_restored")
    ui.notify(
        f"restored LM Studio: {restored}" if restored else "handlers removed",
        type="positive",
        multi_line=True,
    )
    refresh()


# ---------------------------------------------------------------------------
# OpenClaw setup snippets
# ---------------------------------------------------------------------------


async def openclaw_payload(ctx: GuiContext) -> dict[str, Any]:
    """Reuse the management route rather than re-deriving the snippets.

    ``GET /api/openclaw-setup`` already composes them and is the single source
    of truth; calling the handler with a shim that exposes ``app.state`` keeps
    the GUI and the CLI from drifting apart, and avoids putting any absolute URL
    in the GUI's own sources.
    """
    import json
    from types import SimpleNamespace

    from studioforge.api.mgmt_routes import openclaw_setup

    shim = SimpleNamespace(app=SimpleNamespace(state=ctx.api_state))
    response = await openclaw_setup(shim)  # type: ignore[arg-type]
    decoded = json.loads(bytes(response.body).decode("utf-8"))
    return decoded if isinstance(decoded, dict) else {}


def snippets(payload: dict[str, Any]) -> list[tuple[str, str]]:
    import json

    out: list[tuple[str, str]] = []
    inference = payload.get("inference") or {}
    if inference:
        out.append(
            (
                "Environment (inference)",
                "\n".join(f"{key}={value}" for key, value in inference.items()),
            )
        )
    mcp = payload.get("mcp")
    if mcp:
        out.append(("MCP server (management)", json.dumps(mcp, indent=2)))
    companion = payload.get("companion_config")
    if companion:
        out.append(
            (
                "Companion config",
                "\n".join(f"{key}: {value}" for key, value in companion.items()),
            )
        )
    return out


# ---------------------------------------------------------------------------
# Health
# ---------------------------------------------------------------------------


def listening_lines(ctx: GuiContext) -> list[str]:
    """Where the gateway really listens and whether it asks for a credential.

    The address is the one this process started with: a saved change waits for a
    restart, and is said as that. "Asks" is the API's own rule
    (:func:`~studioforge.api.auth.auth_enforced`); this line used to look at the
    deprecated ``server.api_key`` alone and called a server with keys open.
    """
    from studioforge.api.auth import auth_enforced, remote_services

    config = ctx.config
    saved = f"{config.server.host}:{config.server.port}"
    bound = str(getattr(ctx.api_state, "bound_address", None) or saved)
    where = f"gateway listening on {bound}"
    if bound != saved:
        where += f" ({saved} after a restart)"
    if auth_enforced(config, getattr(ctx.api_state, "accounts", None)):
        auth = "sign-in: required (a key or an account)"
    elif remote_services(config):
        auth = "sign-in: NOT required, and other computers can reach this server"
    else:
        auth = "sign-in: not required; only this computer can reach the server"
    return [f"{where} · panel on port {config.gui.port}", auth]


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Engine
# ---------------------------------------------------------------------------


async def install_engine(
    ctx: GuiContext, tag: Any, refresh: Any, *, activate: bool = False
) -> None:
    """Install an engine build, activating it only when asked (D49-4).

    ``activate=False`` is what a button press means: installing is a download,
    and moving the whole box onto a different binary is a second decision, made
    with 'activate + reload'. Only the first-run checklist passes ``True`` --
    the engine it installs is the only one on the box.

    Progress is threaded through to the spinner (D49-10) because the download
    is ~600 MB and a motionless "this can take a while" is indistinguishable
    from a hang.

    Single-flighted on one key for every tag (D50): two installs racing into the
    same engines directory is a worse accident than two installs of the same
    build, and a several-minute download is the button most likely to be pressed
    twice.
    """
    tag = str(tag or "").strip()
    if not tag:
        ui.notify("enter a tag", type="warning")
        return
    # D49-9: the gate runs BEFORE the spinner. Opening a "this can take a
    # while" notification and closing it half a second later with a refusal
    # reads as a failed install rather than a refused one.
    try:
        require_local_admin(ctx, "engine install", tag)
    except Exception as exc:  # noqa: BLE001
        notify_error(exc, what="engine install")
        return

    with single_flight("engine.install", f"engine install ({tag})") as claimed:
        if not claimed:
            return
        seen: dict[str, Any] = {"phase": "", "fraction": 0.0}

        def on_progress(phase: str, fraction: float) -> None:
            # Recorded, not painted. The download loop calls this once per
            # megabyte and the source build once per compiler line; the timer
            # below throttles that to something a browser can keep up with --
            # the same discipline the Downloads tab polls the downloader with.
            seen["phase"] = phase
            seen["fraction"] = fraction

        with busy(message=f"Installing engine {tag} (this can take a while)…") as spinner:
            ticker: Any = None
            try:
                ticker = ui.timer(
                    0.5,
                    lambda: spinner.set_message(
                        st.install_progress_line(str(tag), seen["phase"], seen["fraction"])
                    ),
                )
                info = await ctx.engine_manager.install(
                    tag, activate=activate, progress=on_progress
                )
            except Exception as exc:  # noqa: BLE001
                notify_error(exc, what="engine install")
                return
            finally:
                if ticker is not None:
                    ticker.cancel()
        message = f"installed {info.tag} ({info.variant})"
        if activate:
            message += " and made it the active engine"
        else:
            # D49-10: said on every install, not only inside the update banner.
            # "I installed the new engine and nothing changed" is this note.
            message += f". {st.ENGINE_UPDATE_NOTE}"
        ui.notify(message, type="positive", multi_line=True, close_button=not activate)
        refresh()


async def activate_engine(ctx: GuiContext, tag: str, refresh: Any, *, reload: bool = True) -> None:
    """Pin an engine and reload everything that is currently loaded onto it.

    ``reload=False`` (D98, "Only from the next load") leaves the running models alone.

    A running child keeps the binary it started with, so switching engines only
    means anything once the models are restarted -- doing it in one action is
    what makes the change observable.

    Both halves are written -- ``active.json``, which wins at load time, and
    ``engine.pinned_tag``, which survives a restart -- by calling
    ``POST /api/engine/activate`` in-process rather than repeating it here
    (D49-5). Writing only one of them is the no-op the drift badge exists for,
    and the route also runs the extra-flags revalidation sweep (D49-6), which a
    second implementation would have quietly skipped.

    The reload is now the same kind of call (D50). It used to be a hand-rolled
    ``for model_id in loaded: load(force=True)`` inside one ``try``, which had
    three faults the route does not: it aborted on the first failure and left
    every model after it on the old engine in silence; it reloaded children that
    were *already* on the build being activated, since nothing recorded what a
    child was running until ``resolved_engine_tag``; and being a third copy of
    "restart the backend" it was free to drift from the other two, which is
    exactly what it had done. ``only_stale_engine=True`` is what makes this
    idempotent: press it twice and the second press finds every child current
    and restarts nothing.

    The literal keyword matters -- ``restart_backend``'s parameter is a FastAPI
    ``Body``, so an unfilled default arrives here as a ``FieldInfo`` and the
    route treats anything that is not literally ``True`` as false.
    """
    # D49-9: gate first, spinner second -- a refusal must not look like a
    # failed activation. The route is D32-gated by the API middleware, which
    # this in-process call does not pass through, so the panel applies it.
    try:
        require_local_admin(ctx, "activate engine", tag)
    except Exception as exc:  # noqa: BLE001
        notify_error(exc, what="activate engine")
        return
    # D50: the double-click this whole decision came from was on this button.
    # One key for every tag -- two activations at once are two full rounds of
    # reloads over the same models, whichever builds they name.
    with single_flight("engine.activate", f"engine activation ({tag})") as claimed:
        if not claimed:
            return
        doing = " and reloading models" if reload else ""
        with busy(message=f"Activating {tag}{doing}…"):
            try:
                from studioforge.api.admin_routes import restart_backend
                from studioforge.api.mgmt_routes import engine_activate

                payload = dict(await engine_activate(api_request(ctx), tag=tag))
                # Mirrors ``dashboard._restart_engines``: call the handler
                # in-process so the GUI and the API cannot drift on what
                # "restart the backend" means.
                adopted = (
                    dict(await restart_backend(api_request(ctx), only_stale_engine=True))
                    if reload
                    else {}
                )
            except Exception as exc:  # noqa: BLE001
                notify_error(exc, what="activate engine")
                return
        # A run with failures is not a green toast: some models are still on
        # the old engine, and the note names which.
        ui.notify(
            st.engine_adopt_note(tag, adopted)
            if reload
            else f"{tag} is now the default engine; loaded models move to it when they reload",
            type="warning" if adopted.get("failed") else "positive",
            multi_line=True,
            close_button=bool(adopted.get("failed")),
        )
        warning = st.flag_offender_warning(payload.get("offenders"))
        if warning:
            # D49-6: llama-server ignores flags it does not know, so a stale
            # flag is dropped in silence unless something says this.
            ui.notify(warning, type="warning", multi_line=True, close_button=True)
        refresh()


async def list_releases(ctx: GuiContext, box: Any, pick: Any) -> None:
    """The builds this server could install, newest first; a click calls ``pick`` with the tag."""
    with busy(message="Fetching llama.cpp releases…"):
        try:
            releases = [str(tag) for tag in await ctx.engine_manager.list_releases(20)]
            installed = await run_blocking(
                lambda: {info.tag for info in ctx.engine_manager.installed()}
            )
        except Exception as exc:  # noqa: BLE001
            notify_error(exc, what="list releases")
            return
        # D49-3: the filter's reasons now reach the dialog instead of dying in
        # log.debug. The scan belongs to the call that just ran.
        scan = getattr(ctx.engine_manager, "last_release_scan", None)
    if not element_alive(box):
        return
    box.clear()
    with box:
        ui.label("Available builds, newest first. Pick one, then Install.").classes("text-xs")
        with ui.row().classes("gap-1 flex-wrap"):
            for tag in releases:
                button = ui.button(tag, on_click=lambda _=None, t=tag: pick(t))
                button.props("outline dense no-caps size=sm")
                if tag in installed:
                    button.props("icon=check").tooltip("Installed already")
        if not releases:
            ui.label("none").classes("text-xs opacity-70")
        counts = st.release_filter_line(scan)
        if counts:
            # An empty list and a list every entry was thrown out of read the
            # same to a user, and only one of them is worth reporting.
            ui.label(counts).classes("text-xs opacity-70")
        # Saying so beats someone comparing this list against GitHub's front
        # page and concluding the fetch is broken.
        ui.label(st.RELEASE_FILTER_NOTE).classes("text-xs opacity-60")


# ---------------------------------------------------------------------------
# Backend capabilities: "what kinds of model can I actually run?"
# ---------------------------------------------------------------------------


def _capabilities_panel(ctx: GuiContext) -> None:
    """What this backend supports, cross-referenced against *this* library.

    Ordered by what the question actually was. The user's complaint was "I can't
    tell what types of models I can handle", so the panel opens with how many of
    their own models fit where, and the raw reach of the engine (142
    architectures, 39 quantizations) comes second -- a supported-architecture
    list answers a question nobody asked until they already know their 30 GB
    download will load.

    The report is built off the event loop and the update check is a *separate*
    refresh, because the latter talks to GitHub and this panel must paint at
    local speed.
    """
    body = ui.column().classes("w-full gap-2")
    report_holder: dict[str, Any] = {"report": None}

    async def load() -> None:
        # D50: the report is built off the event loop, so the panel this paints
        # into can be gone by the time it comes back -- and it is re-entered
        # from ``after_install`` after an install that took minutes.
        if not element_alive(body):
            return
        body.clear()
        with body:
            ui.label("Reading the engine's capabilities…").classes("text-xs opacity-60")
        try:
            report = await run_blocking(_build_capability_report, ctx)
        except Exception as exc:  # noqa: BLE001 - an optional panel, never the page
            if not element_alive(body):
                return
            body.clear()
            with body:
                ui.label(f"capabilities unavailable: {exc}").classes("text-sm opacity-70")
            return
        report_holder["report"] = report
        if not element_alive(body):
            return
        body.clear()
        with body, panel_guard("Backend capabilities"):
            _capabilities_body(ctx, report)

    ui.timer(0.1, load, once=True)
    with n.actions():
        n.button("Read again", load, icon="refresh-cw")


def _build_capability_report(ctx: GuiContext) -> dict[str, Any]:
    """Same report the ``/api/capabilities`` endpoint and the CLI return.

    Imported lazily and called in-process: there is no HTTP hop to ourselves and
    therefore no self-referential URL, which is what keeps this panel working
    behind any proxy.
    """
    from studioforge.core.capabilities import build_report

    gpus = list(ctx.probe.list_gpus()) if ctx.probe is not None else []
    records = list(ctx.registry.all()) if ctx.registry is not None else []
    report = build_report(
        ctx.config,
        gpus=gpus,
        records=records,
        engine_manager=ctx.engine_manager,
        probe=ctx.probe,
    )
    result: dict[str, Any] = report.to_dict()
    return result


def paint_engine_update(
    ctx: GuiContext,
    row: Any,
    update: dict[str, Any] | None,
    refresh: Any,
    *,
    may_change: bool = True,
) -> None:
    """Paint the update line and its Install button into ``row``.

    One implementation for both engine panels: the Server tab's version used to
    pass ``lambda: None`` as its refresh while the Setup tab's passed the real
    one, so the same button left the page in two different states (D49-9).
    ``refresh`` is called after a successful install; ``may_change`` carries
    the D32 verdict for the button.
    """
    row.clear()
    with row:
        ui.label(st.engine_update_line(update)).classes("text-sm")
        if st.engine_update_available(update):
            # D62: the channel's recommendation, which is ``latest`` only on the
            # latest channel or on a payload from before channels existed.
            target = st.engine_install_target(update)
            admin_control(
                ui.button(
                    f"Install {target}",
                    icon="download",
                    on_click=lambda tag=target: install_engine(ctx, tag, refresh),
                ).props("outline dense color=primary"),
                may_change=may_change,
                what="engine install",
                tooltip=st.ENGINE_UPDATE_NOTE,
            )
            ui.label(st.ENGINE_UPDATE_NOTE).classes("text-xs opacity-70")


def _capabilities_body(ctx: GuiContext, report: dict[str, Any]) -> None:
    # --- 1. the answer to the actual question ---------------------------
    ui.label(st.sizing_headline(report)).classes("text-base font-medium")
    note = st.sizing_note(report)
    if note:
        # Verbatim: it says this is a weights-only estimate and points at the
        # per-model fit check. Paraphrasing it would make it sound exact.
        ui.label(note).classes("text-xs opacity-70")
    too_big = st.too_big_models(report)
    if too_big:
        ui.label("too big for this hardware: " + ", ".join(too_big)).classes(
            "text-xs text-warning font-mono"
        )

    # --- 2. the models that genuinely cannot load ------------------------
    warning = st.unsupported_warning(report)
    if warning:
        with ui.card().classes("w-full sf-warning-card"):
            ui.label(warning).classes("text-warning text-sm font-medium")
            for model_id, architecture in st.unsupported_models(report):
                ui.label(f"{model_id} — {architecture}").classes("text-xs font-mono")

    # --- 3. the engine and the hardware ----------------------------------
    caveat = st.capability_source_caveat(report)
    if caveat:
        # Provenance matters: a bundled snapshot can disagree with the engine
        # that is actually installed, and hiding that turns this panel from an
        # answer into a guess.
        ui.label(caveat).classes("text-xs text-warning")

    with n.fold("Engine and cards"):
        for line in (*st.engine_summary_lines(report), *st.hardware_summary_lines(report)):
            n.note(line, cls="sf-mono")

    # --- 4. your library, cross-referenced -------------------------------
    ui.label("Your library").classes("text-sm font-medium mt-2")
    _chip_row("Model families", st.architecture_chips(report))
    _chip_row("File types", st.quant_chips(report))
    for name, text in st.quant_hardware_notes(report):
        ui.label(f"{name}: {text}").classes("text-xs opacity-70")
    _chip_row("Can do", st.library_capability_chips(report))

    # --- 5. what the backend can do at all -------------------------------
    with n.fold("Feature support"):
        for name, text in st.feature_rows(report):
            with ui.row().classes("items-start gap-2 no-wrap"):
                ui.label(name).classes("text-xs font-mono w-32 shrink-0")
                ui.label(text).classes("text-xs opacity-80")

    # --- 6. the long tail, behind a door ---------------------------------
    architectures = st.supported_architectures(report)
    quants = st.supported_quant_types(report)
    with n.fold(
        f"Supported architectures ({len(architectures)}) and quantizations ({len(quants)})"
    ):
        needle = ui.input(placeholder="filter…").props("dense outlined clearable").classes("w-64")
        listing = ui.label("").classes("text-xs font-mono opacity-80 whitespace-pre-wrap")

        def repaint() -> None:
            names = st.filter_architectures(architectures, needle.value)
            listing.set_text(
                ", ".join(names) if names else f"no architecture matches {needle.value!r}"
            )

        needle.on_value_change(lambda _: repaint())
        repaint()
        ui.label("quantizations: " + ", ".join(sorted(quants))).classes(
            "text-xs font-mono opacity-70 whitespace-pre-wrap"
        )


def _chip_row(title: str, chips: list[st.Chip]) -> None:
    if not chips:
        return
    with ui.row().classes("w-full items-center gap-1 flex-wrap"):
        ui.label(title).classes("text-xs opacity-60 w-28 shrink-0")
        for chip in chips:
            n.Tag(
                "span",
                chip.text,
                cls="ui-badge",
                title=f"{chip.count} {chip.tooltip}" if chip.tooltip else None,
            )

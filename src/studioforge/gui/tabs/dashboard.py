"""Dashboard: what the GPUs and the loaded models are doing right now.

Everything here is polled on ``gui.refresh_interval_s`` and every reading is
optional. NVML may be absent, ``/slots`` may not answer, nothing may be loaded
-- each of those is a normal state that must render as an empty panel or a dash,
never as a traceback. The numbers shown are the *actual* ones llama-server
reports (context, slots), not the ones we asked for, because the gap between
the two is exactly what an operator needs to see.
"""

from __future__ import annotations

from contextlib import suppress
from typing import Any

from nicegui import ui

from studioforge.core.load_failure import short_failure_text
from studioforge.gui import state as st
from studioforge.gui.tabs import (
    GuiContext,
    admin_control,
    api_request,
    broker_panel,
    busy,
    element_alive,
    engines,
    notify_error,
    panel_guard,
    require_local_admin,
    run_blocking,
    single_flight,
    viewer_may_change_box,
)
from studioforge.logging import get_logger

log = get_logger(__name__)

LOG_TAIL_LINES = 40


class _Page:
    """The browser page an action was clicked on, captured before its first await.

    A click handler runs inside the slot of the button that fired it, and NiceGUI
    finds the client for ``ui.notify`` through that slot. The panels here rebuild
    their rows on a timer (the Loaded models cards every refresh), so by the time
    an unload or a reload has been awaited the button's card is usually gone.
    ``ui.notify`` then raised "The parent element this slot belongs to has been
    deleted", and NiceGUI's own error handler raised it a second time. The live
    log has it on 09-13, 09-15, 09-16 and twice on 09-22 (D69 §17).

    The client captured at entry outlives the card. ``with page:`` makes the
    page's own content slot the current one for the whole action, so the busy
    spinner and the result toast are drawn at page level and survive a rebuild
    of the card. After the await, a page whose browser has gone away is skipped
    rather than drawn into (NiceGUI's "Client has been deleted but is still
    being used"). With no page context at all (a direct call from a test),
    ``capture`` binds nothing and the calls behave as they always did.
    """

    def __init__(self, client: Any) -> None:
        self._client = client
        self._entered = False

    @classmethod
    def capture(cls) -> _Page:
        try:
            return cls(ui.context.client)
        except Exception:  # noqa: BLE001 - no page context: nothing to bind
            return cls(None)

    @property
    def alive(self) -> bool:
        """Whether drawing is still safe; always true when no page was bound."""
        if self._client is None:
            return True
        try:
            return not bool(self._client.is_deleted)
        except Exception:  # noqa: BLE001 - a check that cannot answer means "gone"
            return False

    def __enter__(self) -> _Page:
        if self._client is not None and self.alive:
            try:
                self._client.__enter__()
            except Exception:  # noqa: BLE001 - a drawing context must never block the action
                return self
            self._entered = True
        return self

    def __exit__(self, *_exc: object) -> None:
        if self._entered:
            self._entered = False
            with suppress(Exception):  # leaving a torn-down page must not mask the action
                self._client.__exit__(None, None, None)

    def notify(self, message: str, **kwargs: Any) -> None:
        if self.alive:
            ui.notify(message, **kwargs)

    def error(self, exc: BaseException, *, what: str) -> None:
        if self.alive:
            notify_error(exc, what=what)
        else:
            # The toast has nowhere to go; the log line notify_error would
            # have written still does.
            log.warning("gui action failed", what=what, error=str(exc), page="closed")


def _safe_gpus(ctx: GuiContext) -> list[Any]:
    try:
        return list(ctx.probe.list_gpus()) if ctx.probe is not None else []
    except Exception:  # noqa: BLE001 - a probe failure is a display gap, not an error
        return []


def _safe_ram() -> tuple[int, int]:
    try:
        from studioforge.core.gpu import system_ram

        return system_ram()
    except Exception:  # noqa: BLE001
        return (0, 0)


def render(ctx: GuiContext) -> None:
    with ui.column().classes("w-full gap-4 p-2"):
        _gpu_panel(ctx)
        _vram_holders_panel(ctx)
        _leases_panel(ctx)
        _broker_panel(ctx)
        _tenants_panel(ctx)
        _loaded_panel(ctx)
        _log_panel(ctx)


def overview_panels(ctx: GuiContext) -> None:
    """What the GPUs and the loaded models are doing now (the Overview page)."""
    _gpu_panel(ctx)
    _vram_holders_panel(ctx)
    _loaded_panel(ctx)


def placement_panels(ctx: GuiContext) -> None:
    """Who holds GPU memory on purpose: leases and registered tenants (the Placement page)."""
    _leases_panel(ctx)
    _broker_panel(ctx)
    _tenants_panel(ctx)


# ---------------------------------------------------------------------------
# GPUs
# ---------------------------------------------------------------------------


def _gpu_panel(ctx: GuiContext) -> None:
    ui.label("GPUs").classes("text-lg font-medium")
    ram = ui.label("").classes("text-xs opacity-70")
    container = ui.row().classes("w-full gap-3 flex-wrap")

    def refresh() -> None:
        gpus = _safe_gpus(ctx)
        total_ram, used_ram = _safe_ram()
        ram.set_text(st.ram_text(total_ram, used_ram))
        container.clear()
        with container:
            if not gpus:
                backend = getattr(ctx.probe, "backend", "unknown")
                ui.label(
                    f"No GPUs reported (probe backend: {backend}). "
                    "NVML may be unavailable — the gateway still runs, but the "
                    "planner cannot place models."
                ).classes("text-sm opacity-70")
                return
            for gpu in gpus:
                with ui.card().classes("min-w-[16rem] grow"):
                    ui.label(st.gpu_headline(gpu)).classes("font-medium text-sm")
                    ui.linear_progress(
                        value=st.vram_fraction(gpu), show_value=False, size="14px"
                    ).props("rounded")
                    for line in st.gpu_detail_lines(gpu):
                        ui.label(line).classes("text-xs opacity-80 font-mono")

    refresh()
    ui.timer(ctx.refresh_interval, refresh)


# ---------------------------------------------------------------------------
# VRAM holders
# ---------------------------------------------------------------------------


def _vram_holders_panel(ctx: GuiContext) -> None:
    """ "Who has my VRAM", including the answers that are not us.

    The GPU gauges above show that memory is gone; this shows who took it. It
    exists because on 2026-08-18 ~25 GiB was held by three llama-server
    children of a stray ``pytest`` run and no surface in the product could name
    them -- ``/api/status`` said ``llama-server.exe``, ``0 bytes``,
    ``is_ours: false``, which is three facts and no answer.

    Each row names the devices the memory is *on* with its per-GPU numbers
    (D39). The row used to list every device the process had a CUDA context on,
    which for llama.cpp is all of them: a 30 GiB model on two 5090s read as
    ``CUDA0,1,2,3`` and looked like it was touching the 3090s as well.

    Reclaim is offered for orphans only (parent dead: pure leak). A holder that
    belongs to a live foreign process is named, not killed -- something is
    still using it.
    """
    in_flight = {"busy": False}

    with ui.row().classes("w-full items-center gap-2"):
        ui.label("VRAM holders").classes("text-lg font-medium")
        ui.space()
        note = ui.label("").classes("text-xs opacity-70")
    container = ui.column().classes("w-full gap-1")

    async def refresh() -> None:
        if in_flight["busy"]:
            return
        in_flight["busy"] = True
        try:
            from studioforge.api.mgmt_routes import vram_holders as holders_route

            view = await holders_route(api_request(ctx))
        except Exception as exc:  # noqa: BLE001 - a probe gap is not an error card
            note.set_text(st.poll_failure_note(exc))
            return
        finally:
            in_flight["busy"] = False

        note.set_text(st.vram_holders_note(view))
        container.clear()
        with container:
            for holder in view.get("holders") or []:
                with ui.row().classes("w-full items-center gap-2 no-wrap"):
                    # The row truncates, and the tail of it (alias, or the exe
                    # directory of another install) is exactly what an operator
                    # needs to go and stop the thing. Hover gives it back.
                    ui.label(st.vram_holder_line(holder)).classes(
                        "text-xs font-mono opacity-80 grow truncate"
                    ).tooltip(st.vram_holder_tooltip(holder))
                    if st.vram_holder_is_reclaimable(holder):
                        ui.button(
                            "Reclaim",
                            icon="cleaning_services",
                            on_click=lambda: _reclaim_orphans(ctx, refresh),
                        ).props("outline dense color=negative").tooltip(
                            "Kill every orphaned llama-server (parent process gone) and "
                            "free its VRAM. Holders belonging to a live process are "
                            "never touched."
                        )

    ui.timer(max(2.0, ctx.refresh_interval), refresh)
    ui.timer(0.2, refresh, once=True)


async def _reclaim_orphans(ctx: GuiContext, refresh: Any) -> None:
    # The Reclaim button sits in a row the holders timer rebuilds (D69 §17).
    page = _Page.capture()
    with page:
        with busy(message="Reclaiming leaked VRAM…"):
            try:
                require_local_admin(ctx, "reclaim VRAM")
                from studioforge.api.mgmt_routes import vram_reclaim

                payload = await vram_reclaim(api_request(ctx), dry_run=False)
            except Exception as exc:  # noqa: BLE001
                page.error(exc, what="reclaim VRAM")
                return
        page.notify(
            f"killed {payload.get('killed', 0)} of {payload.get('orphans_found', 0)} orphan(s)",
            type="positive",
        )
    await refresh()


# ---------------------------------------------------------------------------
# Loaded models
# ---------------------------------------------------------------------------


async def _loaded_state(ctx: GuiContext) -> list[tuple[Any, dict[str, Any] | None, bool]]:
    """``(instance, introspection, pinned)`` for every running child."""
    supervisor = ctx.supervisor
    manager = ctx.manager
    if supervisor is None or manager is None:
        return []
    out: list[tuple[Any, dict[str, Any] | None, bool]] = []
    for instance in supervisor.list():
        introspection: dict[str, Any] | None
        try:
            introspection = await manager.introspect(instance.model_id)
        except Exception:  # noqa: BLE001 - a child that will not answer is still listed
            introspection = None
        pinned = False
        try:
            record = ctx.registry.resolve(instance.model_id) if ctx.registry else None
            pinned = bool(record.settings.pinned) if record is not None else False
        except Exception:  # noqa: BLE001
            pinned = False
        out.append((instance, introspection, pinned))
    return out


# ---------------------------------------------------------------------------
# GPU leases (D43)
# ---------------------------------------------------------------------------


def _leases_panel(ctx: GuiContext) -> None:
    """Standing GPU leases: which cards are held, by whom, and for how long."""
    ui.label("GPU leases").classes("text-lg font-medium")
    note = ui.label("").classes("text-xs opacity-70")
    container = ui.column().classes("w-full gap-1")

    def refresh() -> None:
        manager = ctx.manager
        if manager is None:
            # No manager wired (a degraded start, or the GUI test harness): an
            # empty panel, never an error card -- the whole tab must still
            # render, like every other panel here.
            note.set_text(st.leases_note([]))
            container.clear()
            return
        try:
            leases = list(manager.leases.all())
            container.clear()
            with container:
                for lease in leases:
                    with ui.row().classes("w-full items-center gap-2 no-wrap"):
                        ui.label(st.lease_line(lease)).classes("text-xs font-mono grow truncate")
                        ui.button(
                            icon="lock_open",
                            on_click=lambda lease_id=lease.id: _release_lease(
                                ctx, lease_id, refresh
                            ),
                        ).props("flat dense").tooltip(
                            "Release this lease now. The model stays loaded; the cards simply "
                            "stop being reserved for it."
                        )
        except Exception as exc:  # noqa: BLE001 - a book that will not answer is a stale note
            note.set_text(st.poll_failure_note(exc))
            return
        note.set_text(st.leases_note(leases))

    refresh()
    ui.timer(ctx.refresh_interval, refresh)


def _release_lease(ctx: GuiContext, lease_id: str, refresh: Any) -> None:
    # Plain def: the lease book is in-memory and ``release_lease`` is
    # synchronous, so there is nothing to await.
    try:
        require_local_admin(ctx, "release lease", lease_id)
        ctx.manager.release_lease(lease_id)
    except Exception as exc:  # noqa: BLE001
        notify_error(exc, what="release lease")
        return
    ui.notify(f"lease {lease_id} released", type="positive")
    refresh()


def _broker_panel(ctx: GuiContext) -> None:
    """The broker's queue (docs/BROKER.md); nothing on a server without a broker."""
    with panel_guard("The GPU queue"):
        broker_panel.render(ctx)


# ---------------------------------------------------------------------------
# Tenants (D77)
# ---------------------------------------------------------------------------


def _tenant_rows(ctx: GuiContext) -> list[dict[str, Any]]:
    registry = ctx.tenants
    if registry is None:
        return []
    return list(registry.views(reveal_urls=viewer_may_change_box(ctx)))


def _tenants_panel(ctx: GuiContext) -> None:
    """The other programs on these GPUs: declared or self-registered, with live health.

    Shown, never run: StudioForge has no launcher for a tenant (D79). A
    ``module`` row gets a Warm button that relays one POST to the module's own
    endpoint behind the same confirmation the other box-changing buttons use.
    """
    ui.label("Tenants").classes("text-lg font-medium")
    note = ui.label("").classes("text-xs opacity-70")
    container = ui.column().classes("w-full gap-1")

    def refresh() -> None:
        if not element_alive(container):
            return
        try:
            rows = _tenant_rows(ctx)
        except Exception as exc:  # noqa: BLE001 - a registry that will not answer is a stale note
            note.set_text(st.poll_failure_note(exc))
            return
        note.set_text(st.tenants_note(rows))
        container.clear()
        with container:
            for row in rows:
                with ui.row().classes("w-full items-center gap-2 no-wrap"):
                    ui.label(str(row.get("name"))).classes("font-medium text-sm")
                    label, colour = st.tenant_health_badge(row)
                    ui.badge(label, color=colour).classes("text-xs")
                    if row.get("registered"):
                        ui.badge("registered", color="accent").classes("text-xs").tooltip(
                            "This tenant announced itself over POST /api/tenants/register"
                        )
                    ui.label(st.tenant_line(row)).classes(
                        "text-xs font-mono opacity-80 grow truncate"
                    ).tooltip(str(row.get("notes") or ""))
                    if row.get("kind") == "module" and row.get("warm_registered"):
                        admin_control(
                            ui.button(
                                "Warm",
                                icon="local_fire_department",
                                on_click=lambda row=row: _warm_tenant_dialog(ctx, row, refresh),
                            ).props("outline dense"),
                            may_change=viewer_may_change_box(ctx),
                            what="warm a module",
                            tooltip=(
                                "Ask this module to load its models now, through its own warm "
                                "endpoint. StudioForge never starts the module itself."
                            ),
                        )

    refresh()
    ui.timer(max(2.0, ctx.refresh_interval), refresh)


def _warm_tenant_dialog(ctx: GuiContext, row: dict[str, Any], refresh: Any) -> None:
    """Confirm, then relay one warm request to the module (D77); never launch (D79)."""
    name = str(row.get("name"))
    with ui.dialog() as dialog, ui.card().classes("min-w-[28rem]"):
        ui.label(f"Warm {name}?").classes("font-medium")
        ui.label(st.tenant_warm_prompt(row)).classes("text-sm whitespace-pre-wrap opacity-80")

        async def confirm() -> None:
            page = _Page.capture()  # before the await (D69 §17)
            dialog.close()
            with page, single_flight(f"tenants.warm:{name}", f"warm of {name}") as claimed:
                if not claimed:
                    return
                with busy(message=f"Asking {name} to warm…"):
                    try:
                        require_local_admin(ctx, "warm a module", name)
                        registry = ctx.tenants
                        if registry is None:
                            raise RuntimeError("no tenant registry in this process")
                        payload = await registry.warm(name, requested_by="gui")
                    except Exception as exc:  # noqa: BLE001
                        page.error(exc, what="warm a module")
                        return
                page.notify(
                    f"{name} answered {payload.get('status_code')} to the warm request",
                    type="positive",
                )
                refresh()

        with ui.row().classes("justify-end gap-2 w-full"):
            ui.button("Cancel", on_click=dialog.close).props("flat")
            ui.button("Warm", on_click=confirm).props("color=primary")
    dialog.open()


def _loaded_panel(ctx: GuiContext) -> None:
    """Per-model live status, with the same detail LM Studio shows.

    Rendered as cards rather than a flat table because each model has a
    variable number of slots and each slot has its own activity line, prompt
    cache hit rate and drafting flag -- that does not fit a fixed grid.

    Poll discipline: a failed tick sets a stale marker and keeps the last good
    cards (an error card per tick would stack forever), and a tick that is
    still in flight is never doubled -- a slow child answering ``/slots``
    must not pile up concurrent refreshes.
    """
    loaded_ids: list[str] = []
    in_flight = {"busy": False}

    with ui.row().classes("w-full items-center gap-2 flex-wrap"):
        ui.label("Loaded models").classes("text-lg font-medium")
        ui.space()
        ui.button(
            "Unload all",
            icon="layers_clear",
            on_click=lambda: _unload_all_dialog(ctx, loaded_ids, refresh),
        ).props("outline dense color=negative").tooltip(
            "Unload every resident model and free all VRAM."
        )
        # D49-9: 'Restart engines' is how an installed engine actually reaches
        # the running children, so it is disabled with the engine controls
        # rather than left to fail with a red toast.
        admin_control(
            ui.button(
                "Restart engines",
                icon="autorenew",
                on_click=lambda: _restart_engines(ctx, refresh),
            ).props("outline dense"),
            may_change=viewer_may_change_box(ctx),
            what="restart engines",
            tooltip=st.RESTART_ENGINES_HELP,
        )
        ui.button(
            "Restart server",
            icon="power_settings_new",
            on_click=lambda: _restart_server_dialog(ctx, banner),
        ).props("outline dense color=warning").tooltip(st.RESTART_SERVER_WARNING)
    # Annotated because the "Restart server" handler above closes over it
    # before this line runs -- fine at runtime (the click cannot happen until
    # the page is built) but mypy needs the type stated.
    banner: ui.label = ui.label("").classes("text-sm text-warning").props('aria-live="polite"')
    stale = ui.label("").classes("text-xs text-warning").props('aria-live="polite"')
    container = ui.column().classes("w-full gap-2")

    async def refresh() -> None:
        # D50: every card's buttons hold this closure and call it after their
        # own await, and so does the timer. If the page was rebuilt while a
        # reload ran, ``container`` belongs to a page that no longer exists and
        # drawing into it raises NiceGUI's "the parent element this slot belongs
        # to has been deleted" -- which is what the 2026-08-30 reload logged.
        # The rebuilt page has its own panel and its own timer; this one has
        # simply nowhere to paint.
        if not element_alive(container):
            return
        if in_flight["busy"]:
            return
        in_flight["busy"] = True
        try:
            entries = await _loaded_state(ctx)
        except Exception as exc:  # noqa: BLE001 - degrade to stale, never stack
            stale.set_text(st.poll_failure_note(exc))
            return
        finally:
            in_flight["busy"] = False
        if not element_alive(container):
            return
        stale.set_text("")
        loaded_ids[:] = [instance.model_id for instance, _, _ in entries]
        # Once per repaint, not once per card: ``active()`` reads ``active.json``
        # and scans the install dir, and this runs on the refresh timer.
        active_engine = _active_engine_tag(ctx)
        container.clear()
        with container:
            if not entries:
                ui.label(
                    "Nothing loaded. A model loads on first use, or from the Models tab."
                ).classes("text-sm opacity-70")
                return
            for instance, introspection, pinned in entries:
                _loaded_card(ctx, instance, introspection, pinned, refresh, active_engine)

    ui.timer(ctx.refresh_interval, refresh)
    ui.timer(0.1, refresh, once=True)


def _active_engine_tag(ctx: GuiContext) -> str | None:
    """The build new loads will use, or ``None`` when it cannot be established.

    Every failure is ``None`` rather than an exception: this feeds a badge, and
    a dashboard that refuses to draw a model's card because the engine manager
    is missing, unreadable or absent has traded a missing badge for a missing
    panel. ``None`` simply means the per-child drift comparison has nothing to
    compare against and stays silent (D50).
    """
    manager = ctx.engine_manager
    if manager is None:
        return None
    try:
        active = manager.active()
    except Exception:  # noqa: BLE001 - a badge is never worth the card
        return None
    tag = getattr(active, "tag", None)
    return str(tag) if tag else None


def _loaded_card(
    ctx: GuiContext,
    instance: Any,
    introspection: dict[str, Any] | None,
    pinned: bool,
    refresh: Any,
    active_engine: str | None = None,
) -> None:
    with ui.card().classes("w-full"), ui.column().classes("w-full gap-1"):
        with ui.row().classes("w-full items-center gap-2 no-wrap"):
            ui.label(instance.model_id).classes("font-medium text-sm grow truncate")
            fp4_note = st.fp4_plan_note(instance)
            if fp4_note:
                # Informative, never alarming (DECISIONS D9): the model runs
                # correctly here, prompt processing is just faster on a card
                # with native FP4 acceleration.
                ui.badge("slower prefill", color="info").classes("text-xs").tooltip(
                    f"{fp4_note}. The model is fully supported on this GPU — generation "
                    "speed is unaffected; only prompt processing is slower than a "
                    "Blackwell card would be."
                )
            if st.is_speculative(introspection):
                ui.badge("draft", color="accent").classes("text-xs").tooltip(
                    "Speculative decoding is armed on this instance"
                )
            if pinned:
                ui.badge("pinned", color="accent").classes("text-xs")
            tier_badge = st.priority_badge_label(instance.priority)
            if tier_badge:
                # Only tiers above background get a badge: background is the
                # default every untiered load lands on, so badging it would put
                # a chip on every row and say nothing. The tier is in the detail
                # line below either way (D46/D48).
                ui.badge(tier_badge, color="secondary").classes("text-xs").tooltip(
                    st.priority_tooltip(instance.priority)
                )
            drift = engines.running_engine_badge(ctx, instance, active_engine)
            if drift:
                # D50, the per-child half of the D49 pin-vs-active badge: this
                # one says the activation has not reached *this* process yet.
                ui.badge(drift[0], color=drift[1]).classes("text-xs").tooltip(drift[2])
            # D50: lifecycle before activity -- a child mid-spawn has no slots
            # to be busy or idle in, and rendered "Idle" for the whole load.
            chip_label, chip_colour = st.instance_chip(instance, introspection)
            ui.badge(chip_label, color=chip_colour).classes("text-xs")
            ui.button(
                icon="push_pin",
                on_click=lambda model_id=instance.model_id, p=pinned: _toggle_pin(
                    ctx, model_id, p, refresh
                ),
            ).props("flat dense color=accent" if pinned else "flat dense").tooltip(
                st.pin_tooltip(pinned, auto_load_pinned=ctx.config.models.auto_load_pinned)
            )
            ui.button(
                icon="restart_alt",
                on_click=lambda model_id=instance.model_id: _restart_model(ctx, model_id, refresh),
            ).props("flat dense").tooltip(
                "Reload this model's llama-server child with its current settings. "
                "The planner runs again against current free VRAM."
            )
            ui.button(
                icon="stop_circle",
                on_click=lambda model_id=instance.model_id: _unload_one(ctx, model_id, refresh),
            ).props("flat dense color=negative").tooltip(
                "Unload this model and free its VRAM. It reloads on its next request."
            )
        ui.label(
            f"port {instance.port if instance.port is not None else st.UNKNOWN}"
            f" · actual ctx {st.actual_ctx_text(introspection)}"
            f" · {st.activity_slots_text(introspection)}"
            f" · {st.device_text(instance)}"
            f" · TTL {st.instance_ttl_text(instance, pinned=pinned)}"
            f" · tier {st.priority_label(instance.priority)}"
        ).classes("text-xs font-mono opacity-80")
        ui.label(
            f"active requests {instance.active_requests}"
            f" · total {instance.total_requests}"
            f" · last {instance.last_tokens_per_second or st.UNKNOWN} tok/s"
            f" · generated {st.tokens_generated(introspection)} tokens"
            f" · modalities {st.modalities_text(introspection)}"
            f" · build {st.build_info_text(introspection)}"
        ).classes("text-xs font-mono opacity-60")
        slots = st.activity_slot_rows(introspection)
        if slots:
            for slot in slots:
                ui.label(st.slot_line(slot)).classes("text-xs font-mono opacity-70 pl-2")
        if instance.last_error:
            ui.label(short_failure_text(instance.last_error)[:900]).classes(
                "text-xs text-negative whitespace-pre-wrap"
            )


# ---------------------------------------------------------------------------
# Unload / restart actions
#
# All of these are in-process calls on the shared object graph, and all of them
# are awaited with a spinner rather than run on the event loop: an unload waits
# for a child to exit and a reload waits for a 17 GiB model to come back, and
# either would freeze the panel for every viewer if it blocked.
# ---------------------------------------------------------------------------


async def _toggle_pin(ctx: GuiContext, model_id: str, pinned: bool, refresh: Any) -> None:
    # The pin button is on a card the refresh timer rebuilds (D69 §17).
    page = _Page.capture()
    with page:
        try:
            # A pin outlives the instance (boot autoload, reconciler), so it is a
            # box change under D32/D41, not residency.
            require_local_admin(ctx, "pin", model_id)
            updated, _ttl = await run_blocking(ctx.manager.set_pinned, model_id, not pinned)
        except Exception as exc:  # noqa: BLE001
            page.error(exc, what="pin")
            return
        page.notify(
            f"{updated.id} {'pinned' if updated.settings.pinned else 'unpinned'}", type="positive"
        )
    await refresh()


async def _unload_one(ctx: GuiContext, model_id: str, refresh: Any) -> None:
    # Captured before the await: the card this button sits on is rebuilt by
    # the refresh timer while the unload runs (D69 §17).
    page = _Page.capture()
    # Keyed per model (D50): unloading two different models at once is normal,
    # unloading the same one twice is a double-click racing a child's exit.
    with page, single_flight(f"models.unload:{model_id}", f"unload of {model_id}") as claimed:
        if not claimed:
            return
        with busy(message=f"Unloading {model_id}…"):
            try:
                # D55: the panel is the operator's, so a viewer who passes
                # D32 may unload a lease-held model; a remote viewer on an
                # open install gets the manager's 409 as a red toast.
                await ctx.manager.unload(model_id, force=viewer_may_change_box(ctx), source="gui")
            except Exception as exc:  # noqa: BLE001
                page.error(exc, what="unload")
                return
        page.notify(f"{model_id} unloaded", type="positive")
        await refresh()


async def _restart_model(ctx: GuiContext, model_id: str, refresh: Any) -> None:
    # Captured before the await, as in _unload_one (D69 §17).
    page = _Page.capture()
    # Keyed per model (D50): a minute-long reload behind a button that stays
    # enabled is the D50 double-click in miniature, but restarting a *different*
    # model meanwhile is a legitimate thing to want.
    with page, single_flight(f"models.restart:{model_id}", f"restart of {model_id}") as claimed:
        if not claimed:
            return
        with busy(message=f"Restarting {model_id}…"):
            try:
                # A force-load rather than unload-then-load: the planner runs
                # once against current free VRAM, and a failure never leaves the
                # model unloaded when it was working a moment ago.
                instance = await ctx.manager.load(model_id, force=True, source="gui")
            except Exception as exc:  # noqa: BLE001
                page.error(exc, what="restart model")
                return
        page.notify(f"{model_id} restarted on port {instance.port}", type="positive")
        await refresh()


def _unload_all_dialog(ctx: GuiContext, loaded_ids: list[str], refresh: Any) -> None:
    """Confirm first: this drops every resident model, pinned ones included."""
    with ui.dialog() as dialog, ui.card().classes("min-w-[28rem]"):
        ui.label("Unload all models?").classes("font-medium")
        ui.label(st.unload_all_prompt(loaded_ids)).classes("text-sm whitespace-pre-wrap opacity-80")

        async def confirm() -> None:
            page = _Page.capture()  # before the await (D69 §17)
            dialog.close()
            # D50: the dialog closes on the first click, but a second click
            # lands before it does often enough -- and this one stops every
            # child on the box.
            with page, single_flight("models.unload_all", "unload all") as claimed:
                if not claimed:
                    return
                with busy(message="Unloading every model…"):
                    try:
                        unloaded = await ctx.manager.unload_all(
                            force=viewer_may_change_box(ctx), source="gui"
                        )
                    except Exception as exc:  # noqa: BLE001
                        page.error(exc, what="unload all")
                        return
                page.notify(f"unloaded {len(unloaded)} model(s)", type="positive")
                await refresh()

        with ui.row().classes("justify-end gap-2 w-full"):
            ui.button("Cancel", on_click=dialog.close).props("flat")
            ui.button("Unload all", on_click=confirm).props("color=negative")
    dialog.open()


async def _restart_engines(ctx: GuiContext, refresh: Any) -> None:
    """Reload every loaded model's engine child, keeping the API up.

    Calls the management handler in-process rather than reimplementing its loop,
    so the GUI and the API cannot drift on what "restart the backend" means.

    Deliberately *not* ``only_stale_engine``: "Restart engines" is the control
    for a misbehaving child, and a child that is misbehaving on the active build
    is exactly the one a staleness filter would skip.
    """
    # Minutes of reloads: the viewer may well have reconnected or closed the
    # tab by the end, so the page is captured first (D69 §17).
    page = _Page.capture()
    # D50: minutes of reloads behind a button that never disables. Same key
    # shape as every other long action, so a second click is told, not obeyed.
    with page, single_flight("models.restart_engines", "engine restart") as claimed:
        if not claimed:
            return
        with busy(message="Restarting the inference engines…"):
            try:
                require_local_admin(ctx, "restart engines")
                from studioforge.api.admin_routes import restart_backend

                payload = await restart_backend(api_request(ctx))
            except Exception as exc:  # noqa: BLE001
                page.error(exc, what="restart engines")
                return
        page.notify(st.restart_backend_note(payload), type="positive", multi_line=True)
        await refresh()


def _restart_server_dialog(ctx: GuiContext, banner: Any) -> None:
    """Confirm, then hand the process off to the watchdog (or a respawn).

    Deliberately not a plain button: this is the one control on the panel that
    takes the gateway down, and every client talking to it sees a connection
    error. The dialog says so in those words.
    """
    with ui.dialog() as dialog, ui.card().classes("min-w-[30rem]"):
        ui.label("Restart the StudioForge server?").classes("font-medium")
        ui.label(st.RESTART_SERVER_WARNING).classes("text-sm opacity-80")

        async def confirm() -> None:
            page = _Page.capture()  # before the await (D69 §17)
            dialog.close()
            # D50: two restart requests are two respawn attempts racing one
            # dying process, which is how a restart turns into a box with no
            # gateway on it.
            with page, single_flight("server.restart", "server restart") as claimed:
                if not claimed:
                    return
                banner.set_text("Restarting the server… this page will reconnect by itself.")
                try:
                    require_local_admin(ctx, "restart server")
                    from studioforge.api.admin_routes import restart_server

                    # confirm=True is required by the endpoint; the dialog above
                    # is what that confirmation means here.
                    payload = await restart_server(api_request(ctx), confirm=True)
                except Exception as exc:  # noqa: BLE001
                    if element_alive(banner):
                        banner.set_text("")
                    page.error(exc, what="restart server")
                    return
                # The restart is what tears pages down; paint only what is left.
                if element_alive(banner):
                    banner.set_text(st.restart_server_note(payload))
                page.notify(st.restart_server_note(payload), type="warning", multi_line=True)

        with ui.row().classes("justify-end gap-2 w-full"):
            ui.button("Cancel", on_click=dialog.close).props("flat")
            ui.button("Restart server", on_click=confirm).props("color=negative")
    dialog.open()


# ---------------------------------------------------------------------------
# Live request log
# ---------------------------------------------------------------------------


def _log_panel(ctx: GuiContext) -> None:
    with ui.row().classes("items-center gap-3"):
        ui.label("Live log").classes("text-lg font-medium")
        level = ui.select(["ALL", "DEBUG", "INFO", "WARNING", "ERROR"], value="INFO").props(
            "dense outlined"
        )
    body = ui.label("").classes("w-full font-mono text-xs whitespace-pre-wrap sf-well p-2 rounded")

    def refresh() -> None:
        from studioforge.logging import RING_BUFFER

        wanted = None if level.value == "ALL" else str(level.value)
        entries = RING_BUFFER.tail(LOG_TAIL_LINES, wanted)
        if not entries:
            body.set_text("(no log lines yet)")
            return
        body.set_text("\n".join(st.log_line_text(entry) for entry in entries))

    refresh()
    ui.timer(max(1.0, ctx.refresh_interval), refresh)

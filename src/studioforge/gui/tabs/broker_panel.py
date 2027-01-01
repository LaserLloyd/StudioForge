"""The "GPU queue" section of the GPUs & placement page: the broker (docs/BROKER.md).

Drawn only when the server has a broker. Words and shapes are in
:mod:`studioforge.gui.broker_view`; this module reads, draws and switches.

The broker has a lock that the event loop must never wait for, so every document is
read in a worker thread that waits for it a short while only, and the page waits for
that thread no longer either. The switch is drawn from plain attributes and works
while the broker does not answer: turning it off is the kill switch.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import anyio
import anyio.to_thread
from nicegui import ui

from studioforge.broker.api import BASE, Call
from studioforge.broker.model import Caller
from studioforge.gui import broker_view as bv
from studioforge.gui import state as st
from studioforge.gui.tabs import (
    GuiContext,
    admin_control,
    apply_config_updates,
    element_alive,
    notify_error,
    require_local_admin,
    viewer_may_change_box,
)
from studioforge.logging import get_logger

log = get_logger(__name__)

#: The page is not read more often than this.
MIN_REFRESH_S = 3.0
#: A worker thread waits this long for the broker's lock ...
LOCK_WAIT_S = 2.0
#: ... and the page this long for the thread.
READ_WAIT_S = 3.0
DECISIONS = 20
#: Threads of the panel's own: one that hangs takes nothing from requests.
_pool = anyio.CapacityLimiter(2)


class BrokerBusy(RuntimeError):
    """The broker did not answer in time."""


def _caller() -> Caller:
    return Caller("owner", "admin")


def _ask(runtime: Any, name: str, query: dict[str, str] | None = None) -> dict[str, Any]:
    reply = runtime.api.handle(Call("GET", f"{BASE}/{name}", _caller(), query=query or {}))
    if reply.status != 200:
        body = reply.body if isinstance(reply.body, dict) else {}
        raise BrokerBusy(str(body.get("detail") or body.get("title") or f"HTTP {reply.status}"))
    return dict(reply.body)


def _locked(runtime: Any, work: Callable[[], Any]) -> Any:
    """In a worker thread: ``work`` under the broker's lock, or :class:`BrokerBusy`."""
    lock = runtime.service.changed
    if not lock.acquire(timeout=LOCK_WAIT_S):
        raise BrokerBusy("its lock is taken")
    try:
        return work()
    finally:
        lock.release()


def read_documents(runtime: Any) -> tuple[dict[str, Any], dict[str, Any]]:
    """``(state, decisions)``. Blocks: never on the event loop."""
    return _locked(
        runtime,
        lambda: (
            _ask(runtime, "state"),
            _ask(runtime, "decisions", {"limit": str(DECISIONS)}),
        ),
    )


def read_plan(runtime: Any) -> dict[str, Any]:
    """Blocks: never on the event loop."""
    return _locked(runtime, lambda: _ask(runtime, "plan"))


def read_rehearsal(runtime: Any) -> dict[str, Any]:
    """Blocks: never on the event loop."""
    return _locked(runtime, lambda: _ask(runtime, "rehearsal"))


async def in_worker(work: Callable[[], Any], wait_s: float = READ_WAIT_S) -> Any:
    """``work`` off the event loop; :class:`BrokerBusy` when it takes too long."""
    try:
        with anyio.fail_after(wait_s):
            return await anyio.to_thread.run_sync(work, limiter=_pool, abandon_on_cancel=True)
    except TimeoutError:
        raise BrokerBusy("no answer in time") from None


async def set_mode(ctx: GuiContext, mode: str) -> tuple[str, str] | None:
    """Save ``broker.mode`` as the settings page does, which switches it live.

    Returns what to tell the viewer, or ``None`` when nothing was changed. A way back
    to watching that cannot be saved still stops the broker deciding.
    """
    try:
        require_local_admin(ctx, "change the broker mode", mode, audit=False)
    except Exception as exc:  # noqa: BLE001
        notify_error(exc, what="GPU queue")
        return None
    runtime = ctx.api_state.broker
    try:
        await apply_config_updates(ctx, {"broker.mode": mode})
    except Exception as exc:  # noqa: BLE001
        notify_error(exc, what="save broker.mode")
        if mode != "observe":
            return None
        try:
            await runtime.switch("observe")
        except Exception as again:  # noqa: BLE001
            notify_error(again, what="stop the broker deciding")
            return None
        return (
            "The broker only watches now, but the setting could not be saved: after a restart "
            "it may decide again.",
            "warning",
        )
    return bv.mode_saved_note(mode, runtime.mode)


def on_screen(element: Any) -> bool:
    """Whether every tab around ``element`` is the one that is shown."""
    node = element
    while node.parent_slot is not None:
        parent = node.parent_slot.parent
        if isinstance(node, ui.tab_panel) and isinstance(parent, ui.tab_panels):
            shown = parent.value
            shown = shown.props.get("name") if isinstance(shown, ui.element) else shown
            if shown != node.props.get("name"):
                return False
        if "hidden" in parent.props:  # the shell's own tabs (shell.py)
            return False
        node = parent
    return True


async def _window_visible() -> bool:
    """Whether the browser tab is in front; ``True`` when it cannot be asked."""
    try:
        return await ui.run_javascript("document.visibilityState", timeout=1.0) != "hidden"
    except Exception:  # noqa: BLE001 - no answer is no reason to stop reading
        return True


def draw_documents(
    state: dict[str, Any], decisions: dict[str, Any], *, show_models: bool = False
) -> None:
    """The cards, the queue and the last decisions, into the current slot."""
    if line := bv.not_ready_line(state):
        ui.label(line).classes("text-xs text-warning")
    memory, warn = bv.host_memory_line(state.get("host_memory"))
    ui.label(memory).classes("text-xs text-warning" if warn else "text-xs opacity-70")

    with ui.row().classes("w-full gap-3 flex-wrap"):
        for card in bv.card_rows(state, show_models=show_models):
            with ui.card().classes("min-w-[16rem] grow gap-1"):
                ui.label(card.title).classes(
                    "font-medium text-sm text-warning" if card.warn else "font-medium text-sm"
                )
                for text in card.lines:
                    ui.label(text).classes("text-xs opacity-80")

    going = bv.preemption_rows(state, show_models=show_models)
    if going:
        ui.label("Making way").classes("text-sm font-medium")
        for text in going:
            ui.label(text).classes("text-xs")

    ui.label("Queue").classes("text-sm font-medium")
    waiting = bv.queue_rows(state)
    for text in waiting or ["Nobody is waiting."]:
        ui.label(text).classes("text-xs" if waiting else "text-xs opacity-70")

    ui.label("Last decisions").classes("text-sm font-medium")
    rows = decisions.get("decisions") or []
    now = state.get("generated_at")
    if not rows:
        ui.label("No decisions yet.").classes("text-xs opacity-70")
    for row in rows:
        ui.label(bv.decision_text(row, now)).classes("text-xs opacity-80")
    ui.label(bv.counters_line(decisions.get("counters"))).classes("text-xs opacity-70")


def render(
    ctx: GuiContext,
    *,
    shown: Callable[[], bool] = lambda: True,
    on_saved: Callable[[], None] = lambda: None,
) -> None:
    """Nothing at all on a server without a broker.

    ``shown`` says whether the page around it shows this section; ``on_saved`` runs after
    the switch saved ``broker.mode``.
    """
    runtime = getattr(ctx.api_state, "broker", None)
    if runtime is None:
        return
    may = viewer_may_change_box(ctx)
    in_flight = {"busy": False}

    with ui.column().classes("w-full gap-2") as section:
        with ui.row().classes("w-full items-center gap-2"):
            ui.label("GPU queue").classes("text-lg font-medium")
            ui.space()
            note = ui.label("").classes("text-xs text-warning")
        mode_line = ui.label("").classes("text-sm")
        with ui.row().classes("w-full items-center gap-3"):
            switch = admin_control(
                ui.switch(bv.SWITCH_LABEL, value=runtime.mode == "enforce"),
                may_change=may,
                what="change the broker mode",
                tooltip="Saved as broker.mode; it takes effect at once.",
            )
            rehearse_button = admin_control(
                ui.button("What would it do now?", icon="visibility").props("outline dense"),
                may_change=may,
                what="rehearse the broker",
                tooltip="Try the next round on a copy. Nothing is done.",
            )
        with ui.card().classes("w-full sf-warning-card").props('role="alert"') as warning:
            warning_text = ui.label("").classes("text-sm")
            keep = admin_control(
                ui.button(bv.WATCH_LABEL).props("outline dense"),
                may_change=may,
                what="change the broker mode",
                tooltip="Set broker.mode to observe and clear this warning.",
            )
        body = ui.column().classes("w-full gap-2")

    def draw_header() -> None:
        # Plain attributes: no lock, so this is current while the broker does not answer.
        head = bv.header(runtime.mode, runtime.held_back, runtime.stopped_because)
        mode_line.set_text(head.text)
        warning_text.set_text(head.warning)
        warning.set_visibility(bool(head.warning))
        keep.set_visibility(bool(runtime.held_back) and runtime.stopped_because is None)
        rehearse_button.set_visibility(not head.deciding and runtime.stopped_because is None)
        if switch.value != head.deciding:
            switch.set_value(head.deciding)
        if may:
            switch.set_enabled(head.can_turn_on)

    async def refresh(*, always: bool = False) -> None:
        if in_flight["busy"] or not element_alive(section):
            return
        if not shown() or not on_screen(section):
            return
        in_flight["busy"] = True
        try:
            draw_header()
            if not always and not await _window_visible():
                return
            try:
                state, decisions = await in_worker(lambda: read_documents(runtime))
            except Exception as exc:  # noqa: BLE001 - a stale section, never a broken page
                if element_alive(section):
                    note.set_text(st.poll_failure_note(exc))
                return
            if not element_alive(section):
                return
            draw_header()
            note.set_text("")
            body.clear()
            with body:
                draw_documents(state, decisions, show_models=may)
        except Exception as exc:  # noqa: BLE001 - a document it cannot draw is a note, too
            log.warning("gui: the GPU queue could not be drawn", error=str(exc))
            if element_alive(section):
                note.set_text(st.poll_failure_note(exc))
        finally:
            in_flight["busy"] = False

    async def apply(mode: str) -> None:
        said = await set_mode(ctx, mode)
        on_saved()
        if not element_alive(section):
            return
        if said is not None:
            ui.notify(said[0], type=said[1], multi_line=True)
        draw_header()
        await refresh(always=True)

    def confirm(mode: str) -> None:
        on = mode == "enforce"
        with section, ui.dialog() as dialog, ui.card().classes("max-w-[32rem]"):
            ui.label(bv.SWITCH_LABEL if on else "Stop deciding").classes("font-medium")
            ui.label(bv.CONFIRM_ON if on else bv.CONFIRM_OFF).classes("text-sm")

            async def yes() -> None:
                dialog.close()
                await apply(mode)

            with ui.row().classes("w-full justify-end gap-2"):
                ui.button("Cancel", on_click=dialog.close).props("flat")
                ui.button("Let it decide" if on else "Stop deciding", on_click=yes).props(
                    f"color={'primary' if on else 'negative'}"
                )
        dialog.open()

    def flipped(event: Any) -> None:
        wanted, deciding = bool(event.value), runtime.mode == "enforce"
        if wanted == deciding:
            return
        switch.set_value(deciding)  # it shows what is, until the change is confirmed
        confirm("enforce" if wanted else "observe")

    async def rehearse() -> None:
        try:
            require_local_admin(ctx, "rehearse the broker", audit=False)
            document = await in_worker(lambda: read_rehearsal(runtime))
            lines = bv.rehearsal_lines(document)
        except Exception as exc:  # noqa: BLE001
            if element_alive(section):
                with section:
                    notify_error(exc, what="what would it do")
            return
        if not element_alive(section):
            return
        with section, ui.dialog() as dialog, ui.card().classes("min-w-[24rem] max-w-[46rem]"):
            ui.label("What would it do now?").classes("font-medium")
            ui.label("Tried on a copy: nothing was done. Only the next round is shown.").classes(
                "text-xs opacity-70"
            )
            for line in lines:
                ui.label(line).classes("text-sm")
            with ui.row().classes("w-full justify-end"):
                ui.button("Close", on_click=dialog.close).props("flat")
        dialog.open()

    switch.on_value_change(flipped)
    rehearse_button.on_click(rehearse)
    keep.on_click(lambda: apply("observe"))

    draw_header()
    ui.timer(max(MIN_REFRESH_S, ctx.refresh_interval), refresh)
    ui.timer(0.2, refresh, once=True)

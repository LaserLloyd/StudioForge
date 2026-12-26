"""Logs tab: the server's own ring buffer, and each child's stderr.

Two sources, because they answer different questions. The ring buffer is what
StudioForge did; a model's log is what ``llama-server`` said -- and a load
failure explains itself there and nowhere else, which is why per-model logs are
reachable even for a model that is no longer running.

**Local viewers only (D55).** Both sources are prose written for the operator:
absolute paths, the data-dir layout, the model library's on-disk names, and
whatever a child wrote to stderr. That is the operator's own business and not a
remote viewer's, so this tab follows the D32 rule the box-changing controls
follow -- a browser on this machine, or an install with ``server.api_key`` set
(where reaching the panel at all took the key). The refusal is rendered in
place, and the refresh path checks again: a disabled widget is one websocket
frame from enabled, and this tab's whole content is the thing being withheld.
"""

from __future__ import annotations

import time
from typing import Any

from nicegui import ui

from studioforge.gui import state as st
from studioforge.gui.tabs import (
    REMOTE_VIEWER_NOTE,
    GuiContext,
    element_alive,
    require_local_admin,
    run_blocking,
    viewer_may_change_box,
)
from studioforge.gui.tabs import native as n
from studioforge.gui.tabs.kit import LogView
from studioforge.gui.tabs.widgets import copy_to_clipboard

SERVER_SOURCE = "StudioForge server"
#: Failures listed above the server's own log.
RECENT_FAILURES = 5
LEVELS = ("ALL", "DEBUG", "INFO", "WARNING", "ERROR")
LINE_CHOICES = (100, 200, 500, 1000, 2000)


def failure_text(failure: Any) -> str:
    """One failure for the box above the log: when, what, and the engine's words (D99)."""
    when = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(failure.at))
    text = f"{when}  {failure.summary}"
    if failure.recovered_at is not None:
        text += " A later start worked."
    return "\n".join([text, *(f"    {line}" for line in failure.output)])


def failures_for(supervisor: Any, model_id: str | None) -> list[Any]:
    """The failures to show: one model's last, or the most recent across all models."""
    if model_id is None:
        everything = getattr(supervisor, "failures", None)
        return list(everything())[:RECENT_FAILURES] if everything is not None else []
    finder = getattr(supervisor, "last_failure", None)
    failure = finder(model_id) if finder is not None else None
    return [failure] if failure is not None else []


async def _metrics_text(ctx: GuiContext) -> str:
    from studioforge.core.metrics import render_metrics

    return str(await render_metrics(ctx.api_state, per_key=viewer_may_change_box(ctx)))


def metrics_panel(ctx: GuiContext) -> None:
    """The Prometheus text the ``/metrics`` endpoint serves, collapsed by default."""
    from studioforge.gui.tabs.overview import server_root

    scrape = f"{server_root(ctx)}/metrics"
    details = n.Tag("details", cls="ui-details")
    with details:
        n.markup("Show the numbers", tag="summary")
        with n.Tag("div", cls="ui-details__body sf-stack"):
            n.note(
                "Point Prometheus, or any program that reads its format, at this address. It "
                "needs a key that can look, when sign-in is required."
            )
            n.note(scrape, cls="sf-mono")
            body = ui.label("").classes("sf-log")
            holder = {"text": ""}

            async def refresh() -> None:
                try:
                    holder["text"] = await _metrics_text(ctx)
                except Exception as exc:  # noqa: BLE001 - the panel reports, never crashes
                    holder["text"] = ""
                    body.set_text(f"The numbers are not available: {exc}")
                    return
                body.set_text(holder["text"] or "Nothing counted yet.")

            with n.actions():
                n.button("Read again", refresh, icon="refresh-cw")
                n.button("Copy", lambda: copy_to_clipboard(holder["text"]), icon="copy")

    async def toggled(event: Any) -> None:
        if event.args:
            await refresh()

    # Read when opened, not on every page load: building the text asks each
    # loaded model for its own counters.
    details.on("toggle", toggled, js_handler="(e) => emit(e.target.open)")


def render(ctx: GuiContext) -> None:
    if not viewer_may_change_box(ctx):
        with n.box():
            n.Tag("strong", "Logs are not shown to a remote viewer")
            n.note(
                "The server log and each model's llama-server output carry absolute "
                "paths and this box's layout, so " + REMOTE_VIEWER_NOTE
            )
        return

    model_ids: list[str] = []
    try:
        if ctx.registry is not None:
            model_ids = [r.id for r in ctx.registry.all() if not r.is_virtual]
    except Exception:  # noqa: BLE001
        model_ids = []

    with n.box():
        with n.Tag("div", cls="sf-row"):
            source = ui.select(
                [SERVER_SOURCE, *model_ids], value=SERVER_SOURCE, label="From", with_input=True
            )
            source.props("dense outlined").classes("sf-grow")
            level = ui.select(list(LEVELS), value="INFO", label="At least")
            level.props("dense outlined").classes("w-28")
            count = ui.select(list(LINE_CHOICES), value=200, label="Lines")
            count.props("dense outlined").classes("w-24")
            follow = ui.checkbox("Follow", value=True)
            n.button("Refresh", lambda: refresh(), icon="refresh-cw")
        stale = n.note(cls="sf-warn")
        with n.Tag("div", cls="ui-callout ui-callout--warning") as failure_box, n.Tag("div"):
            failure_title = n.Tag("strong", cls="ui-callout__title")
            failure_body = n.Tag("p", cls="sf-pre")
        failure_box.set_visibility(False)
        view = LogView()
        body = view.element
        path_label = n.note(cls="sf-mono")

    async def refresh() -> None:
        # Driven by the Follow timer, so a panel_guard card would stack one per
        # tick forever. Report staleness in place and keep the last good body.
        #
        # D50: the staleness label belongs to the same panel as the body, so the
        # liveness check goes here rather than only inside -- writing "log view
        # is stale" into a page that no longer exists helps nobody.
        if not element_alive(body):
            return
        try:
            await _refresh_once()
        except Exception as exc:  # noqa: BLE001 - a poll must never kill the tab
            stale.set_text(f"log view is stale: {exc}")
            return
        stale.set_text("")

    def show_failures(model_id: str | None) -> None:
        found = failures_for(ctx.supervisor, model_id)
        failure_box.set_visibility(bool(found))
        if found:
            failure_title.set_text(
                "Why this model last failed" if model_id else "Models that failed recently"
            )
            failure_body.set_text("\n\n".join(failure_text(f) for f in found))

    async def _refresh_once() -> None:
        # Checked again here, not only in ``render``: the controls above live in
        # a page a websocket can re-enable, and this is the function that
        # actually reads the files.
        require_local_admin(ctx, "reading the server and model logs", audit=False)
        # D50: a timer body that awaits file I/O, so the page can be rebuilt
        # underneath it mid-tick. Checked on entry (cheap, and this is also
        # reached from the source/level pickers) and again after the awaits,
        # because that is the window that actually opens.
        if not element_alive(body):
            return
        lines = int(count.value or 200)
        show_failures(None if source.value == SERVER_SOURCE else str(source.value))
        if source.value == SERVER_SOURCE:
            from studioforge.logging import RING_BUFFER

            wanted = None if level.value == "ALL" else str(level.value)
            entries = RING_BUFFER.tail(lines, wanted)
            path_label.set_text(f"{st.count_of(len(entries), 'line')}, kept in memory")
            view.show([st.log_line_text(entry) for entry in entries], what=(None, wanted, lines))
            return
        model_id = str(source.value)
        supervisor = ctx.supervisor
        if supervisor is None:
            view.show(["(supervisor unavailable)"], what=None)
            return
        # File I/O off the event loop: a 100k-line log would otherwise stall
        # every other viewer of the panel.
        text_lines: list[str] = await run_blocking(supervisor.tail_log, model_id, lines)
        path: Any = await run_blocking(supervisor.log_path, model_id)
        if not element_alive(body):
            return
        path_label.set_text(str(path) if path else "(no log file yet)")
        view.show(text_lines, what=(model_id, lines))

    async def tick() -> None:
        if follow.value:
            await refresh()

    for widget in (source, level, count):
        widget.on_value_change(lambda _: refresh())

    ui.timer(0.1, refresh, once=True)
    ui.timer(max(2.0, ctx.refresh_interval), tick)

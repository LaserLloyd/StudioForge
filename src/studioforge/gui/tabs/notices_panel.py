"""The inbox on Status: notices, "mark as read", and a webhook test (D104)."""

from __future__ import annotations

import time
from typing import Any

from nicegui import ui

from studioforge.gui.tabs import (
    GuiContext,
    element_alive,
    notify_error,
    require_local_admin,
    run_blocking,
    viewer_may_change_box,
)

#: Severity -> (icon, colour).
LOOK: dict[str, tuple[str, str]] = {
    "info": ("info", "primary"),
    "warning": ("warning", "warning"),
    "error": ("error", "negative"),
}
SHOWN = 30
EMPTY = "Nothing to report."


def when(stamp: float) -> str:
    return time.strftime("%d %b %H:%M", time.localtime(stamp))


def heading(counts: dict[str, int]) -> str:
    return f"Notices ({counts['unread']} unread)" if counts["unread"] else "Notices"


async def snapshot(ctx: GuiContext) -> tuple[list[dict[str, Any]], dict[str, int]]:
    store = ctx.api_state.notices.store
    rows = await run_blocking(store.recent, limit=SHOWN)
    return rows, await run_blocking(store.counts)


async def mark_read(ctx: GuiContext, ids: list[int] | None = None) -> int:
    require_local_admin(ctx, "mark notices as read", audit=False)
    return int(await run_blocking(ctx.api_state.notices.store.mark_read, ids))


async def send_test(ctx: GuiContext) -> dict[str, Any]:
    require_local_admin(ctx, "test the notice webhook")
    return await ctx.api_state.notices.test()


def render(ctx: GuiContext) -> None:
    """Nothing at all for a viewer who may not change the box: notices name keys and paths."""
    service = getattr(ctx.api_state, "notices", None)
    if service is None or not viewer_may_change_box(ctx):
        return
    with ui.card().classes("w-full"):
        # Open when something unread is waiting, so it is seen without a click.
        unread = service.store.counts()["unread"]
        with ui.expansion("Notices", icon="notifications", value=bool(unread)).classes(
            "w-full"
        ) as box:
            body = ui.column().classes("w-full gap-2")
            with ui.row().classes("w-full items-center gap-2"):
                everything = ui.button("Mark all as read", icon="done_all").props(
                    "flat dense no-caps"
                )
                if service.webhook_status()["configured"]:

                    async def test() -> None:
                        try:
                            result = await send_test(ctx)
                        except Exception as exc:  # noqa: BLE001 - say it, do not crash
                            notify_error(exc)
                            return
                        ui.notify(
                            f"Webhook test: {result['detail']}",
                            type="positive" if result["ok"] else "negative",
                        )

                    ui.button("Send a test", icon="send", on_click=test).props(
                        "flat dense no-caps"
                    ).tooltip("POSTs one test notice to notices.webhook_url")
    seen: dict[str, Any] = {"rows": None}

    async def paint() -> None:
        if not element_alive(body):
            return
        rows, counts = await snapshot(ctx)
        box.set_text(heading(counts))
        if rows == seen["rows"]:
            return  # rebuilding would move the page under the reader
        seen["rows"] = rows
        body.clear()
        with body:
            if not rows:
                ui.label(EMPTY).classes("text-sm opacity-70")
            for row in rows:
                _row(row)

    def _row(row: dict[str, Any]) -> None:
        icon, colour = LOOK.get(row["severity"], LOOK["info"])
        if not row["active"]:
            icon, colour = "check_circle", "positive"
        with ui.row().classes("w-full items-start gap-2 no-wrap"):
            ui.icon(icon, color=colour).classes("mt-1 shrink-0")
            with ui.column().classes("gap-0 grow"):
                weight = "" if row["read"] else " font-medium"
                ui.label(row["message"]).classes("text-sm break-all" + weight)
                state = (
                    f"resolved {when(row['resolved_at'])}"
                    if row["resolved_at"]
                    else f"since {when(row['raised_at'])}. {row['action']}"
                )
                ui.label(state).classes("text-xs opacity-70")
            if not row["read"]:

                async def read(notice_id: int = row["id"]) -> None:
                    try:
                        await mark_read(ctx, [notice_id])
                    except Exception as exc:  # noqa: BLE001
                        notify_error(exc)
                        return
                    await paint()

                ui.button(icon="done", on_click=read).props(
                    "flat dense round aria-label='Mark as read'"
                ).tooltip("Mark as read")

    async def read_all() -> None:
        try:
            await mark_read(ctx)
        except Exception as exc:  # noqa: BLE001
            notify_error(exc)
            return
        await paint()

    everything.on_click(read_all)
    ui.timer(0.1, paint, once=True)
    ui.timer(max(10.0, ctx.refresh_interval), paint)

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
from studioforge.gui.tabs import native as n

#: Severity -> (icon, tone).
LOOK: dict[str, tuple[str, str]] = {
    "info": ("info", "info"),
    "warning": ("triangle-alert", "warn"),
    "error": ("circle-x", "bad"),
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
    # Open when something unread is waiting, so it is seen without a click.
    unread = service.store.counts()["unread"]
    with n.Tag("details", cls="ui-details sf-notices", open=bool(unread) or None):
        with n.Tag("summary"):
            title = n.Tag("span", heading(service.store.counts()))
        with n.Tag("div", cls="ui-details__body sf-stack"):
            body = n.Tag("div", cls="sf-rows")
            with n.actions():
                everything = n.button("Mark all as read", lambda: read_all(), icon="check")
                if service.webhook_status()["configured"]:

                    async def test() -> None:
                        try:
                            result = await send_test(ctx)
                        except Exception as exc:  # noqa: BLE001 - say it, do not crash
                            notify_error(exc)
                            return
                        ui.notify(
                            f"Test notice: {result['detail']}",
                            type="positive" if result["ok"] else "negative",
                        )

                    n.button(
                        "Send a test",
                        test,
                        icon="send",
                        variant="ghost",
                        title="Sends one test notice to the address in Settings, Notices and logs",
                    )
    seen: dict[str, Any] = {"rows": None}

    async def paint() -> None:
        if not element_alive(body):
            return
        rows, counts = await snapshot(ctx)
        title.set_text(heading(counts))
        everything.set_visibility(bool(counts["unread"]))
        if rows == seen["rows"]:
            return  # rebuilding would move the page under the reader
        seen["rows"] = rows
        body.clear()
        with body:
            if not rows:
                n.note(EMPTY)
            for row in rows:
                _row(row)

    def _row(row: dict[str, Any]) -> None:
        icon, tone = LOOK.get(row["severity"], LOOK["info"])
        if not row["active"]:
            icon, tone = "circle-check", "good"
        with n.Tag("div", cls="sf-row"):
            n.markup(n.icon_html(icon), tag="span", cls=f"sf-ico sf-{tone}")
            with n.Tag("div", cls="sf-row__text"):
                n.Tag("span" if row["read"] else "strong", row["message"])
                n.note(
                    f"Solved {when(row['resolved_at'])}"
                    if row["resolved_at"]
                    else f"{row['action']} Since {when(row['raised_at'])}."
                )
            if not row["read"]:

                async def read(notice_id: int = row["id"]) -> None:
                    try:
                        await mark_read(ctx, [notice_id])
                    except Exception as exc:  # noqa: BLE001
                        notify_error(exc)
                        return
                    await paint()

                n.button("", read, icon="check", variant="ghost", label="Mark as read")

    async def read_all() -> None:
        try:
            await mark_read(ctx)
        except Exception as exc:  # noqa: BLE001
            notify_error(exc)
            return
        await paint()

    ui.timer(0.1, paint, once=True)
    ui.timer(max(10.0, ctx.refresh_interval), paint)

# SPDX-License-Identifier: MIT-0
"""The Status page's warning while the table of GPU leases cannot be read (D111)."""

from __future__ import annotations

from typing import Any

from nicegui import ui

from studioforge.gui.tabs import (
    GuiContext,
    admin_control,
    notify_error,
    require_local_admin,
    viewer_may_change_box,
)

WORDS = {
    "unreadable": "The table of GPU leases cannot be read. Every GPU counts as leased: no model is "
    "loaded and no lease is given. Loaded models go on serving. The server tries again every 30 s.",
    "damaged_rows": "Stored GPU leases are damaged. Their GPUs count as leased by somebody unknown "
    "(see Settings, Graphics cards); the other GPUs work as ever.",
    "declared_empty": "The table of GPU leases cannot be read and was declared empty. Models load; "
    "leases do not survive a restart until it can be read again.",
}


def table_of(ctx: GuiContext) -> str:
    return str(getattr(getattr(ctx.manager, "leases", None), "table", "ok"))


def declare(ctx: GuiContext) -> int:
    from studioforge.api.app import tell_lease_table

    require_local_admin(ctx, "declare the lease table empty")
    standing = int(ctx.manager.leases.declare_empty())
    tell_lease_table(ctx.api_state)
    return standing


def render(ctx: GuiContext) -> None:
    with ui.card().classes("w-full sf-warning-card").props('role="alert"') as card:
        ui.label("GPU leases cannot be read").classes("font-medium")
        words = ui.label("").classes("text-sm")

        def ask() -> None:
            with card, ui.dialog() as dialog, ui.card().classes("max-w-[32rem]"):
                ui.label("Is no program using a GPU under a lease?").classes("font-medium")
                ui.label("One that is would lose its GPU to the next model load.")

                def yes() -> None:
                    dialog.close()
                    try:
                        declare(ctx)
                    except Exception as exc:  # noqa: BLE001
                        notify_error(exc, what="declare the lease table empty")
                    show()

                with ui.row().classes("w-full justify-end gap-2"):
                    ui.button("Cancel", on_click=dialog.close).props("flat")
                    ui.button("No GPU is in use", on_click=yes).props("color=negative")
            dialog.open()

        button: Any = admin_control(
            ui.button("Declare it empty", on_click=ask).props("outline dense"),
            may_change=viewer_may_change_box(ctx),
            what="declare the lease table empty",
        )

    def show() -> None:
        table = table_of(ctx)
        card.set_visibility(table != "ok")
        words.set_text(WORDS.get(table, ""))
        button.set_visibility(table in ("unreadable", "damaged_rows"))

    show()
    ui.timer(5.0, show)

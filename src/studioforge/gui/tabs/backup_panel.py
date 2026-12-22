"""The "Backup and restore" card on the Config page (D102).

Download the settings as a zip; upload one, read what it would change, then
confirm. The work is the same code the API routes run.
"""

from __future__ import annotations

from typing import Any

from nicegui import ui

from studioforge.api.backup_routes import plan_for, restore_on
from studioforge.core import backup as backups
from studioforge.gui.tabs import (
    GuiContext,
    admin_control,
    audit_panel,
    notify_error,
    remote_viewer_banner,
    require_local_admin,
    run_blocking,
    viewer_is_local_admin,
    viewer_may_change_box,
)
from studioforge.gui.tabs.widgets import confirm

BACKUP_NOTE = (
    "One zip with the settings, each model's saved settings, tags and notes, your virtual "
    "models, engine rules and benchmark results. Engine builds and model files are not in it "
    "(custom engines are only listed). API keys, accounts, the MCP PIN and the Hugging Face "
    "token are left out, and a restore keeps the ones this install has."
)
REPLACE_LABEL = "Also remove settings, notes, rules and virtual models not in the backup"


async def make_backup(ctx: GuiContext) -> tuple[str, bytes]:
    require_local_admin(ctx, "make a settings backup")
    notices = getattr(ctx.api_state, "notices", None)
    try:
        payload = await run_blocking(backups.create_backup, ctx.config, ctx.api_state.db)
    except Exception as exc:
        if notices is not None:
            notices.backup_result(exc)
        raise
    if notices is not None:
        notices.backup_result(None)
    audit_panel(ctx, "panel.backup_create", f"{len(payload)} bytes")
    return backups.backup_name(), payload


async def preview_restore(ctx: GuiContext, data: bytes, *, replace: bool) -> backups.Plan:
    require_local_admin(ctx, "read a settings backup")
    return await plan_for(
        ctx.api_state,
        data,
        mode="replace" if replace else "merge",
        local_admin=viewer_is_local_admin(ctx),
    )


async def apply_backup(ctx: GuiContext, data: bytes, *, replace: bool) -> dict[str, Any]:
    require_local_admin(ctx, "restore a settings backup")
    # Planned again at the moment of applying: the dry run may be old.
    plan = await preview_restore(ctx, data, replace=replace)
    result = await restore_on(ctx.api_state, plan)
    audit_panel(ctx, "panel.backup_restore", plan.mode)
    return result


def backup_card(ctx: GuiContext) -> None:
    may_change = viewer_may_change_box(ctx)
    with ui.card().classes("w-full"):
        ui.label("Backup and restore").classes("text-lg font-medium")
        ui.label(BACKUP_NOTE).classes("text-xs opacity-70")
        if not may_change:
            remote_viewer_banner()

        async def download() -> None:
            try:
                name, payload = await make_backup(ctx)
            except Exception as exc:  # noqa: BLE001
                notify_error(exc, what="make a backup")
                return
            ui.download(payload, name, "application/zip")

        admin_control(
            ui.button("Download a backup", icon="download", on_click=download).props("outline"),
            may_change=may_change,
            what="Download a backup",
        )
        if not may_change:
            return

        uploaded: dict[str, bytes] = {}
        ui.label("Restore from a backup").classes("text-sm font-medium")
        replace = ui.checkbox(REPLACE_LABEL, value=False)
        report = ui.label("").classes("text-xs font-mono whitespace-pre-wrap")
        report.props('aria-live="polite"')

        async def preview() -> None:
            restore_button.disable()
            data = uploaded.get("data")
            if data is None:
                return
            try:
                plan = await preview_restore(ctx, data, replace=bool(replace.value))
            except Exception as exc:  # noqa: BLE001
                report.set_text("")
                notify_error(exc, what="read the backup")
                return
            report.set_text(backups.plan_to_text(plan.to_dict()))
            if not plan.empty:
                restore_button.enable()

        async def received(event: Any) -> None:
            uploaded["data"] = await event.file.read()
            upload.reset()
            await preview()

        async def restore() -> None:
            data = uploaded.get("data")
            if data is None:
                return
            if not await confirm(
                "Restore these settings?",
                "The changes listed are applied together. The current settings are backed up "
                "into the data directory first.",
                action="Restore",
            ):
                return
            try:
                result = await apply_backup(ctx, data, replace=bool(replace.value))
            except Exception as exc:  # noqa: BLE001
                notify_error(exc, what="restore the backup")
                return
            uploaded.clear()
            restore_button.disable()
            text = backups.plan_to_text(result)
            if result["applied"]:
                text = f"Restored. Previous settings saved to {result['auto_backup']}\n{text}"
            report.set_text(text)
            ui.notify(
                "Settings restored" if result["applied"] else "Nothing to change", type="positive"
            )

        upload = ui.upload(
            label="Choose a backup zip",
            auto_upload=True,
            max_file_size=backups.MAX_ARCHIVE_BYTES,
            on_upload=received,
            on_rejected=lambda _e: ui.notify(
                "That file is too large to be a settings backup", type="negative"
            ),
        ).props("accept=.zip flat bordered")
        restore_button = ui.button("Restore these changes", icon="restore", on_click=restore)
        restore_button.props("color=primary").disable()
        replace.on_value_change(lambda _e: preview())

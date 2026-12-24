"""The Models page's upkeep controls: verify files, tags and note, disk use (D100).

The drawer's "Files & notes" section and the "Disk use" dialog. Both call what the API
calls (:mod:`studioforge.api.model_files_routes`, :mod:`studioforge.core.model_files`), so
the panel, ``sfctl`` and an agent see one job queue and one result.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any, Final

from nicegui import ui

from studioforge.core import model_files
from studioforge.core.model_notes import ModelNote, ModelNotes, clean_tags
from studioforge.gui import state as st
from studioforge.gui.tabs import (
    GuiContext,
    admin_control,
    notify_error,
    panel_guard,
    require_local_admin,
    run_blocking,
    viewer_may_change_box,
)
from studioforge.gui.tabs import native as n
from studioforge.logging import get_logger

log = get_logger(__name__)

#: verdict -> (what the badge says, colour, one sentence)
VERDICTS: Final[Mapping[str, tuple[str, str, str]]] = {
    model_files.VERIFIED: (
        "verified",
        "positive",
        "Every file matches the sha256 recorded when it was downloaded.",
    ),
    model_files.PARTLY_VERIFIED: (
        "partly verified",
        "warning",
        "Some files have no recorded sha256; those only passed the structural check.",
    ),
    model_files.NO_RECORDED_HASH: (
        "no recorded hash",
        "warning",
        "There is no sha256 to compare with. The GGUF structure is complete, which does not "
        "prove the contents.",
    ),
    model_files.DAMAGED: (
        "damaged",
        "negative",
        "A file is not what was downloaded, or is not a complete GGUF. Download it again.",
    ),
    model_files.UNAVAILABLE: (
        "unavailable",
        "negative",
        "A file is missing or cannot be read right now.",
    ),
}


def notes_by_id(ctx: GuiContext) -> dict[str, ModelNote]:
    """Every model's tags and note; empty when they cannot be read (never a broken table)."""
    if ctx.db is None:
        return {}
    try:
        return ModelNotes(ctx.db).all()
    except Exception as exc:  # noqa: BLE001
        log.debug("model notes unavailable", error=str(exc))
        return {}


def progress_text(job: Mapping[str, Any]) -> str:
    """One line for a job in flight."""
    if job.get("state") == "queued":
        return "Waiting for the verification before this one."
    progress = job.get("progress") or {}
    text = (
        f"{progress.get('file') or 'reading'} · "
        f"{st.format_bytes(progress.get('bytes_done') or 0)} of "
        f"{st.format_bytes(progress.get('bytes_total') or 0)}"
    )
    if progress.get("speed_bps"):
        text += f" · {st.format_bytes(progress['speed_bps'])}/s"
    if progress.get("eta_s") is not None:
        text += f" · {st.format_duration(progress['eta_s'])} left"
    return text


# ---------------------------------------------------------------------------
# The drawer section
# ---------------------------------------------------------------------------


def files_section(ctx: GuiContext, record: Any, on_change: Callable[[], Any]) -> None:
    with n.fold("Files & notes"):
        with panel_guard("Tags and note"):
            _notes_form(ctx, record, on_change)
        with panel_guard("File check"):
            _verify_box(ctx, record)


def _notes_form(ctx: GuiContext, record: Any, on_change: Callable[[], Any]) -> None:
    if ctx.db is None:
        return
    from studioforge.gui.tabs.dashboard import _Page

    current = ModelNotes(ctx.db).get(record.id)
    ui.label(
        "Yours, for finding models again. Never a launch setting: saving does not reload anything."
    ).classes("text-xs opacity-70")
    tags = (
        ui.input("Tags, separated by commas", value=", ".join(current.tags))
        .props("dense outlined")
        .classes("w-full")
    )
    note = (
        ui.textarea("Note", value=current.note).props("dense outlined autogrow").classes("w-full")
    )

    async def save() -> None:
        page = _Page.capture()  # the drawer may be rebuilt while this is saving
        try:
            require_local_admin(ctx, "change a model's tags or note")
            wanted = clean_tags(str(tags.value or "").split(","))
            saved = await run_blocking(
                lambda: ModelNotes(ctx.db).save(record.id, tags=wanted, note=note.value or "")
            )
        except Exception as exc:  # noqa: BLE001 - the refusal is the useful part
            with page:
                page.error(exc, what="save tags and note")
            return
        tags.set_value(", ".join(saved.tags))
        with page:
            page.notify(f"tags and note saved for {record.id}", type="positive")
        on_change()

    button = ui.button("Save tags and note", icon="save", on_click=save).props(
        "outline dense no-caps"
    )
    admin_control(button, may_change=viewer_may_change_box(ctx), what="change tags")


def _verify_box(ctx: GuiContext, record: Any) -> None:
    if ctx.api_state is None or ctx.db is None:
        return
    from studioforge.api import model_files_routes as routes

    target = routes._with_files(ctx.api_state, record)
    ui.separator()
    if target.id != record.id:
        ui.label(f"The files are {target.id}'s.").classes("text-xs opacity-70")
    result = ui.column().classes("w-full gap-1")
    bar = ui.linear_progress(value=0, show_value=False, size="8px").props("rounded")
    line = ui.label("").classes("text-xs font-mono opacity-80")
    seen: dict[str, Any] = {"active": None}

    async def paint_result() -> None:
        last = await run_blocking(model_files.last_check, ctx.db, target, ctx.config.model_dirs())
        result.clear()
        with result:
            _draw_result(last)

    async def tick() -> None:
        job = routes.verify_jobs(ctx.api_state).active_for(target.id)
        active = job is not None
        bar.set_visibility(active)
        line.set_visibility(active)
        stop.set_visibility(active)
        start.set_visibility(not active)
        if job is not None:
            payload = job.to_dict()
            bar.set_value(payload["progress"]["fraction"])
            line.set_text(progress_text(payload))
        if seen["active"] is not active:
            seen["active"] = active
            await paint_result()

    async def begin() -> None:
        try:
            require_local_admin(ctx, "verify files")
            routes.start_verify(ctx.api_state, record)
        except Exception as exc:  # noqa: BLE001
            notify_error(exc, what="verify files")
            return
        await tick()

    async def cancel() -> None:
        jobs = routes.verify_jobs(ctx.api_state)
        try:
            require_local_admin(ctx, "stop a verification")
            job = jobs.active_for(target.id)
            if job is not None:
                jobs.cancel(job)
        except Exception as exc:  # noqa: BLE001
            notify_error(exc, what="stop the verification")
            return
        await tick()

    with ui.row().classes("gap-2"):
        start = ui.button("Verify files", icon="fact_check", on_click=begin).props(
            "outline dense no-caps"
        )
        stop = ui.button("Stop", icon="stop", on_click=cancel).props("outline dense no-caps")
    may_change = viewer_may_change_box(ctx)
    admin_control(
        start,
        may_change=may_change,
        what="verify files",
        tooltip="Read every byte again and compare it with the recorded sha256. Runs in the "
        "background; a 40 GB model takes a minute or two on a fast drive.",
    )
    admin_control(stop, may_change=may_change, what="stop a verification")
    for widget in (bar, line, stop):
        widget.set_visibility(False)
    ui.timer(0.05, tick, once=True)
    ui.timer(1.0, tick)


def _draw_result(last: Mapping[str, Any]) -> None:
    verdict = VERDICTS.get(str(last.get("verdict") or ""))
    with ui.row().classes("items-center gap-2"):
        if verdict is None:
            ui.badge("not verified yet", color="grey").classes("text-xs")
        else:
            text, colour, sentence = verdict
            ui.badge(text, color=colour).classes("text-xs")
            if last.get("checked_at"):
                ui.label(f"checked {st.format_when(last['checked_at'])}").classes(
                    "text-xs opacity-70"
                )
            ui.label(sentence).classes("text-xs")
    if last.get("changed_since"):
        ui.label("A file has changed since this check, so run it again.").classes(
            "text-xs text-warning"
        )
    for entry in last.get("files") or []:
        status = str(entry.get("status"))
        recorded = "sha256 recorded" if entry.get("has_recorded_hash") else "no sha256 recorded"
        ui.label(f"{entry.get('file')} · {recorded} · {status.replace('_', ' ')}").classes(
            "text-xs font-mono opacity-80 break-words"
        )
        if entry.get("detail") and status not in (
            model_files.FILE_OK,
            model_files.FILE_STRUCTURE_OK,
        ):
            ui.label(str(entry["detail"])).classes("text-xs text-negative break-words")


# ---------------------------------------------------------------------------
# Disk use
# ---------------------------------------------------------------------------


def folder_line(row: Mapping[str, Any]) -> str:
    """``D:\\Models: 812 GiB in 31 models · 4 GiB leftovers · 120 GiB free on D:``."""
    if not row.get("available"):
        return (
            f"{row.get('path')}: not available right now · "
            f"{st.format_bytes(row.get('models_bytes') or 0)} in "
            f"{st.count_of(row.get('model_count'), 'model')} when last seen"
        )
    parts = [
        f"{row.get('path')}: {st.format_bytes(row.get('models_bytes') or 0)} in "
        f"{st.count_of(row.get('model_count'), 'model')}"
    ]
    for key, label in (
        ("adapters_bytes", "adapters"),
        ("leftovers_bytes", "unfinished or set-aside downloads"),
        ("other_bytes", "other files"),
    ):
        if row.get(key):
            parts.append(f"{st.format_bytes(row[key])} {label}")
    parts.append(f"{st.format_bytes(row.get('drive_free_bytes') or 0)} free on {row.get('drive')}")
    return " · ".join(parts)


def disk_dialog(ctx: GuiContext, open_model: Callable[[str], Any]) -> None:
    """What the library takes up, largest model first; a click opens that model's details."""
    with ui.dialog() as dialog, ui.card().classes("min-w-[min(44rem,95vw)] max-w-[95vw]"):
        with ui.row().classes("w-full items-center justify-between"):
            ui.label("Disk use").classes("text-lg font-medium")
            ui.button(icon="close", on_click=dialog.close).props(
                'flat round dense aria-label="Close disk use"'
            )
        body = ui.column().classes("w-full gap-2")
        with body:
            ui.spinner(size="sm")

    async def fill() -> None:
        try:
            report = await run_blocking(
                model_files.disk_use,
                ctx.config,
                ctx.registry.all(),
                ctx.registry.adapters(),
                ctx.registry.projector_wanted_by,
            )
        except Exception as exc:  # noqa: BLE001
            dialog.close()
            notify_error(exc, what="disk use")
            return
        body.clear()
        with body, panel_guard("Disk use"):
            for row in report["folders"]:
                warn = row["low"] or not row["available"]
                ui.label(folder_line(row)).classes(
                    "text-xs font-mono break-words " + ("text-warning" if warn else "opacity-80")
                )
            if not report["models"]:
                ui.label("No models yet.").classes("text-sm")
                return
            ui.label(
                "Largest first. Deleting a model frees its size, less a projector another model "
                "also uses."
            ).classes("text-xs opacity-70")
            largest = report["models"][0]["total_bytes"] or 1
            with ui.column().classes("w-full gap-1 max-h-[60vh] overflow-auto no-wrap"):
                for row in report["models"]:
                    _disk_row(row, largest, dialog, open_model)

    dialog.open()
    with dialog:
        ui.timer(0.05, fill, once=True)


def _disk_row(
    row: Mapping[str, Any], largest: int, dialog: Any, open_model: Callable[[str], Any]
) -> None:
    def show() -> None:
        dialog.close()
        open_model(str(row["model_id"]))

    size = st.format_bytes(row["total_bytes"])
    if row["freed_by_delete_bytes"] != row["total_bytes"]:
        size += f" (frees {st.format_bytes(row['freed_by_delete_bytes'])})"
    with ui.column().classes("w-full gap-0"):
        with ui.row().classes("w-full items-center justify-between no-wrap gap-2"):
            ui.button(str(row["model_id"]), on_click=show).props(
                "flat dense no-caps size=sm align=left"
            ).classes("min-w-0 break-words")
            ui.label(size + ("" if row["available"] else " · unavailable")).classes(
                "text-xs font-mono whitespace-nowrap"
            )
        if row.get("mmproj_kept") and row.get("mmproj_wanted_by"):
            ui.label(
                f"{row['mmproj_kept']} stays after a delete: {row['mmproj_wanted_by']} needs it"
            ).classes("text-xs opacity-70 break-words")
        ui.linear_progress(
            value=min(1.0, row["total_bytes"] / largest), show_value=False, size="4px"
        ).props('rounded aria-hidden="true"')

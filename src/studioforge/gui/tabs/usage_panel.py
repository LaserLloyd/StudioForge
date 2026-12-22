"""The "Usage" card on Accounts & keys: requests, tokens and errors per key (D102)."""

from __future__ import annotations

import time
from typing import Any

from nicegui import ui

from studioforge.core.usage import query_usage
from studioforge.gui.tabs import (
    GuiContext,
    notify_error,
    remote_viewer_banner,
    run_blocking,
    viewer_may_change_box,
)

#: Label -> days back (None: everything kept).
PERIODS: dict[str, int | None] = {
    "Today": 1,
    "Last 7 days": 7,
    "Last 30 days": 30,
    "Everything": None,
}
#: Label -> ``group_by``.
GROUPINGS: dict[str, str] = {
    "By key": "key",
    "By key and model": "key,model",
    "By model": "model",
    "By day and key": "day,key",
}
DEFAULT_PERIOD = "Last 7 days"
DEFAULT_GROUPING = "By key"

USAGE_NOTE = (
    "Counts only: no prompt or reply text is kept. Days are UTC. Unknown counts requests the "
    "engine gave no token numbers for (a dropped connection, for one); they are not estimated."
)

_HEADINGS = {"day": "Day", "key": "Key", "model": "Model"}
_COUNTS: tuple[tuple[str, str], ...] = (
    ("requests", "Requests"),
    ("errors", "Errors"),
    ("prompt_tokens", "Prompt tokens"),
    ("completion_tokens", "Completion tokens"),
    ("unknown_usage_requests", "Unknown"),
)


def usage_table(ctx: GuiContext, period: str, grouping: str) -> dict[str, Any]:
    """``{"columns", "rows", "summary"}`` for the table, ready for ``ui.table``."""
    recorder = ctx.api_state.usage
    recorder.flush()
    days = PERIODS[period]
    since = None
    if days is not None:
        since = time.strftime("%Y-%m-%d", time.gmtime(time.time() - (days - 1) * 86400))
    result = query_usage(ctx.api_state.db, since=since, group_by=GROUPINGS[grouping], limit=500)
    groups = result["group_by"]
    columns = [
        {"name": g, "label": _HEADINGS[g], "field": g, "align": "left", "sortable": True}
        for g in groups
    ]
    columns += [
        {"name": name, "label": label, "field": name, "align": "right", "sortable": True}
        for name, label in _COUNTS
    ]
    rows = []
    for index, row in enumerate(result["rows"]):
        cells: dict[str, Any] = {name: row[name] for name, _label in _COUNTS}
        cells["id"] = index
        cells["day"] = row.get("day")
        cells["key"] = row.get("key_name") or row.get("key_id")
        cells["model"] = row.get("model") or "(none)"
        rows.append(cells)
    totals = result["totals"]
    summary = (
        f"{totals['requests']:,} requests, {totals['errors']:,} errors, "
        f"{totals['prompt_tokens']:,} prompt and {totals['completion_tokens']:,} completion tokens"
    )
    if not recorder.enabled:
        summary += ". Metering is off (usage.enabled), so nothing new is counted."
    if result["truncated"]:
        summary += ". Showing the first 500 rows; `sfctl usage` can filter further."
    return {"columns": columns, "rows": rows, "summary": summary}


def usage_card(ctx: GuiContext) -> None:
    with ui.card().classes("w-full"):
        ui.label("Usage by key").classes("text-lg font-medium")
        ui.label(USAGE_NOTE).classes("text-xs opacity-70")
        if not viewer_may_change_box(ctx):
            remote_viewer_banner()
            return
        if getattr(ctx.api_state, "usage", None) is None:
            ui.label("Usage metering is not available on this server build.").classes(
                "text-sm opacity-70"
            )
            return
        with ui.row().classes("items-center gap-2"):
            period = ui.select(list(PERIODS), value=DEFAULT_PERIOD, label="Period").props(
                "dense outlined"
            )
            grouping = ui.select(list(GROUPINGS), value=DEFAULT_GROUPING, label="Group").props(
                "dense outlined"
            )
            refresh_button = ui.button("Refresh", icon="refresh").props("flat dense no-caps")
        summary = ui.label("").classes("text-sm").props('aria-live="polite"')
        table = ui.table(columns=[], rows=[], row_key="id", pagination=20).classes("w-full")
        table.props("dense flat")

        async def refresh() -> None:
            try:
                data = await run_blocking(usage_table, ctx, period.value, grouping.value)
            except Exception as exc:  # noqa: BLE001
                notify_error(exc, what="read usage")
                return
            table.columns = data["columns"]
            table.rows = data["rows"]
            table.update()
            summary.set_text(data["summary"])

        period.on_value_change(lambda _e: refresh())
        grouping.on_value_change(lambda _e: refresh())
        refresh_button.on_click(refresh)
        ui.timer(0.1, refresh, once=True)

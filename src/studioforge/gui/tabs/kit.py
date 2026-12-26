"""ThemeForge's parts from Python: an empty element each, filled by ``static/sf-kit.js``."""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from typing import Any

from nicegui import ui


def _call(element: Any, name: str, *args: Any) -> None:
    given = ", ".join(json.dumps(arg) for arg in (element.html_id, *args))
    element.client.run_javascript(f"window.sfKit && window.sfKit.{name}({given})")


def mark(state: str = "loading", *, label: str = "") -> Any:
    """The small moving picture of a wait, for a place that has its own words."""
    element = ui.element("span").classes("sf-mark").props(f'data-sf-mark="{state}"')
    if label:
        element.props["role"] = "img"
        element.props["aria-label"] = label
    return element


def new_lines(old: Sequence[str], new: Sequence[str]) -> tuple[list[str], bool]:
    """``(lines to add, start over)`` to turn a tail shown as ``old`` into ``new``."""
    for shared in range(min(len(old), len(new)), 0, -1):
        if old[-shared:] == new[:shared]:
            return list(new[shared:]), False
    return list(new), True


class LogView:
    """A log that follows. Only lines that are new are sent to the page."""

    def __init__(self) -> None:
        self.element = ui.element("div").classes("ui-log sf-livelog")
        self._shown: list[str] = []
        self._what: Any = None

    def show(self, lines: Sequence[str], *, what: Any) -> None:
        """``what`` names the source and its filter; another one starts the log over."""
        given = list(lines) or ["Nothing written yet."]
        added, fresh = new_lines(self._shown if what == self._what else [], given)
        self._shown, self._what = given, what
        if added or fresh:
            _call(self.element, "log", added, fresh)


class JobList:
    """Rows with progress. ``on_action(action, id)`` runs when one of a row's buttons is pressed."""

    def __init__(self, on_action: Callable[[str, str], Any]) -> None:
        self.element = ui.element("div").classes("ui-jobs sf-jobs")
        self.element.on(
            "sfjob",
            lambda event: on_action(str(event.args["action"]), str(event.args["id"])),
            js_handler="(event) => emit(event.detail)",
        )
        self._shown: list[dict[str, Any]] = []

    def show(self, rows: list[dict[str, Any]]) -> None:
        """What each row holds is written in ``sf-kit.js``."""
        if rows != self._shown:
            self._shown = rows
            _call(self.element, "jobs", rows)


def show_wait(element: Any, **options: Any) -> None:
    """What is going on, in ``element``. Without options the wait is over."""
    _call(element, "wait", options or None)

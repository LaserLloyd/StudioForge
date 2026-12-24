"""Helpers that press and type on the panel's plain HTML controls in the simulated user.

NiceGUI's own ``user.find(...)`` knows its Quasar parts. Settings, keys and the other
restyled pages use native elements (``studioforge.gui.tabs.native``), whose values belong
to the browser, so a test sends the event the browser would send.
"""

from __future__ import annotations

from typing import Any

from nicegui import ui
from nicegui.testing.user import User

from studioforge.gui import nav
from studioforge.gui import settings_map as smap
from studioforge.gui.tabs import GuiContext, settings_page
from studioforge.gui.tabs.native import Tag


def fire(element: Any, kind: str = "click", args: Any = None) -> None:
    """Send one event to every listener for it, as the browser does."""
    heard = [ln for ln in element._event_listeners.values() if ln.type.split(".")[0] == kind]
    assert heard, f"nothing listens for {kind!r} on {element}"
    for listener in list(heard):
        element._handle_event({"listener_id": listener.id, "args": {} if args is None else args})


def text_of(element: Any) -> str:
    return str(getattr(element, "text", "") or element.props.get("label", "") or "")


def buttons(user: User, text: str = "", *, label: str | None = None) -> list[Any]:
    """Buttons by their visible text and, when given, their accessible name."""
    return [
        e
        for e in user.client.elements.values()
        if (isinstance(e, ui.button) or (isinstance(e, Tag) and e.tag == "button"))
        and (not text or text_of(e) == text)
        and (label is None or e.props.get("aria-label") == label)
    ]


def press(user: User, text: str = "", *, label: str | None = None) -> None:
    """Click the one button with this text (and accessible name)."""
    found = buttons(user, text, label=label)
    assert len(found) == 1, f"{len(found)} buttons match {text!r} {label!r}"
    assert found[0].enabled, f"{text or label!r} is disabled"
    fire(found[0])


def tags(user: User, tag: str = "", *, cls: str = "") -> list[Any]:
    """Native elements by tag name and class."""
    return [
        e
        for e in user.client.elements.values()
        if isinstance(e, Tag) and (not tag or e.tag == tag) and (not cls or cls in e.classes)
    ]


class Settings:
    """The Settings tab under test: ``Settings.builder`` draws it and keeps the page."""

    def __init__(self, section: str = nav.DEFAULT_SETTINGS_SECTION) -> None:
        self.section = section
        self.page: Any = None

    def builder(self, ctx: GuiContext) -> None:
        location = nav.Location(nav.SETTINGS, page=self.section)
        self.page = settings_page.render(ctx, location, lambda _location: None)

    @property
    def form(self) -> Any:
        return self.page.form

    def field(self, key: str) -> Any:
        return self.form.fields[key]

    def type(self, key: str, text: str) -> None:
        fire(self.field(key).control, "input", text)

    def choose(self, key: str, value: str | bool) -> None:
        fire(self.field(key).control, "change", value)

    @property
    def bar_shown(self) -> bool:
        return "hidden" not in self.form.bar.props

    @property
    def bar_text(self) -> str:
        return str(self.form.bar_text.text)

    def badge_shown(self, key: str) -> bool:
        return "hidden" not in self.field(key).badge.props


__all__ = ["Settings", "buttons", "fire", "press", "smap", "tags", "text_of"]

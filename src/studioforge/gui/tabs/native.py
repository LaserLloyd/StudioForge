"""Plain HTML elements with ThemeForge's ``ui-*`` classes, for NiceGUI pages.

ThemeForge draws its parts on native elements (``<input class="ui-input">``), so using
those elements gives the exact look with no styling of our own. Two things NiceGUI needs:

* **Typed text belongs to the browser.** NiceGUI draws the whole page again on any
  change, and a ``value`` property it owns would put the old text back over what somebody
  is typing. So a field gets ``defaultValue`` / ``defaultChecked``, which only set the
  first value, and :func:`set_value` changes it later on purpose.
* Fixed markup goes through :func:`markup`; every word from data is escaped first.
"""

from __future__ import annotations

import html
import json
from collections.abc import Callable, Iterable, Mapping
from contextlib import suppress
from typing import Any, Final

from nicegui import ui
from nicegui.elements.mixins.disableable_element import DisableableElement
from nicegui.elements.mixins.text_element import TextElement

ICONS_URL: Final = "/sf-theme/icons.svg"

esc = html.escape


class Tag(TextElement, DisableableElement):
    """An HTML element with text and classes: ``Tag("button", "Save", cls="ui-btn")``."""

    def __init__(self, tag: str, text: str = "", *, cls: str = "", **props: Any) -> None:
        super().__init__(tag=tag, text=text)
        if cls:
            self.classes(cls)
        for name, value in props.items():
            if value is None or value is False:
                continue
            shown = value if name == "selected" or value is not True else ""
            self._props[name.rstrip("_").replace("_", "-")] = shown

    def _handle_enabled_change(self, enabled: bool) -> None:
        self.attr("disabled", not enabled)

    def attr(self, name: str, value: Any) -> Tag:
        """Set an attribute; ``None`` or ``False`` removes it."""
        if value is None or value is False:
            if name in self._props:
                del self._props[name]
                self.update()
        else:
            self._props[name] = True if name == "disabled" else "" if value is True else value
            self.update()
        return self


def icon_html(name: str, *, cls: str = "") -> str:
    """An icon from the theme's sprite, hidden from screen readers (the text says it)."""
    extra = f" {cls}" if cls else ""
    return (
        f'<svg class="ui-icon{extra}" aria-hidden="true">'
        f'<use href="{ICONS_URL}#{esc(name, quote=True)}"/></svg>'
    )


def markup(content: str, *, tag: str = "div", cls: str = "", title: str = "") -> Any:
    """Our own literal markup. Callers escape every value they put in it."""
    element = ui.html(content, sanitize=False, tag=tag)
    if cls:
        element.classes(cls)
    if title:
        element._props["title"] = title
    return element


def button(
    text: str,
    on_click: Callable[..., Any],
    *,
    variant: str = "",
    icon: str = "",
    small: bool = True,
    label: str = "",
    title: str = "",
) -> Tag:
    """A ``ui-btn``. ``variant``: "", ``primary``, ``ghost`` or ``danger``."""
    cls = "ui-btn"
    if small:
        cls += " ui-btn--sm"
    if variant:
        cls += f" ui-btn--{variant}"
    if icon and not text:
        cls += " ui-btn--icon"
    element = Tag("button", text, cls=cls, type="button")
    if label:
        element._props["aria-label"] = label
    if title or (icon and not text):
        element._props["title"] = title or label
    if icon:
        with element:  # after the text in the page, drawn before it (the overlay's CSS)
            markup(icon_html(icon), tag="span", cls="sf-ico")
    element.on("click", lambda: on_click())
    return element


def text_input(
    value: str,
    *,
    kind: str = "text",
    mode: str = "",
    placeholder: str = "",
    described_by: str = "",
    label: str = "",
    on_input: Callable[[str], Any] | None = None,
    on_enter: Callable[[], Any] | None = None,
) -> Tag:
    element = Tag("input", cls="ui-input", type=kind, autocomplete="off")
    element._props["defaultValue"] = value
    element._props["spellcheck"] = "false"
    for name, given in (
        ("inputmode", mode),
        ("placeholder", placeholder),
        ("aria-describedby", described_by),
        ("aria-label", label),
    ):
        if given:
            element._props[name] = given
    if on_input is not None:
        element.on(
            "input",
            lambda event: on_input(str(event.args or "")),
            js_handler="(e) => emit(e.target.value)",
        )
    if on_enter is not None:
        element.on("keydown.enter.prevent", lambda: on_enter())
    return element


def select(
    options: Mapping[str, str],
    value: str,
    *,
    described_by: str = "",
    label: str = "",
    on_change: Callable[[str], Any] | None = None,
) -> Tag:
    element = Tag("select", cls="ui-select")
    with element:
        for key, text in options.items():
            Tag("option", text, value=key, selected=True if key == value else None)
    if described_by:
        element._props["aria-describedby"] = described_by
    if label:
        element._props["aria-label"] = label
    if on_change is not None:
        element.on(
            "change",
            lambda event: on_change(str(event.args if event.args is not None else "")),
            js_handler="(e) => emit(e.target.value)",
        )
    return element


def switch(
    value: bool,
    *,
    described_by: str = "",
    label: str = "",
    on_change: Callable[[bool], Any] | None = None,
) -> Tag:
    element = Tag("input", cls="ui-switch", type="checkbox", role="switch")
    element._props["defaultChecked"] = bool(value)
    if described_by:
        element._props["aria-describedby"] = described_by
    if label:
        element._props["aria-label"] = label
    if on_change is not None:
        element.on(
            "change",
            lambda event: on_change(bool(event.args)),
            js_handler="(e) => emit(e.target.checked)",
        )
    return element


def run_js(code: str) -> None:
    """Run a script in the viewer's page; nothing happens without one (a test, a closed page)."""
    with suppress(Exception):
        ui.run_javascript(code)


def set_value(element: Any, value: Any) -> None:
    """Put a value in a field the browser owns (Discard, or a change made elsewhere)."""
    prop = "checked" if isinstance(value, bool) else "value"
    run_js(
        f"(() => {{ const e = getHtmlElement({element.id}); "
        f"if (e) e.{prop} = {json.dumps(value)}; }})()"
    )


# ---------------------------------------------------------------------------
# Small parts made of the above
# ---------------------------------------------------------------------------


def note(text: str = "", *, cls: str = "") -> Tag:
    """A quiet line of text. Nothing is drawn for it while it is empty."""
    return Tag("p", text, cls=f"sf-note {cls}".strip())


def box(*, cls: str = "") -> Tag:
    """The same frame a group of settings has."""
    return Tag("div", cls=f"sf-box {cls}".strip())


def actions() -> Tag:
    """A row of buttons."""
    return Tag("div", cls="sf-actions")


def group(title: str, desc: str = "", *, level: str = "h3", cls: str = "") -> Tag:
    """A heading, one quiet line and a frame; fill the returned frame."""
    with Tag("section", cls="ui-settings-group"):
        Tag(level, title, cls="ui-settings-group__title")
        if desc:
            Tag("p", desc, cls="ui-settings-group__desc")
        return box(cls=cls)


def fold(title: str, *, names: str = "", open_: bool = False) -> Tag:
    """A drop-down; fill the returned body."""
    with Tag("details", cls="ui-details", open=open_ or None):
        extra = f'<span class="ui-settings-more__names">{esc(names)}</span>' if names else ""
        markup(f"{esc(title)}{extra}", tag="summary")
        return Tag("div", cls="ui-details__body sf-stack")


def copy_field(text: str, *, label: str) -> Tag:
    """A value and the Copy button that belongs to it (ThemeForge's ``.ui-copy``)."""
    with Tag("div", cls="ui-copy sf-copy") as field:
        Tag("code", text, cls="ui-copy__value")
        with Tag(
            "button", cls="ui-btn ui-copy__button", type="button", aria_label=f"Copy: {label}"
        ):
            Tag("span", "Copy")
    return field


def facts() -> Tag:
    """A list of name and value; fill it with :func:`fill_facts`."""
    return Tag("dl", cls="sf-facts")


def fill_facts(holder: Tag, rows: Iterable[tuple[str, str]]) -> None:
    """Put ``rows`` in a facts list. Nothing is drawn again while nothing changed."""
    wanted = [(str(name), str(value)) for name, value in rows]
    if getattr(holder, "sf_rows", None) == wanted:
        return
    holder.sf_rows = wanted  # type: ignore[attr-defined]
    holder.clear()
    with holder:
        for name, value in wanted:
            Tag("dt", name)
            with Tag("dd"):
                Tag("span", value)


def line(icon: str, kind: str, text: str, detail: str = "") -> Tag:
    """An icon and what it stands for. ``kind``: ``good``, ``warn``, ``bad`` or ""."""
    with Tag("div", cls="sf-row") as row:
        markup(icon_html(icon), tag="span", cls=f"sf-ico {f'sf-{kind}' if kind else ''}".strip())
        with Tag("div", cls="sf-row__text"):
            Tag("div", text)
            if detail:
                note(detail)
    return row


__all__ = [
    "ICONS_URL",
    "Tag",
    "actions",
    "box",
    "button",
    "copy_field",
    "esc",
    "facts",
    "fill_facts",
    "fold",
    "group",
    "icon_html",
    "line",
    "markup",
    "note",
    "run_js",
    "select",
    "set_value",
    "switch",
    "text_input",
]

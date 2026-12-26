"""The Settings tab: a section list, a search over every setting, one section at a time.

The words and the order are data (:mod:`studioforge.gui.settings_map`), the controls are
:mod:`studioforge.gui.tabs.settings_form`, and what is not a row of controls is in
:mod:`studioforge.gui.tabs.settings_panels`. This module puts them on ThemeForge's settings
page: same markup and classes, its script for the search and for moving between sections
(``static/sf-panel.js`` starts it and keeps the address bar in step).

Every row is drawn when Settings opens, so the search finds all of them. Panels poll and
read files, so each is built the first time its section is shown; until then the search
finds it through a line of its own with an Open button.
"""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable
from typing import Any

from nicegui import ui

from studioforge.gui import nav
from studioforge.gui import settings_map as smap
from studioforge.gui.tabs import GuiContext, panel_guard, viewer_may_change_box
from studioforge.gui.tabs import native as n
from studioforge.gui.tabs.settings_form import REMOTE_PLAIN, SettingsForm, restart_pending
from studioforge.gui.tabs.settings_panels import PANELS, UNSET_NOTES, secret_tools

Go = Callable[[nav.Location], None]

ROOT_ID = "sf-settings"
SHOWN_EVENT = "sf_settings_shown"


def _names(labels: list[str]) -> str:
    """What a drop-down holds, short enough for one line beside its title."""
    if len(labels) <= 4:
        return ", ".join(labels)
    return f"{', '.join(labels[:3])} and {len(labels) - 3} more"


class SettingsPage:
    """One open Settings tab."""

    def __init__(self, ctx: GuiContext, go: Go) -> None:
        self.ctx = ctx
        self.go = go
        self.form = SettingsForm(ctx)
        self.current = nav.DEFAULT_SETTINGS_SECTION
        self.bodies: dict[str, list[tuple[smap.Panel, Any]]] = {}
        self.dots: dict[str, Any] = {}
        self.restart_box: Any = None
        self.restart_text: Any = None
        self.restart_note: Any = None
        #: Redraws the list of engines after one is installed; set by its panel.
        self.refresh_engines: Callable[[], Awaitable[None]] | None = None
        #: Told when there are unsaved changes, for the dot on the Settings tab.
        self.on_unsaved: Callable[[bool], Any] | None = None

    # -- drawing -----------------------------------------------------------

    def build(self, location: nav.Location) -> None:
        self.current = location.page or nav.DEFAULT_SETTINGS_SECTION
        for key in UNSET_NOTES:
            self.form.tools[key] = lambda field: secret_tools(self, field)
        ui.on(SHOWN_EVENT, lambda event: self.shown(str(event.args or "")))
        root = n.Tag("div", cls="ui-settings-page", id=ROOT_ID)
        root._props["data-hash"] = "off"
        with root:
            self._side()
            with n.Tag("div", cls="ui-settings-page__main"):
                self._top()
                for section in nav.SETTINGS_SECTIONS:
                    self._pane(section)
                self.form.draw_bar()
        self.form.on_unsaved = self._unsaved
        self.form.on_saved.append(lambda _keys: self.paint_restart())
        self.paint_restart()
        self.fill(self.current)
        opened = location.setting or (smap.pane_id(self.current) if location.page else None)
        ui.timer(0.0, lambda: self._start(opened), once=True)

    def _start(self, opened: str | None) -> None:
        n.run_js(
            f"window.SFSettings && SFSettings.start({json.dumps(ROOT_ID)}, {json.dumps(opened)})"
        )

    def _side(self) -> None:
        with n.Tag("div", cls="ui-settings-page__side"):
            title = n.Tag("h1", nav.SETTINGS, cls="ui-settings-page__title")
            title._props["data-i18n"] = "tab.settings"
            n.markup(
                n.icon_html("search")
                + '<input class="ui-input" type="search" placeholder="Search settings" '
                'aria-label="Search settings"><button class="ui-search__clear" type="button">'
                "</button>",
                cls="ui-search",
            )
            sections = n.Tag("nav", cls="ui-nav")
            sections._props["aria-label"] = "Settings sections"
            with sections:
                for section in nav.SETTINGS_SECTIONS:
                    link = n.Tag(
                        "a", cls="ui-nav__item", href=nav.section_url(nav.SETTINGS, section.slug)
                    )
                    link._props["data-pane"] = smap.pane_id(section.slug)
                    if section.slug == self.current:
                        link._props["aria-current"] = "page"
                    with link:
                        n.markup(
                            n.icon_html(section.icon) + '<span class="ui-settings-page__name">'
                            f'<span data-i18n="set.{section.slug}">{n.esc(section.label)}</span>'
                            f'<span class="ui-settings-page__hint">{n.esc(section.hint)}</span>'
                            "</span>",
                            tag="span",
                            cls="sf-contents",
                        )
                        dot = n.Tag(
                            "span", cls="ui-settings-page__unsaved", role="img", hidden=True
                        )
                        dot._props["aria-label"] = "Unsaved changes"
                        self.dots[section.slug] = dot

    def _top(self) -> None:
        """What counts for every section: who may change things, and a restart that is due."""
        if not viewer_may_change_box(self.ctx):
            n.markup(
                f'{n.icon_html("lock")}<div><strong class="ui-callout__title">You can look, but '
                f"not change anything here</strong>{n.esc(REMOTE_PLAIN)}</div>",
                cls="ui-callout ui-callout--warning",
            )
        self.restart_box = n.Tag(
            "div", cls="ui-callout ui-callout--warning sf-restart", role="status", hidden=True
        )
        with self.restart_box:
            with n.Tag("div", cls="sf-restart__text"):
                n.Tag("strong", "Restart needed", cls="ui-callout__title")
                self.restart_text = n.Tag("span")
            button = n.button("Restart now", self.restart_server, icon="power")
            if not viewer_may_change_box(self.ctx):
                button.disable()
        self.restart_note = n.Tag("p", cls="sf-restart-note", role="status")

    def _pane(self, section: nav.SettingsSection) -> None:
        pane_id = smap.pane_id(section.slug)
        self.form.section = section.slug
        pane = n.Tag("section", cls="ui-settings-pane", id=pane_id)
        pane._props["aria-labelledby"] = f"{pane_id}-title"
        with pane:
            n.markup(
                '<button class="ui-btn ui-btn--ghost ui-btn--icon ui-settings-pane__back" '
                f'type="button" aria-label="Back to all sections">{n.icon_html("arrow-left")}'
                f'</button><h2 class="ui-settings-pane__title" id="{pane_id}-title" tabindex="-1">'
                f"{n.esc(section.label)}</h2>"
                f'<p class="ui-settings-pane__desc">{n.esc(section.summary)}</p>',
                tag="header",
                cls="ui-settings-pane__head",
            )
            for item in smap.SECTIONS[section.slug]:
                with panel_guard(item.title):
                    if isinstance(item, smap.Panel):
                        self._panel(section.slug, item)
                    else:
                        self._group(item)

    def _group(self, group: smap.Group) -> None:
        if group.more:
            with n.Tag("details", cls="ui-details ui-settings-more"):
                names = _names([row.label for row in group.rows])
                n.markup(
                    f"{n.esc(group.title)}"
                    f'<span class="ui-settings-more__names">{n.esc(names)}</span>',
                    tag="summary",
                )
                with n.Tag("div", cls="ui-settings"):
                    for row in group.rows:
                        self.form.draw_row(row)
            return
        with n.Tag("div", cls="ui-settings-group"):
            n.Tag("h3", group.title, cls="ui-settings-group__title")
            if group.note:
                n.Tag("p", group.note, cls="ui-settings-group__desc")
            with n.Tag("div", cls="ui-settings"):
                for row in group.rows:
                    self.form.draw_row(row)

    def _panel(self, slug: str, panel: smap.Panel) -> None:
        panel_id = smap.panel_id(panel.id)
        with n.Tag("div", cls="ui-settings-group sf-panel", id=panel_id):
            if not panel.quiet:
                n.Tag("h3", panel.title, cls="ui-settings-group__title")
                if panel.hint:
                    n.Tag("p", panel.hint, cls="ui-settings-group__desc")
            # What the search finds. Out of sight otherwise: the panel itself is right there.
            jump = n.Tag("div", cls="ui-setting sf-jump")
            jump._props["data-keywords"] = panel.keywords
            with jump:
                n.markup(
                    f'<div class="ui-setting__label">{n.esc(panel.title)}</div>'
                    f'<p class="ui-setting__desc">{n.esc(panel.hint)}</p>',
                    cls="ui-setting__text",
                )
                n.markup(
                    f'<a class="ui-btn ui-btn--sm" data-sf-show="{panel_id}" '
                    f'href="{n.esc(nav.section_url(nav.SETTINGS, slug, panel_id))}">Open</a>',
                    cls="ui-setting__control",
                )
            body = n.Tag("div", cls="sf-panel__body")
            self.bodies.setdefault(slug, []).append((panel, body))
            if panel.eager:
                self._draw_panel(panel, body)

    def _draw_panel(self, panel: smap.Panel, body: Any) -> None:
        with body, panel_guard(panel.title):
            PANELS[panel.builder](self)

    # -- moving around -----------------------------------------------------

    def fill(self, slug: str) -> None:
        """Build the panels of a section the first time it is shown."""
        for panel, body in self.bodies.pop(slug, []):
            if not panel.eager:
                self._draw_panel(panel, body)

    def shown(self, pane: str) -> None:
        """The browser opened a section (a click in the list, a search result, Back)."""
        slug = pane.removeprefix("settings-")
        if slug not in nav.SETTINGS_SLUGS:
            return
        self.current = slug
        if slug in self.bodies:
            self.fill(slug)
            n.run_js("window.SFSettings && SFSettings.built()")

    def show(self, element_id: str) -> None:
        """Take the viewer to a setting, a panel or a section by its element id."""
        n.run_js(f"window.SFSettings && SFSettings.show({json.dumps(element_id)})")

    def apply(self, location: nav.Location) -> None:
        """Open what a link inside the panel asked for."""
        self.show(location.setting or smap.pane_id(location.page or self.current))

    def location(self) -> nav.Location:
        return nav.Location(nav.SETTINGS, page=self.current)

    # -- state -------------------------------------------------------------

    def _unsaved(self, any_dirty: bool) -> None:
        sections = {field.section for field in self.form.dirty}
        for slug, dot in self.dots.items():
            dot.attr("hidden", slug not in sections)
        if self.on_unsaved is not None:
            self.on_unsaved(any_dirty)

    def paint_restart(self) -> None:
        waiting = restart_pending(self.ctx)
        self.restart_box.attr("hidden", not waiting)
        names = list(dict.fromkeys(smap.label_for(key) for key in waiting))
        self.restart_text.set_text(
            f"Saved, and used after the next restart: {', '.join(names)}." if names else ""
        )

    def restart_server(self) -> None:
        from studioforge.gui.tabs import dashboard

        dashboard._restart_server_dialog(self.ctx, self.restart_note)


def render(ctx: GuiContext, location: nav.Location, go: Go) -> SettingsPage:
    page = SettingsPage(ctx, go)
    page.build(location)
    return page


__all__ = ["SettingsPage", "render"]

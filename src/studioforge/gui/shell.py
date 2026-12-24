"""The frame around every page of the panel: one slim header and the four tabs.

The header holds the name, the tabs, one line of status and Sign out. Everything else that
used to be up there (theme, language, version, the setup guide) is in Settings, where people
look for it.

A tab is a link: it has an address, it can be opened in a new browser tab, and the browser's
Back button works. A tab somebody left keeps its page, hidden and not rebuilt, so nothing
typed there is lost.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any

from nicegui import ui

from studioforge.api.auth import panel_sign_in_required
from studioforge.gui import nav
from studioforge.gui import state as st
from studioforge.gui.state import UNKNOWN
from studioforge.gui.tabs import GuiContext, panel_guard
from studioforge.gui.tabs import native as n

LOGOUT_PATH = "/logout"

#: Sent by static/sf-panel.js when Back or Forward was pressed: the query string shown now.
HISTORY_EVENT = "sf_history"

#: A plain click is handled here; a click that asks for a new browser tab is the browser's.
_PLAIN_CLICK = (
    "(e) => { if (e.button || e.metaKey || e.ctrlKey || e.shiftKey || e.altKey) return; "
    "e.preventDefault(); emit(); }"
)


def status_line(ctx: GuiContext) -> str:
    """One line for the header; a dash rather than an error when something cannot be read."""
    try:
        loaded = ctx.supervisor.list() if ctx.supervisor is not None else []
        gpus = ctx.probe.list_gpus() if ctx.probe is not None else []
    except Exception:  # noqa: BLE001 - header must never break the page
        return UNKNOWN
    if not gpus:
        return f"{st.loaded_count_text(loaded)} · no graphics card"
    free = sum(g.free_bytes for g in gpus) / 1024**3
    # D50: a child mid-spawn is not loaded yet; ``loaded_count_text`` breaks the two apart.
    return f"{st.loaded_count_text(loaded)} · {free:.0f} GiB free"


class Shell:
    """The four tabs for one browser page, each built the first time it is opened.

    A tab nobody opens costs nothing: no widgets, no polling timers. ``go`` is what the
    buttons inside a tab call to send the viewer somewhere else in the panel ("Open in
    Models", "Open logs") without a page reload.
    """

    def __init__(self, ctx: GuiContext, location: nav.Location, params: Mapping[str, Any]) -> None:
        self.ctx = ctx
        self.location = location
        self.params = params
        self.current = location.tab
        self.status: Any = None
        self.links: dict[str, Any] = {}
        self.boxes: dict[str, Any] = {}
        self.handles: dict[str, Any] = {}
        self.built: set[str] = set()
        self.unsaved: Any = None

    # -- drawing -----------------------------------------------------------

    def build(self) -> None:
        n.Tag("a", "Skip to the page", cls="sf-skip", href="#sf-main")
        self._header()
        with n.Tag("main", cls="sf-main", id="sf-main", tabindex="-1"):
            for name in nav.TOP_TABS:
                self.boxes[name] = n.Tag("div", cls="sf-tab", hidden=name != self.current or None)
        ui.on(HISTORY_EVENT, lambda event: self._history(str(event.args or "")))
        self.ensure(self.current, self.location)
        self.tick()
        ui.timer(max(2.0, self.ctx.refresh_interval), self.tick)

    def _header(self) -> None:
        with n.Tag("header", cls="sf-top"):
            home = n.Tag("a", cls="ui-brand sf-brand", href="/")
            home._props["aria-label"] = "StudioForge: Status"
            home.on("click", lambda: self.go(nav.Location(nav.STATUS)), js_handler=_PLAIN_CLICK)
            with home:
                n.markup(
                    f'{n.icon_html("cpu")}<span class="sf-brand__name">StudioForge</span>',
                    tag="span",
                    cls="sf-contents",
                )
            tabs = n.Tag("nav", cls="ui-tabs sf-tabs")
            tabs._props["aria-label"] = "Main"
            with tabs:
                for name in nav.TOP_TABS:
                    self._tab(name)
            self.status = n.Tag("span", cls="sf-top__status", role="status")
            accounts = getattr(self.ctx.api_state, "accounts", None)
            if panel_sign_in_required(self.ctx.config, accounts):
                out = n.Tag("a", cls="ui-btn ui-btn--ghost ui-btn--sm sf-signout", href=LOGOUT_PATH)
                with out:
                    n.markup(n.icon_html("log-out"), tag="span", cls="sf-ico")
                    n.Tag("span", "Sign out")._props["data-i18n"] = "link.signout"

    def _tab(self, name: str) -> None:
        link = n.Tag("a", cls="ui-tab", href=nav.section_url(name))
        link._props["data-tab"] = name
        if name == self.current:
            link._props["aria-current"] = "page"
        link.on("click", lambda: self.go(nav.Location(name)), js_handler=_PLAIN_CLICK)
        with link:
            n.Tag("span", name)._props["data-i18n"] = f"tab.{name.lower().replace(' ', '_')}"
            if name == nav.SETTINGS:
                self.unsaved = n.Tag("span", cls="ui-dot ui-dot--warning", role="img", hidden=True)
                self.unsaved._props["aria-label"] = "Unsaved changes"
        self.links[name] = link

    def tick(self) -> None:
        self.status.set_text(status_line(self.ctx))

    # -- moving around -----------------------------------------------------

    def go(self, location: nav.Location) -> None:
        """Open ``location`` (a tab, plus a section or filter inside it)."""
        same = location.tab == self.current
        first = location.tab not in self.built
        self.open(location)
        if location.tab == nav.SETTINGS:
            # The browser side writes the address of a section it opens. A click on the tab
            # itself names none: back to the one that was open.
            if not same and location.page is None:
                handle = self.handles.get(location.tab)
                where = handle.location() if hasattr(handle, "location") else location
                self._push(nav.canonical_url(where))
            elif same and location.page is None:
                n.run_js("window.SFSettings && SFSettings.list()")
            elif first:
                self._push(nav.canonical_url(location))
            return
        self._push(nav.canonical_url(location))

    def open(self, location: nav.Location) -> None:
        """Show the tab and what the location names in it, without touching the address."""
        if location.tab not in self.boxes:
            return
        self.current = location.tab
        for name, box in self.boxes.items():
            box.attr("hidden", name != location.tab)
            self.links[name].attr("aria-current", "page" if name == location.tab else None)
        self.ensure(location.tab, location)

    def _push(self, url: str) -> None:
        n.run_js(
            f"if (location.pathname + location.search !== {json.dumps(url)}) "
            f"history.pushState(null, '', {json.dumps(url)}); window.scrollTo(0, 0)"
        )

    def _history(self, query: str) -> None:
        """Back or Forward: show the tab the address names now."""
        from urllib.parse import parse_qsl

        location = nav.resolve_location(dict(parse_qsl(query.lstrip("?"))))
        if location.tab == nav.SETTINGS and location.tab in self.built:
            # The browser side already moved to the section (static/sf-panel.js).
            location = nav.Location(nav.SETTINGS)
        self.open(location)

    def ensure(self, tab: str, location: nav.Location | None = None) -> None:
        """Build ``tab`` the first time, then take it to ``location``."""
        if tab not in self.boxes:
            return
        where = location or nav.Location(tab)
        if tab in self.built:
            handle = self.handles.get(tab)
            named = tab != nav.SETTINGS or where.page is not None
            if location is not None and named and hasattr(handle, "apply"):
                handle.apply(location)
            return
        self.built.add(tab)
        with self.boxes[tab], panel_guard(f"The {tab} page"):
            self.handles[tab] = self._build_tab(tab, where)

    def _build_tab(self, tab: str, where: nav.Location) -> Any:
        ctx = self.ctx
        if tab == nav.STATUS:
            from studioforge.gui.tabs import status

            return status.render(ctx, self.go)
        if tab == nav.MODELS:
            from studioforge.gui.tabs import models_page

            return models_page.render(ctx, where, self.go, self.params)
        if tab == nav.TEST_CHAT:
            from studioforge.gui.tabs import chat, models_page

            drawer = models_page.ModelDrawer(ctx, self.go)
            chat.render(ctx, open_drawer=drawer.open, go=self.go)
            return drawer
        from studioforge.gui.tabs import settings_page

        page = settings_page.render(ctx, where, self.go)
        page.on_unsaved = lambda waiting: self.unsaved.attr("hidden", not waiting)
        return page


__all__ = ["HISTORY_EVENT", "LOGOUT_PATH", "Shell", "status_line"]

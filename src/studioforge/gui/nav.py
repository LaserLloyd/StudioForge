"""The panel's navigation: four tabs, one Settings section list, and every old name.

This module is pure data and pure functions (no NiceGUI), so the link grammar can be
tested without rendering a page. ``app.py`` builds the shell from it; ``docs/panel.md``
documents it.

Three generations of names are still accepted in links: the seven tabs of 2.0, the
eleven sections of 2.0.x, and the twelve pages of the "Advanced" tab that Settings
replaced. :func:`resolve_location` maps any of them to its new place, and
:func:`needs_redirect` says whether the address bar should be rewritten to the
canonical form.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Final
from urllib.parse import quote, urlencode

#: The top line, exactly four entries, in this order.
STATUS: Final = "Status"
MODELS: Final = "Models"
TEST_CHAT: Final = "Test chat"
SETTINGS: Final = "Settings"
TOP_TABS: Final[tuple[str, ...]] = (STATUS, MODELS, TEST_CHAT, SETTINGS)

#: Models page filter chips.
FILTER_ALL: Final = "all"
FILTER_LOADED: Final = "loaded"
FILTER_TESTED: Final = "tested"
FILTER_DOWNLOADS: Final = "downloads"
MODEL_FILTERS: Final[tuple[str, ...]] = (
    FILTER_ALL,
    FILTER_LOADED,
    FILTER_TESTED,
    FILTER_DOWNLOADS,
)


@dataclass(frozen=True)
class SettingsSection:
    """One entry of the Settings section list."""

    slug: str
    label: str
    #: A name in the ThemeForge icon sprite (``theme/icons.svg``).
    icon: str
    #: The few words under the name in the section list.
    hint: str
    #: The sentence under the section's heading.
    summary: str


#: The Settings section list, top to bottom, by what somebody came to do. ``slug`` is
#: the ``?page=`` value.
SETTINGS_SECTIONS: Final[tuple[SettingsSection, ...]] = (
    SettingsSection(
        "connect",
        "Connect apps",
        "link",
        "Addresses, OpenClaw, agents",
        "The address and the ready-made settings for the programs that use this server.",
    ),
    SettingsSection(
        "network",
        "Network and access",
        "globe",
        "Port, HTTPS, who can reach it",
        "Where this server listens, and who may reach it.",
    ),
    SettingsSection(
        "accounts",
        "Accounts and keys",
        "key",
        "Sign-in, API keys, history",
        "Who can sign in, and the keys your programs use.",
    ),
    SettingsSection(
        "models",
        "Models and memory",
        "database",
        "Folders, defaults, unloading",
        "Where your models are, and how they load when nobody says otherwise.",
    ),
    SettingsSection(
        "gpus",
        "Graphics cards",
        "cpu",
        "Which cards, memory kept free",
        "Which cards models may use, and how much memory to leave alone.",
    ),
    SettingsSection(
        "engines",
        "Engines",
        "zap",
        "The program that runs models",
        "llama.cpp, the program that runs the models: its builds and how they run.",
    ),
    SettingsSection(
        "downloads",
        "Downloads",
        "download",
        "Hugging Face, disk space",
        "How new models are fetched. Nothing is sent out.",
    ),
    SettingsSection(
        "notices",
        "Notices and logs",
        "bell",
        "Alerts, live log, usage",
        "What this server tells you about, and what it writes down.",
    ),
    SettingsSection(
        "recovery",
        "Start-up and recovery",
        "life-buoy",
        "Autostart, restart, watchdog",
        "Starting by itself, and what to do when something is stuck.",
    ),
    SettingsSection(
        "appearance",
        "Appearance",
        "palette",
        "Theme, language",
        "How this panel looks. It changes at once, on this device only.",
    ),
    SettingsSection(
        "about",
        "About and updates",
        "info",
        "Version, backup, checks",
        "This version, updates, a backup of your settings, and checks when something is wrong.",
    ),
    SettingsSection(
        "all",
        "All settings",
        "list",
        "Every setting by its config name",
        "Every setting, with the name it has in config.yaml and the developer's own note.",
    ),
)

SETTINGS_SLUGS: Final[tuple[str, ...]] = tuple(item.slug for item in SETTINGS_SECTIONS)
DEFAULT_SETTINGS_SECTION: Final = SETTINGS_SECTIONS[0].slug
#: Where a bare ``?section=Advanced`` (the 2.0.x page of every setting) lands.
ALL_SETTINGS: Final = "all"

_SECTION_BY_SLUG: Final[Mapping[str, SettingsSection]] = {
    item.slug: item for item in SETTINGS_SECTIONS
}

#: The twelve pages of the former Advanced tab, and the section each one's content is in.
#: ``?section=Advanced&page=<old>`` still opens the right place.
OLD_ADVANCED_PAGES: Final[Mapping[str, str]] = {
    "serving": "network",
    "placement": "gpus",
    "accounts": "accounts",
    "engines": "engines",
    "watchdog": "recovery",
    "catalog": "models",
    "integrations": "connect",
    "peers": "about",
    "logs": "notices",
    "config": "all",
    "diagnostics": "about",
    "about": "about",
}


def settings_section(slug: str) -> SettingsSection | None:
    return _SECTION_BY_SLUG.get(slug)


@dataclass(frozen=True)
class Location:
    """Where the panel opens: a tab, plus the section or filter inside it."""

    tab: str = STATUS
    page: str | None = None  # Settings only: the section
    setting: str | None = None  # Settings only: the setting (or panel) to show and focus
    filter: str | None = None  # Models only
    q: str = ""  # Models search text
    model: str | None = None  # Models: open this model's drawer
    repo: str | None = None  # Models: open the add-model dialog on this repo
    quant: str | None = None

    def __post_init__(self) -> None:
        if self.tab not in TOP_TABS:
            raise ValueError(f"unknown tab {self.tab!r}")
        if self.page is not None and self.page not in SETTINGS_SLUGS:
            raise ValueError(f"unknown Settings section {self.page!r}")


#: Every name an older panel accepted, lower-cased, and where it goes now.
#: ``(tab, settings section, models filter)``; the last is the Models chip the old place
#: maps to.
#:
#: Two generations are covered here. The seven 2.0 tabs (``?tab=``) are the keys of
#: ``gui.state.DEEP_LINK_TABS``; the eleven 2.0.x sections (``?section=``) came after.
#: The third, "Advanced", is :data:`OLD_ADVANCED_PAGES`.
LEGACY_ROUTES: Final[Mapping[str, tuple[str, str | None, str | None]]] = {
    # --- the eleven sections of 2.0.x ----------------------------------------
    "overview": (STATUS, None, None),
    "serving": (SETTINGS, "network", None),
    "engines": (SETTINGS, "engines", None),
    "placement": (SETTINGS, "gpus", None),
    "integrations": (SETTINGS, "connect", None),
    "users & keys": (SETTINGS, "accounts", None),
    "users": (SETTINGS, "accounts", None),
    "users-keys": (SETTINGS, "accounts", None),
    "keys": (SETTINGS, "accounts", None),
    "updates": (SETTINGS, "about", None),
    "logs & metrics": (SETTINGS, "notices", None),
    "logs-metrics": (SETTINGS, "notices", None),
    "metrics": (SETTINGS, "notices", None),
    "diagnostics": (SETTINGS, "about", None),
    # --- the seven tabs of 2.0 (state.DEEP_LINK_TABS) ------------------------
    "dashboard": (STATUS, None, None),
    "setup": (STATUS, None, None),
    "download": (MODELS, None, FILTER_DOWNLOADS),
    "downloads": (MODELS, None, FILTER_DOWNLOADS),
    "chat": (TEST_CHAT, None, None),
    "server": (SETTINGS, "connect", None),
    "settings": (SETTINGS, "connect", None),
    "logs": (SETTINGS, "notices", None),
    "log": (SETTINGS, "notices", None),
    "model": (MODELS, None, None),
}

#: Spellings of the new canonical names (and the short forms a hand-typed link uses).
_TAB_ALIASES: Final[Mapping[str, str]] = {
    "status": STATUS,
    "models": MODELS,
    "test chat": TEST_CHAT,
    "test-chat": TEST_CHAT,
    "testchat": TEST_CHAT,
    "settings": SETTINGS,
    "advanced": SETTINGS,
}

#: Query keys the canonical URL keeps.
_PASSTHROUGH: Final[tuple[str, ...]] = ("q", "model", "repo", "quant", "setting")


def _clean(value: Any) -> str:
    return str(value or "").strip()


def old_names() -> tuple[str, ...]:
    """Every legacy name that must still redirect, lower-cased (for tests and docs)."""
    return tuple(sorted(LEGACY_ROUTES))


def resolve_location(query: Mapping[str, Any] | None) -> Location:
    """The place a ``/?...`` query string opens.

    ``section`` (new and 2.0.x) and ``tab`` (2.0) are both read; ``section`` wins when
    both are present. An unknown or missing name opens Status, never an error page. A
    ``repo`` with no tab opens the add-model dialog on Models, which is what the protocol
    handler's ``?tab=download&repo=owner/repo`` has always meant.
    """
    query = query or {}
    name = (_clean(query.get("section")) or _clean(query.get("tab"))).lower()
    page = _clean(query.get("page")).lower() or None
    flt = _clean(query.get("filter")).lower() or None
    text = _clean(query.get("q"))
    model = _clean(query.get("model")) or None
    repo = _clean(query.get("repo") or query.get("model_repo")) or None
    quant = _clean(query.get("quant")) or None

    tab: str | None = _TAB_ALIASES.get(name)
    legacy = LEGACY_ROUTES.get(name)
    if tab is None and legacy is not None:
        tab, legacy_page, legacy_filter = legacy
        page = page or legacy_page
        flt = flt or legacy_filter
    if tab is None:
        # No (known) name: a bare repo/model link still means "the Models page".
        tab = MODELS if (repo or model) else STATUS
    if tab == SETTINGS:
        if name == "advanced":
            # In 2.0.x "Advanced" was the page of every setting, and the only way to reach
            # it was ``?section=Advanced``: a link without a page keeps that meaning. With
            # one, it is a link to a page of the former Advanced tab.
            page = OLD_ADVANCED_PAGES.get(page, page) if page else ALL_SETTINGS
        if page and page not in SETTINGS_SLUGS:
            page = OLD_ADVANCED_PAGES.get(page, DEFAULT_SETTINGS_SECTION)
        # No page stays none: a phone opens on the section list, a wide screen on the first.
        setting = _clean(query.get("setting")) or None
        if setting and not setting.startswith(("set-", "panel-")):
            # A config key ("mcp.pin") is what a person or a script can write.
            from studioforge.gui.settings_map import home

            place = home(setting.lower())
            page, setting = place if place else (page, None)
        return Location(tab=tab, page=page, setting=setting)
    if tab == MODELS:
        flt = flt if flt in MODEL_FILTERS else None
        if repo and not flt:
            flt = FILTER_DOWNLOADS
        return Location(
            tab=tab, filter=flt or FILTER_ALL, q=text, model=model, repo=repo, quant=quant
        )
    return Location(tab=tab)


def canonical_query(location: Location) -> dict[str, str]:
    """The canonical query string for ``location`` (empty for the default, Status)."""
    out: dict[str, str] = {}
    if location.tab == STATUS:
        return out
    out["section"] = location.tab
    if location.tab == SETTINGS and location.page:
        out["page"] = location.page
        if location.setting:
            out["setting"] = location.setting
    if location.tab == MODELS:
        if location.filter and location.filter != FILTER_ALL:
            out["filter"] = location.filter
        for key, value in (
            ("q", location.q),
            ("model", location.model),
            ("repo", location.repo),
            ("quant", location.quant),
        ):
            if value:
                out[key] = value
    return out


def canonical_url(location: Location) -> str:
    """A relative link to ``location`` (never an absolute URL)."""
    query = canonical_query(location)
    return "/?" + urlencode(query, safe="/", quote_via=quote) if query else "/"


def needs_redirect(query: Mapping[str, Any] | None) -> bool:
    """Whether ``query`` uses an old name, so ``/`` should answer with a redirect.

    A canonical link (``?section=Models``, ``?section=Settings&page=notices``) and a bare
    ``/`` are served as they are. Anything an older panel accepted that is not
    canonical today is redirected so the address bar, bookmarks and copied links settle
    on the new form.
    """
    if not query:
        return False
    if "tab" in query or "model_repo" in query:
        return True  # the 2.0 grammar: the canonical form carries neither
    if not any(key in query for key in ("section", "page", "setting", "filter", "repo", "model")):
        return False
    wanted = canonical_query(resolve_location(query))
    got = {
        key: _clean(value)
        for key, value in query.items()
        if key in {"section", "page", "filter", *_PASSTHROUGH} and _clean(value)
    }
    return got != wanted


def section_url(tab: str, page: str | None = None, setting: str | None = None) -> str:
    """A relative link to a tab (and Settings section) for in-panel links."""
    if tab != SETTINGS:
        return canonical_url(Location(tab=tab))
    return canonical_url(Location(tab=tab, page=page or DEFAULT_SETTINGS_SECTION, setting=setting))


__all__ = [
    "ALL_SETTINGS",
    "DEFAULT_SETTINGS_SECTION",
    "FILTER_ALL",
    "FILTER_DOWNLOADS",
    "FILTER_LOADED",
    "FILTER_TESTED",
    "LEGACY_ROUTES",
    "MODELS",
    "MODEL_FILTERS",
    "OLD_ADVANCED_PAGES",
    "SETTINGS",
    "SETTINGS_SECTIONS",
    "SETTINGS_SLUGS",
    "STATUS",
    "TEST_CHAT",
    "TOP_TABS",
    "Location",
    "SettingsSection",
    "canonical_query",
    "canonical_url",
    "needs_redirect",
    "old_names",
    "resolve_location",
    "section_url",
    "settings_section",
]

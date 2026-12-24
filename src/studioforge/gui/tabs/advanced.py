"""All settings: every config key by its own name, for people who know config.yaml.

Settings has one control per key, grouped by what somebody wants to do. This list is the
other way in: the key as it is written in ``config.yaml``, its value now, its default and
limits, the ``SF_`` variable, the developer's note, and a link to the one control. It holds
no controls itself, so nothing can be changed in two places (DECISIONS D26).

It is drawn as one block of markup from the settings registry, so a key added to the
config model is listed here without anyone remembering to.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from studioforge.gui import nav
from studioforge.gui import settings_map as smap
from studioforge.gui import state as st
from studioforge.gui.tabs import GuiContext, viewer_may_change_box
from studioforge.gui.tabs import native as n
from studioforge.gui.tabs.settings_form import limits_text, registry, saved_values

if TYPE_CHECKING:
    from studioforge.gui.tabs.settings_page import SettingsPage

#: Entries of this list may name other programs' addresses, some with a password in them.
_ADDRESS_KEYS = frozenset({"tenants.registry"})


def value_text(value: Any) -> str:
    """A value as config.yaml writes it, short enough for one line."""
    if value is None:
        return "null"
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, (list, tuple, set)):
        return ", ".join(value_text(item) for item in value) if value else "[]"
    if isinstance(value, Mapping):
        if not value:
            return "{}"
        return ", ".join(f"{key}: {value_text(item)}" for key, item in value.items())
    return str(value) if str(value) else '""'


def _at(data: Any, key: str) -> Any:
    for part in key.split("."):
        if not isinstance(data, Mapping):
            return None
        data = data.get(part)
    return data


def _plain(value: Any) -> Any:
    """Numbers and lists compared the way YAML would write them."""
    if isinstance(value, Mapping):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    return value


def entries(ctx: GuiContext) -> list[dict[str, Any]]:
    """One row per config key: its names, its value now, and what the registry says."""
    data = saved_values(ctx)
    trusted = viewer_may_change_box(ctx)
    out: list[dict[str, Any]] = []
    for key, setting in registry().items():
        value = _at(data, key)
        secret = setting.secret or key in st.SECRET_KEYS
        if secret:
            shown = "set" if value else "not set"
        elif key in _ADDRESS_KEYS and value and not trusted:
            shown = f"{len(value)} in the list"
        else:
            shown = value_text(value)
        limits = ""
        if setting.choices:
            limits = "One of: " + ", ".join(str(choice) for choice in setting.choices)
        elif setting.constraints:
            limits = limits_text(setting.constraints)
        out.append(
            {
                "key": key,
                "label": smap.label_for(key),
                "value": shown,
                "changed": bool(value) if secret else _plain(value) != _plain(setting.default),
                "default": "not set" if secret else value_text(setting.default),
                "note": setting.description or st.CONFIG_FIELD_HELP.get(key, ""),
                "limits": limits,
                "env": setting.env,
                "restart": bool(setting.restart_required),
                "home": smap.home(key),
                "file_only": smap.FILE_ONLY_KEYS.get(key, ""),
            }
        )
    return out


def _entry_html(row: Mapping[str, Any]) -> str:
    esc = n.esc
    facts = [("Default", row["default"])]
    if row["limits"]:
        facts.append(("Allowed", row["limits"]))
    if row["env"]:
        facts.append(("Variable for a first start", row["env"]))
    if row["restart"]:
        facts.append(("Used", "After a restart"))
    lines = "".join(f"<dt>{esc(name)}</dt><dd>{esc(str(value))}</dd>" for name, value in facts)
    where = ""
    if row["home"]:
        section, element = row["home"]
        url = nav.section_url(nav.SETTINGS, section, element)
        name = nav.settings_section(section)
        where = (
            f'<a class="ui-link" href="{esc(url)}" data-sf-show="{esc(element)}">'
            f"Change it under {esc(name.label if name else section)}</a>"
        )
    elif row["file_only"]:
        where = f'<p class="sf-note">{esc(row["file_only"])}</p>'
    changed = '<span class="ui-badge ui-badge--info">Changed</span>' if row["changed"] else ""
    words = f"{row['key']} {row['key'].replace('_', ' ')} {row['label']} {row['env']}".lower()
    return (
        f'<details class="sf-all__item" data-words="{esc(words)}"'
        f"{' data-changed' if row['changed'] else ''}>"
        f'<summary><span class="sf-all__key">{esc(row["key"])}</span>'
        f'<span class="sf-all__label">{esc(row["label"])}</span>'
        f'<span class="sf-all__value">{esc(row["value"])}</span>{changed}</summary>'
        f'<div class="sf-all__body"><p>{esc(row["note"])}</p>'
        f'<dl class="sf-facts">{lines}</dl>{where}</div></details>'
    )


def list_html(ctx: GuiContext) -> str:
    return "".join(_entry_html(row) for row in entries(ctx))


def render(page: SettingsPage) -> None:
    """The filter and the list. The filtering is done in the browser (static/sf-panel.js)."""
    with n.Tag("div", cls="sf-all"):
        n.markup(
            '<div class="ui-search">' + n.icon_html("search") + '<input class="ui-input" '
            'type="search" data-sf-all-filter placeholder="Filter by name or config key" '
            'aria-label="Filter all settings"><button class="ui-search__clear" type="button">'
            "</button></div>"
            '<label class="sf-check"><input type="checkbox" class="ui-switch" role="switch" '
            "data-sf-all-changed><span>Only what is not the default</span></label>",
            cls="sf-all__tools",
        )
        n.markup(f"{len(entries(page.ctx))} settings", cls="sf-all__count").props(
            'data-sf-all-count aria-live="polite"'
        )
        listing = n.markup(list_html(page.ctx), cls="ui-settings sf-all__list")

    def refresh(_keys: Any = None) -> None:
        listing.set_content(list_html(page.ctx))
        n.run_js("window.SFSettings && SFSettings.filterAll()")

    page.form.on_saved.append(refresh)
    n.run_js("window.SFSettings && SFSettings.filterAll()")


__all__ = ["entries", "list_html", "render", "value_text"]

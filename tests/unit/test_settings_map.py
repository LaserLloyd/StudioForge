"""Where every setting lives: one control per config key, with words a person can read.

``gui/settings_map.py`` is data, so these tests are what keeps it honest when a key is added
to the config model: a key with no row, or with two, fails here by name.
"""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

import pytest

from studioforge.gui import nav
from studioforge.gui import settings_map as smap
from studioforge.gui.tabs.settings_panels import PANELS
from studioforge.settings_schema import build_registry

REGISTRY = {row.key: row for row in build_registry()}
ROWS = list(smap.rows())
PANEL_ROWS = list(smap.panels())


def test_every_setting_has_exactly_one_place() -> None:
    homes: Counter[str] = Counter()
    for _section, _group, row in ROWS:
        homes[row.key] += 1
    twice = [key for key, count in homes.items() if count > 1]
    assert not twice, f"two controls for one setting: {twice}"

    drawn = {smap.base_key(row.key) for _s, _g, row in ROWS}
    assert not drawn & set(smap.PANEL_KEYS), "a row and a panel control for one setting"
    assert not drawn & set(smap.FILE_ONLY_KEYS), "a control for a setting said to have none"
    placed = drawn | set(smap.PANEL_KEYS) | set(smap.FILE_ONLY_KEYS)
    assert set(REGISTRY) - placed == set(), (
        "settings with no place in the Settings tab: add a Row to gui/settings_map.py"
    )
    assert placed - set(REGISTRY) == set(), "places for settings that do not exist"


def test_only_what_a_form_cannot_hold_is_left_to_the_file() -> None:
    assert set(smap.FILE_ONLY_KEYS) == {"schema", "tenants.registry", "leases.holder_kinds"}
    assert all(smap.FILE_ONLY_KEYS.values()), "each says why"


@pytest.mark.parametrize("key", sorted(REGISTRY))
def test_a_link_to_a_setting_names_a_real_section(key: str) -> None:
    home = smap.home(key)
    if key in smap.FILE_ONLY_KEYS:
        assert home is None
        return
    assert home is not None
    section, element = home
    assert section in nav.SETTINGS_SLUGS
    location = nav.resolve_location({"section": "Settings", "page": section, "setting": element})
    assert (location.page, location.setting) == (section, element)
    assert smap.label_for(key) != key, "a plain name, for error messages and the restart line"


def test_a_link_may_name_a_setting_by_its_config_key() -> None:
    by_key = nav.resolve_location({"section": "Settings", "setting": "mcp.pin"})
    assert (by_key.page, by_key.setting) == ("accounts", "set-mcp-pin")
    panel = nav.resolve_location({"section": "Settings", "setting": "planner.reserved_mb"})
    assert (panel.page, panel.setting) == ("gpus", "panel-cards")
    unknown = nav.resolve_location({"section": "Settings", "page": "models", "setting": "no.such"})
    assert (unknown.page, unknown.setting) == ("models", None)


def test_element_ids_are_unique_and_safe_in_a_link() -> None:
    ids = [smap.row_id(row.key) for _s, _g, row in ROWS]
    ids += [smap.panel_id(panel.id) for _s, panel in PANEL_ROWS]
    ids += [smap.pane_id(slug) for slug in nav.SETTINGS_SLUGS]
    assert len(ids) == len(set(ids))
    assert all(re.fullmatch(r"[a-z0-9-]+", one) for one in ids)


def test_every_section_has_content_and_every_panel_a_builder() -> None:
    assert tuple(smap.SECTIONS) == nav.SETTINGS_SLUGS
    assert all(smap.SECTIONS.values())
    assert {panel.builder for _s, panel in PANEL_ROWS} == set(PANELS)


def test_the_words_on_the_page_are_not_config_keys() -> None:
    """The key and the developer's note belong in the tooltip and on All settings."""
    key_like = re.compile(r"\b(?:[a-z]+_[a-z_]+|[a-z]+\.[a-z]+_[a-z_]+)\b")
    for _section, group, row in ROWS:
        for text in (group.title, group.note, row.label, row.help, row.unit, row.empty):
            assert not key_like.search(text), (row.key, text)
        for text in (*row.options.values(), *(w for ask in row.confirm.values() for w in ask)):
            assert not key_like.search(text), (row.key, text)


def test_labels_are_in_sentence_case_and_say_something() -> None:
    shown = [row.label for _s, _g, row in ROWS] + [group.title for _s, group, _r in ROWS]
    shown += [panel.title for _s, panel in PANEL_ROWS]
    shown += [section.label for section in nav.SETTINGS_SECTIONS]
    names = {"HTTPS", "OpenClaw", "Hugging", "Face", "LM", "Studio", "API", "PIN", "GitHub"}
    names |= {"StudioForge", "GPU", "CPU", "RAM", "URL", "MCP", "PyTorch", "NVML", "CUDA", "JSON"}
    for text in shown:
        assert text[:1].isupper() or not text[:1].isalpha(), text
        words = re.findall(r"[A-Za-z]+", text)[1:]
        shouted = [w for w in words if w[0].isupper() and w not in names and len(w) > 1]
        assert not shouted, (text, shouted)


def test_menu_words_and_questions_belong_to_real_values() -> None:
    for _section, _group, row in ROWS:
        meta = REGISTRY.get(row.key)
        if meta is None:
            continue
        allowed = {str(choice) for choice in meta.choices or ()}
        if row.options:
            assert set(row.options) <= allowed, row.key
        for value in row.confirm:
            assert value in allowed | {"true", "false"}, (row.key, value)


def test_the_choices_that_cut_somebody_off_ask_first() -> None:
    asked = {row.key: set(row.confirm) for _s, _g, row in ROWS if row.confirm}
    assert "false" in asked["gui.enabled"], "the panel would be gone"
    assert "false" in asked["mcp.pin_required"], "agents would need no PIN"


def test_choices_that_can_lock_out_wait_for_save() -> None:
    by_key = {row.key: row for _s, _g, row in ROWS}
    for key in ("server.host", "gui.host", "watchdog.host"):
        assert by_key[key].control == "host", key
    assert by_key["server.tls.mode"].save == "bar"


def test_the_icons_of_the_section_list_exist() -> None:
    sprite = (Path(nav.__file__).parent / "theme" / "icons.svg").read_text(encoding="utf-8")
    for section in nav.SETTINGS_SECTIONS:
        assert f'id="{section.icon}"' in sprite, section.icon


def test_names_older_panels_used_are_search_words() -> None:
    """Somebody who learned the old panel, or reads an old guide, still finds the setting."""
    words = {
        smap.base_key(row.key): f"{row.label} {row.help} {row.keywords}".lower()
        for _s, _g, row in ROWS
    }
    for key, old in (
        ("server.host", "bind address"),
        ("models.default_ttl_s", "ttl"),
        ("server.cors_origins", "cors"),
        ("planner.headroom_fraction", "headroom"),
        ("engine.pinned_tag", "tag"),
        ("server.api_key", "api key"),
        ("mcp.pin", "pin"),
    ):
        assert old in words[key], (key, old)


def test_a_setting_that_does_not_exist_has_no_home() -> None:
    assert smap.home("nope.nothing") is None
    assert smap.label_for("nope.nothing") == "nope.nothing"

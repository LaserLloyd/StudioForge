"""How the Settings tab saves: the bar for typed values, switches that save at once, errors
beside their field, and the note that says a restart is due.

The page is drawn in NiceGUI's simulation and driven with the events a browser sends; what
was written is read back from ``config.yaml``.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest
import yaml
from nicegui import ui

from studioforge.config import Config
from studioforge.gui import nav, tabs
from studioforge.gui.tabs import settings_form as sf
from tests.unit.panel_driver import Settings, buttons, fire, press, tags
from tests.unit.test_gui import _FakeState, make_record
from tests.unit.test_gui_setup_tab import _Probe
from tests.unit.test_panel_interactions import all_text, panel


@pytest.fixture
def config(tmp_path: Path) -> Config:
    cfg = Config(data_dir=tmp_path / "data")
    cfg.models.dir = tmp_path / "models"
    cfg.models.dir.mkdir(parents=True, exist_ok=True)
    cfg.ensure_dirs()
    cfg.save()
    return cfg


@pytest.fixture
def ctx(config: Config) -> tabs.GuiContext:
    state = _FakeState(config)
    state.probe = _Probe()  # type: ignore[assignment]
    state.probe.shutdown = lambda: None  # type: ignore[attr-defined]
    state.registry.all = lambda: [make_record("tiny")]  # type: ignore[attr-defined]
    return tabs.GuiContext(config=config, api_state=state)


@pytest.fixture
def scripts(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Every script the page was sent: the browser's half of Saved, errors and Discard."""
    from studioforge.gui.tabs import native

    sent: list[str] = []
    monkeypatch.setattr(native, "run_js", sent.append)
    return sent


def on_disk(config: Config) -> dict[str, Any]:
    return yaml.safe_load(config.config_path.read_text(encoding="utf-8")) or {}


async def until(check: Any, what: str = "") -> None:
    for _ in range(100):
        if check():
            return
        await asyncio.sleep(0.02)
    raise AssertionError(what or "it did not happen")


# ---------------------------------------------------------------------------
# Typed values
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "whole", "value"),
    [
        ("8080", True, 8080),
        (" 8 080 ", True, 8080),
        ("131,072", True, 131072),
        ("5.0", True, 5),
        ("0.85", False, 0.85),
        ("-1", True, -1),
    ],
)
def test_numbers_are_read_the_way_people_write_them(text: str, whole: bool, value: float) -> None:
    read = sf.parse_number(text, whole=whole, limits={})
    assert read == value and isinstance(read, int) is whole


@pytest.mark.parametrize(
    ("text", "limits", "problem"),
    [
        ("ten", {}, "“ten” is not a number."),
        ("1,5", {}, "“1,5” is not a number."),
        ("2.5", {}, "Use a whole number."),
        ("0", {"ge": 1, "le": 65535}, "Use a number from 1 to 65535."),
        ("0", {"gt": 0}, "Use more than 0."),
        ("-1", {"ge": 0}, "Use 0 or more."),
        ("inf", {"ge": 0}, "Use 0 or more."),
    ],
)
def test_a_number_that_cannot_be_used_says_what_can(
    text: str, limits: dict[str, Any], problem: str
) -> None:
    with pytest.raises(sf.FieldError) as raised:
        sf.parse_number(text, whole=True, limits=limits)
    assert str(raised.value) == problem


@pytest.mark.parametrize(
    ("unit", "text", "words"),
    [
        ("seconds", "600", "10 minutes"),
        ("seconds", "3600", "1 hour"),
        ("seconds", "5400", "1.5 hours"),
        ("seconds", "604800", "7 days"),
        ("seconds", "30", ""),
        ("of 1", "0.85", "85%"),
        ("bytes", "10485760", "10 MiB"),
        ("MiB", "2048", "2 GiB"),
        ("seconds", "soon", ""),
    ],
)
def test_an_amount_is_also_said_in_everyday_words(unit: str, text: str, words: str) -> None:
    assert sf.friendly(unit, text) == words


async def test_a_field_that_also_takes_auto_keeps_a_number_a_number(ctx: tabs.GuiContext) -> None:
    page = Settings("models")
    async with panel(ctx, page.builder):
        field = page.field("models.default_parallel")
        for typed, value in (("auto", "auto"), ("4", 4)):
            field.raw = typed
            assert sf.updates_for(field) == {"models.default_parallel": value}


# ---------------------------------------------------------------------------
# The bar
# ---------------------------------------------------------------------------


async def test_typing_offers_to_save_and_writes_nothing(
    config: Config, ctx: tabs.GuiContext
) -> None:
    before = config.config_path.read_text(encoding="utf-8")
    page = Settings("network")
    async with panel(ctx, page.builder):
        assert not page.bar_shown
        page.type("server.port", "8099")
        assert page.bar_shown and page.bar_text == "Not saved yet: Port"
        assert config.config_path.read_text(encoding="utf-8") == before
        # Typed back to what is saved: nothing is left to save.
        page.type("server.port", str(config.server.port))
        assert not page.bar_shown


async def test_save_writes_every_section_together(config: Config, ctx: tabs.GuiContext) -> None:
    page = Settings("network")
    async with panel(ctx, page.builder) as user:
        page.type("server.port", "8099")
        page.type("models.default_ttl_s", "1,200")
        page.type("server.allowed_hosts", "rig.example, studio.example")
        shown = [slug for slug, dot in page.page.dots.items() if "hidden" not in dot.props]
        assert shown == ["network", "models"], "the section list marks where they are"
        press(user, "Save")
        await until(lambda: not page.bar_shown)
    saved = on_disk(config)
    assert saved["server"]["port"] == 8099
    assert saved["server"]["allowed_hosts"] == ["rig.example", "studio.example"]
    assert saved["models"]["default_ttl_s"] == 1200


async def test_discard_puts_back_what_is_saved(
    config: Config, ctx: tabs.GuiContext, scripts: list[str]
) -> None:
    before = config.config_path.read_text(encoding="utf-8")
    page = Settings("network")
    async with panel(ctx, page.builder) as user:
        page.type("server.port", "8099")
        scripts.clear()
        press(user, "Discard")
        assert not page.bar_shown
        assert page.field("server.port").raw == str(config.server.port)
        assert any(f'e.value = "{config.server.port}"' in script for script in scripts)
    assert config.config_path.read_text(encoding="utf-8") == before


async def test_a_bad_value_stops_the_whole_save_and_stays_typed(
    config: Config, ctx: tabs.GuiContext, scripts: list[str]
) -> None:
    before = config.config_path.read_text(encoding="utf-8")
    page = Settings("network")
    async with panel(ctx, page.builder) as user:
        page.type("server.port", "70000")
        page.type("models.default_ttl_s", "60")
        press(user, "Save")
        await until(lambda: page.bar_text.startswith("Nothing was saved"))
        assert page.field("server.port").error == "Use a number from 1 to 65535."
        assert page.field("server.port").raw == "70000" and page.bar_shown
        assert page.bar_text == "Nothing was saved. Check Port."
        assert any("SFSettings.show" in script for script in scripts), "the field comes into view"
        # Typing again takes the message away.
        page.type("server.port", "7000")
        assert page.field("server.port").error == ""
    assert config.config_path.read_text(encoding="utf-8") == before


async def test_a_value_the_server_refuses_is_explained_at_its_field(
    config: Config, ctx: tabs.GuiContext
) -> None:
    page = Settings("engines")
    async with panel(ctx, page.builder) as user:
        page.type("gateway.child_port_start", "20000")
        page.type("gateway.child_port_end", "19000")
        press(user, "Save")
        await until(lambda: page.bar_text.startswith("Nothing was saved"))
        wrong = [f for f in page.form.fields.values() if f.error]
        assert wrong and all("gateway.child_port" in f.key for f in wrong)
        assert wrong[0].error == "The first port must be lower than the last."
    assert on_disk(config).get("gateway", {}).get("child_port_start") != 20000


async def test_a_save_elsewhere_keeps_what_is_being_typed(
    config: Config, ctx: tabs.GuiContext
) -> None:
    page = Settings("network")
    async with panel(ctx, page.builder):
        page.type("server.port", "8099")
        await tabs.apply_config_updates(ctx, {"models.default_ttl_s": 77})
        page.form.reread()
        page.form.paint_bar()
        assert page.field("models.default_ttl_s").raw == "77"
        assert page.field("server.port").raw == "8099" and page.bar_shown


async def test_looking_for_cards_again_keeps_a_typed_reserve(
    config: Config, ctx: tabs.GuiContext
) -> None:
    page = Settings("gpus")
    async with panel(ctx, page.builder) as user:
        page.type("planner.reserved_mb.3", "2048")
        old = page.field("planner.reserved_mb.3")
        press(user, "Look for cards again")
        await until(lambda: page.field("planner.reserved_mb.3") is not old)
        assert page.field("planner.reserved_mb.3").raw == "2048" and page.bar_shown
        press(user, "Save")
        await until(lambda: not page.bar_shown)
    assert on_disk(config)["planner"]["reserved_mb"] == {"3": 2048}


async def test_the_timers_for_each_priority_are_saved_as_one_map(
    config: Config, ctx: tabs.GuiContext
) -> None:
    config.models.ttl_by_priority = {1: 900, 2: 600}
    config.save()
    page = Settings("models")
    async with panel(ctx, page.builder) as user:
        page.type("models.ttl_by_priority.1", "0")
        page.type("models.ttl_by_priority.2", "")
        press(user, "Save")
        await until(lambda: not page.bar_shown)
    assert on_disk(config)["models"]["ttl_by_priority"] == {"1": 0}


# ---------------------------------------------------------------------------
# Switches and menus
# ---------------------------------------------------------------------------


async def test_a_switch_saves_at_once_and_says_so(
    config: Config, ctx: tabs.GuiContext, scripts: list[str]
) -> None:
    page = Settings("models")
    was = config.models.auto_load_pinned
    async with panel(ctx, page.builder):
        page.choose("models.auto_load_pinned", not was)
        await until(lambda: config.models.auto_load_pinned is not was)
        await until(lambda: any('"saved"' in script for script in scripts))
        assert not page.bar_shown
    assert on_disk(config)["models"]["auto_load_pinned"] is not was


async def test_a_card_switched_off_joins_the_excluded_list(
    config: Config, ctx: tabs.GuiContext
) -> None:
    config.planner.excluded_devices = [7]  # a card that is not fitted now keeps its entry
    config.save()
    page = Settings("gpus")
    async with panel(ctx, page.builder):
        page.choose("planner.excluded_devices.3", False)
        await until(lambda: config.planner.excluded_devices == [3, 7])
        page.choose("planner.excluded_devices.3", True)
        await until(lambda: config.planner.excluded_devices == [7])


async def test_a_file_type_rule_is_saved_inside_its_table(
    config: Config, ctx: tabs.GuiContext
) -> None:
    family = sorted(config.planner.quant_affinity)[0]
    page = Settings("gpus")
    key = f"planner.quant_affinity.{family}.mode"
    rest = {name: rule.mode for name, rule in config.planner.quant_affinity.items()}
    async with panel(ctx, page.builder):
        page.choose(key, "require")
        await until(lambda: config.planner.quant_affinity[family].mode == "require")
    now = {name: rule.mode for name, rule in config.planner.quant_affinity.items()}
    assert now == {**rest, family: "require"}


@pytest.mark.parametrize(("answer", "saved"), [("Cancel", True), ("Turn off", False)])
async def test_a_switch_that_cuts_somebody_off_asks_first(
    config: Config, ctx: tabs.GuiContext, answer: str, saved: bool
) -> None:
    from studioforge.gui import settings_map as smap

    row = next(row for _slug, _group, row in smap.rows() if row.key == "gui.enabled")
    title, _body, action = row.confirm["false"]
    page = Settings("appearance")
    async with panel(ctx, page.builder) as user:
        page.choose("gui.enabled", False)
        await user.should_see(title)
        assert config.gui.enabled is True, "nothing is written before the answer"
        press(user, "Cancel" if answer == "Cancel" else action)
        if saved:
            await user.should_not_see(title)
        else:
            await until(lambda: on_disk(config)["gui"]["enabled"] is False)
        assert page.field("gui.enabled").raw is saved
    assert on_disk(config).get("gui", {}).get("enabled", True) is saved


async def test_who_may_reach_the_server_waits_in_the_bar_and_needs_a_sign_in(
    config: Config, ctx: tabs.GuiContext
) -> None:
    """Opening the network door is never one stray click, and never without an admin."""
    before = config.server.host
    page = Settings("network")
    async with panel(ctx, page.builder) as user:
        page.choose("server.host", "0.0.0.0")
        assert page.bar_shown and config.server.host == before
        press(user, "Save")
        await until(lambda: page.bar_text.startswith("Nothing was saved"))
        assert page.field("server.host").error == sf.NEEDS_ADMIN
    assert on_disk(config).get("server", {}).get("host", before) == before


# ---------------------------------------------------------------------------
# Restart, secrets, and who may change things
# ---------------------------------------------------------------------------


async def test_a_setting_that_waits_for_a_restart_says_so_until_it_is_undone(
    config: Config, ctx: tabs.GuiContext
) -> None:
    first = str(config.server.port)
    page = Settings("network")
    async with panel(ctx, page.builder) as user:
        assert "hidden" in page.page.restart_box.props
        page.type("server.port", "8099")
        press(user, "Save")
        await until(lambda: page.badge_shown("server.port"))
        assert "hidden" not in page.page.restart_box.props
        assert "Port" in str(page.page.restart_text.text)
        assert buttons(user, "Restart now")
        assert page.field("server.port").saved == "8099", "the new number stays in the field"
        page.type("server.port", first)
        press(user, "Save")
        await until(lambda: not page.badge_shown("server.port"))
        assert "hidden" in page.page.restart_box.props


async def test_a_key_is_never_in_its_field_and_clearing_it_asks_first(
    config: Config, ctx: tabs.GuiContext
) -> None:
    from studioforge.gui.tabs.settings_panels import CLEAR_CONFIRM

    title, body, _action = CLEAR_CONFIRM["server.api_key"]
    secret = "sf-made-up-key-for-a-test-1234"
    config.server.api_key = secret
    config.save()
    page = Settings("accounts")
    async with panel(ctx, page.builder) as user:
        field = page.field("server.api_key")
        assert field.raw == "" and secret not in all_text(user)
        assert secret not in str(field.control.props)
        press(user, "Clear", label=f"Clear: {field.row.label}")
        await user.should_see(title)
        await user.should_see(body)
        assert config.server.api_key == secret
        press(user, "Cancel")
    assert on_disk(config)["server"]["api_key"] == secret


async def test_a_new_pin_asks_first_and_is_saved(config: Config, ctx: tabs.GuiContext) -> None:
    from studioforge.gui.tabs.settings_panels import NEW_PIN_CONFIRM

    before = config.mcp.pin
    title, body, action = NEW_PIN_CONFIRM
    page = Settings("accounts")
    async with panel(ctx, page.builder) as user:
        press(user, "Make a new PIN")
        await user.should_see(title)
        await user.should_see(body)
        assert config.mcp.pin == before
        fire(next(b for b in buttons(user, action) if isinstance(b, ui.button)))
        await until(lambda: config.mcp.pin != before)
    assert on_disk(config)["mcp"]["pin"] == config.mcp.pin


async def test_a_viewer_who_may_not_change_the_box_gets_locked_controls(
    ctx: tabs.GuiContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sf, "viewer_may_change_box", lambda _ctx: False)
    page = Settings("network")
    async with panel(ctx, page.builder):
        unlocked = [f.key for f in page.form.fields.values() if f.control.enabled]
        assert unlocked == []


# ---------------------------------------------------------------------------
# Nothing changes by being shown
# ---------------------------------------------------------------------------


async def test_every_setting_reads_back_as_the_value_it_was_drawn_from(
    ctx: tabs.GuiContext,
) -> None:
    """Text in a field, saved without a change, would write exactly what is saved now."""
    page = Settings("all")
    async with panel(ctx, page.builder):
        for section in nav.SETTINGS_SECTIONS:
            page.page.fill(section.slug)
        assert page.form.pending_updates() == ({}, {}) and not page.bar_shown
        for field in page.form.fields.values():
            if field.kind == "secret":
                continue
            read = (
                field.read_own if field.read_own else lambda f=field: page.form.saved_value(f.key)
            )
            saved = read()
            if saved == "" and field.nullable:
                saved = None
            assert field.parse() == saved, field.key


async def test_all_settings_lists_every_key_with_a_way_to_it(ctx: tabs.GuiContext) -> None:
    page = Settings("all")
    async with panel(ctx, page.builder) as user:
        listed = " ".join(
            str(e.props.get("innerHTML", "")) + str(getattr(e, "text", "")) for e in tags(user)
        ) + all_text(user)
        content = listed + " ".join(
            str(getattr(e, "content", "") or "") for e in user.client.elements.values()
        )
        missing = [key for key in sf.registry() if key not in content]
        assert missing == []

"""The panel's engines: the installed list and its actions, custom builds, rules, and the
picker in a model's details, clicked against the real engine library (D98)."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest
from nicegui import ui

from studioforge.core.engine import EngineError
from studioforge.core.engine_library import EngineRule
from studioforge.gui import nav, tabs
from studioforge.gui.tabs import engines, models_page, setup
from studioforge.types import InstanceInfo, LoadPlan
from tests.unit import panel_driver as driver
from tests.unit.panel_driver import Settings
from tests.unit.test_arch_probe import make_engine
from tests.unit.test_model_files import record_for
from tests.unit.test_panel_interactions import all_text, only, panel
from tests.unit.test_panel_model_files import _press

# The fixture is the CLI tests': three fake engines, one model only two of them include.
from tests.unit.test_sfctl_engine import FORK, MODEL, NEW, OLD, state  # noqa: F401


@pytest.fixture()
def ctx(state: Any) -> tabs.GuiContext:  # noqa: F811
    return tabs.GuiContext(config=state.config, api_state=state)


def engines_page(ctx: tabs.GuiContext) -> None:
    Settings("engines").builder(ctx)


def model_page(ctx: tabs.GuiContext) -> None:
    models_page.render(ctx, nav.Location(nav.MODELS, model=MODEL), lambda _location: None)


def buttons(user: Any, label: str) -> list[Any]:
    return sorted(
        driver.buttons(user, label),
        key=lambda e: e.id,
    )


async def shown(user: Any, label: str) -> Any:
    """The button labelled ``label``, once it is visible."""
    for _ in range(100):
        hits = [b for b in buttons(user, label) if b.visible]
        if hits:
            return hits[0]
        await asyncio.sleep(0.05)
    raise AssertionError(f"no visible button {label!r}")


def running(ctx: tabs.GuiContext, tag: str) -> None:
    instance = InstanceInfo(
        model_id=MODEL,
        state="ready",
        port=18100,
        resolved_engine_tag=tag,
        plan=LoadPlan(model_id=MODEL, devices=[0]),
    )
    ctx.supervisor.list = lambda: [instance]
    ctx.supervisor.get = lambda model_id: instance if model_id == MODEL else None


# ---------------------------------------------------------------------------
# The words
# ---------------------------------------------------------------------------


def test_the_remove_reason_names_what_to_do() -> None:
    def reason(**row: Any) -> str | None:
        return engines.remove_blocker({"tag": "x", "used_by": {}, **row}, "b1")

    assert reason() is None
    assert "default" in (reason(is_default=True) or "")
    assert "engine.pinned_tag" in (reason(tag="b1") or "")
    assert "Unload" in (reason(used_by={"running": ["m"]}) or "")
    assert "Chosen for m" in (reason(used_by={"pinned": ["m"]}) or "")
    assert "rule" in (reason(used_by={"rules": ["r"]}) or "")


def test_used_by_names_a_few_and_counts_the_rest() -> None:
    row = {"used_by": {"pinned": list("abcde"), "rules": ["1"]}}
    assert engines.used_by_text(row) == "chosen for: a, b, c and 2 more · 1 rule"
    assert engines.used_by_text({}) == "nothing"


def test_used_by_names_the_models_that_chose_it_by_themselves() -> None:
    row = {"tag": "x", "used_by": {"automatic": ["m"]}}
    assert engines.used_by_text(row) == "chosen automatically for: m"
    assert engines.remove_blocker(row, None) is None, "the library knows if another can load it"


def test_a_removal_names_the_folder_that_stayed() -> None:
    assert engines.removed_text("x", {"freed_bytes": 0}).endswith("freed")
    text = engines.removed_text("x", {"freed_bytes": 0, "leftovers": "_x.removed-1"})
    assert "_x.removed-1" in text and "delete that folder later" in text


def test_the_picker_says_which_engines_cannot_load_the_model() -> None:
    payload = {
        "default": "b1",
        "pinned": "gone",
        "choice": {"source": "pin", "engine_tag": "gone"},
        "engines": [
            {"tag": "b1", "name": "llama.cpp b1", "includes_architecture": False},
            {"tag": "f-2", "name": "Fork", "includes_architecture": True, "health": "failed"},
            {"tag": "b3", "name": "llama.cpp b3", "includes_architecture": None},
        ],
    }
    options = engines.engine_options(payload)
    assert options[""] == "Default (b1)"
    assert options["b1"] == "b1 · does not include this architecture"
    assert options["f-2"] == "Fork (f-2) · failed its last check"
    assert options["b3"] == "b3" and options["gone"] == "gone · not installed"
    by_rule = {**payload, "choice": {"source": "rule", "engine_tag": "f-2"}}
    assert engines.engine_options(by_rule)[""] == "No fixed choice: f-2 (your rule)"


def test_the_suggestion_drops_the_shell_commands() -> None:
    text = engines.suggestion_text(
        {"text": "The installed engine b2 includes 'x': use it (`sfctl engine a b`)."}
    )
    assert text == "The installed engine b2 includes 'x': use it."


# ---------------------------------------------------------------------------
# Settings > Engines
# ---------------------------------------------------------------------------


async def test_the_list_shows_each_engine_once_with_its_state(ctx: tabs.GuiContext) -> None:
    async with panel(ctx, engines_page) as user:
        await user.should_see("Acme fork", retries=100)
        text = all_text(user)
        assert "Not checked" in text
        assert "Used by: every model without its own choice" in text
        assert len(buttons(user, "Details")) == 3 and len(buttons(user, "Make default")) == 2
        assert "activate + reload" not in text, "one list, not three"
        assert "Check for update" in text and "List releases" in text, "the old controls stay"
        assert len(buttons(user, "Install this build")) == 1, "one place to install, not two"
        blocked = [b for b in buttons(user, "Remove") if not b.enabled]
        assert len(blocked) == 1, "the default cannot be removed"


def test_a_long_list_folds_what_nobody_uses() -> None:
    def row(number: int, **over: Any) -> dict[str, Any]:
        return {"tag": f"b{number}", "installed_at": number, "used_by": {}, **over}

    rows = [row(n) for n in range(1, 30)]
    rows[4]["is_default"] = True
    rows[7]["used_by"] = {"pinned": ["m"]}
    rows[9]["custom"] = True
    rows[11]["health"] = {"state": "failed"}
    shown, folded = engines.split_rows(rows, "b3")
    assert [r["tag"] for r in shown] == ["b5", "b3", "b8", "b10", "b12", "b29"]
    assert len(folded) == 23
    assert engines.split_rows(rows[:6], None)[1] == [], "a short list is shown whole"


async def test_clean_up_lists_first_and_removes_only_after_the_question(
    ctx: tabs.GuiContext,
) -> None:
    for number in range(20):
        make_engine(ctx.config.engines_dir, f"b10{number:03d}")
    before = len(ctx.engine_manager.installed())
    async with panel(ctx, engines_page) as user:
        await user.should_see("more that nothing uses", retries=100)
        user.find("Clean up old engines").click()
        await user.should_see("19 engines would be removed", retries=100)
        assert "b12000" in all_text(user) and "one of the newest 3" in all_text(user)
        only(user, content="Newest official engines to keep").set_value(0)
        await user.should_see("keep at least 1 engine", retries=100)
        assert not [b for b in buttons(user, "Remove 19") if b.enabled]
        only(user, content="Newest official engines to keep").set_value(5)
        await user.should_see("17 engines would be removed", retries=100)
        assert len(ctx.engine_manager.installed()) == before, "nothing went yet"
        _press(user, await shown(user, "Remove 17"))
        await user.should_see("17 engines removed", retries=200)
    left = {info.tag for info in ctx.engine_manager.installed()}
    assert {OLD, NEW, FORK} <= left and len(left) == before - 17


async def test_a_listed_release_fills_the_install_box(
    ctx: tabs.GuiContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def releases(_limit: int) -> list[str]:
        return ["b13000", NEW]

    installed: list[str] = []

    async def install(_ctx: Any, tag: str, _refresh: Any) -> None:
        installed.append(tag)

    monkeypatch.setattr(ctx.engine_manager, "list_releases", releases)
    monkeypatch.setattr(setup, "install_engine", install)
    async with panel(ctx, engines_page) as user:
        user.find("List releases").click()
        _press(user, await shown(user, "b13000"))
        driver.press(user, "Install this build")
        for _ in range(100):
            if installed:
                break
            await asyncio.sleep(0.02)
    assert installed == ["b13000"]


def test_the_health_card_tells_the_real_posture(state: Any) -> None:  # noqa: F811
    """It said "auth disabled (open on the LAN)" on a server whose keys were enforced."""
    from studioforge.gui.tabs.server import listening_lines

    ctx = tabs.GuiContext(config=state.config, api_state=state)
    state.config.server.host = state.config.gui.host = state.config.watchdog.host = "127.0.0.1"
    where, auth = listening_lines(ctx)
    assert where.startswith("gateway listening on 127.0.0.1:1234 ·")
    assert auth == "sign-in: not required; only this computer can reach the server"
    state.config.server.host = "0.0.0.0"
    where, auth = listening_lines(ctx)
    assert "127.0.0.1:1234 (0.0.0.0:1234 after a restart)" in where, "saved is not yet bound"
    assert "NOT required" in auth
    state.accounts.create_key("bot", "inference")
    assert listening_lines(ctx)[1] == "sign-in: required (a key or an account)"


def test_the_viewer_is_named_by_the_keys_name(
    state: Any,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ctx = tabs.GuiContext(config=state.config, api_state=state)
    record, _token = state.accounts.create_key("laptop", "admin")
    for actor, shown_as in (
        (f"key:{record.id}", "the key 'laptop'"),
        ("key:gone", "the key gone"),
        ("owner:sam", "sam (owner account)"),
        ("legacy", "the server.api_key credential"),
    ):
        monkeypatch.setattr(tabs, "viewer_actor", lambda actor=actor: actor)
        assert tabs.viewer_label(ctx) == shown_as


async def test_make_default_asks_about_the_loaded_models_and_can_be_undone(
    ctx: tabs.GuiContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    ctx.config.engine.auto_select = False  # else the model has its own engine already
    running(ctx, OLD)
    reloads: list[str] = []

    async def reload_resident(**kwargs: Any) -> dict[str, Any]:
        reloads.append(kwargs["source"])
        return {"restarted": [MODEL], "skipped": [], "failed": []}

    monkeypatch.setattr(ctx.manager, "reload_resident", reload_resident)
    async with panel(ctx, engines_page) as user:
        await user.should_see("Acme fork", retries=100)
        _press(user, buttons(user, "Make default")[0])
        await user.should_see(f"Loaded now on the current default: {MODEL}", retries=50)
        user.find("Only from the next load").click()
        await user.should_see("loaded models move to it when they reload", retries=100)
        assert ctx.engine_manager.active().tag in (NEW, FORK) and reloads == []

        _press(user, await shown(user, "Back to previous"))
        await user.should_see(f"Make {OLD} the default engine?", retries=100)
        _press(user, buttons(user, "Make default")[-1])
        for _ in range(100):
            if ctx.engine_manager.active().tag == OLD:
                break
            await asyncio.sleep(0.05)
    assert ctx.engine_manager.active().tag == OLD


async def test_details_rename_check_and_remove(ctx: tabs.GuiContext) -> None:
    async def capture(_binary: Path, _args: list[str], **_kwargs: Any) -> tuple[int, str]:
        return 1, ""

    ctx.engine_manager._capture = capture
    async with panel(ctx, engines_page) as user:
        await user.should_see("Acme fork", retries=100)
        rows = {b.id: b for b in buttons(user, "Details")}
        _press(user, rows[min(rows)])  # the default comes first
        await user.should_see(f"Engine {OLD}", retries=50)
        await user.should_see("Save name and notes", retries=100)
        (name,) = (e for e in user.find(kind=ui.input).elements if e.props.get("label") == "Name")
        name.set_value("Old faithful")
        user.find("Save name and notes").click()
        await user.should_see(f"{OLD} saved", retries=100)
        assert ctx.engine_library.row(ctx.engine_library._require(OLD))["name"] == "Old faithful"

    async with panel(ctx, engines_page) as user:
        await user.should_see("Acme fork", retries=100)
        _press(user, buttons(user, "Check")[-1])  # the default is listed first
        await user.should_see("'--version' failed", retries=100)
        free = [b for b in buttons(user, "Remove") if b.enabled]
        _press(user, free[-1])
        await user.should_see("Its files are deleted from this server", retries=50)
        user.find("Remove engine").click()
        await user.should_see("freed", retries=100)
    assert len(ctx.engine_manager.installed()) == 2


async def test_adding_an_engine_checks_the_form_shows_the_error_and_then_adds(
    ctx: tabs.GuiContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    sent: list[Any] = []

    async def add(source: str, **kwargs: Any) -> dict[str, Any]:
        sent.append((source, kwargs))
        if len(sent) == 1:
            raise EngineError("release v9 of acme/llama.cpp does not exist")
        return ctx.engine_library.row(ctx.engine_library._require(FORK), detail=True)

    monkeypatch.setattr(ctx.engine_library, "add", add)
    async with panel(ctx, engines_page) as user:
        await user.should_see("Acme fork", retries=100)
        user.find("Add custom engine").click()
        await user.should_see("only add one you trust", retries=50)
        user.find("Add engine").click()
        await user.should_see("Please give the repository, the release tag, a name.", retries=50)
        only(user, content="Repository").set_value("acme/llama.cpp")
        only(user, content="Release tag").set_value("v9")
        only(user, content="What you want to call it").set_value("Acme")
        user.find("Add engine").click()
        await user.should_see("release v9 of acme/llama.cpp does not exist", retries=100)
        user.find("Add engine").click()
        await user.should_see(f"{FORK} added", retries=100)
    assert sent[1][0] == "github" and sent[1][1]["repo"] == "acme/llama.cpp"
    assert "path" not in sent[1][1] and sent[1][1]["name"] == "Acme"


async def test_adding_is_explained_away_when_the_policy_forbids_it(ctx: tabs.GuiContext) -> None:
    ctx.config.engine.custom_engines = "off"
    async with panel(ctx, engines_page) as user:
        await user.should_see("Acme fork", retries=100)
        user.find("Add custom engine").click()
        await user.should_see("engine.custom_engines: off", retries=50)
        assert not buttons(user, "Add engine")


def test_local_means_the_browser_is_on_this_machine(
    ctx: tabs.GuiContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Being signed in as an admin from elsewhere is not enough for ``local``."""
    from types import SimpleNamespace

    def viewer(host: str) -> None:
        request = SimpleNamespace(client=SimpleNamespace(host=host), headers={}, url=None)
        fake = SimpleNamespace(client=SimpleNamespace(request=request))
        monkeypatch.setattr(engines.ui, "context", fake)

    viewer("192.168.1.9")
    assert "server's own machine" in (engines.custom_engine_refusal(ctx) or "")
    ctx.config.engine.custom_engines = "admin"
    assert engines.custom_engine_refusal(ctx) is None
    ctx.config.engine.custom_engines = "local"
    viewer("127.0.0.1")
    assert engines.custom_engine_refusal(ctx) is None


async def test_a_rule_previews_its_models_and_can_be_removed(ctx: tabs.GuiContext) -> None:
    async with panel(ctx, engines_page) as user:
        await user.should_see("No rules.", retries=100)
        only(user, content="Model name").set_value("other/*")
        await user.should_see("Matches no model in the library yet")
        only(user, content="Model name").set_value("pub/Tiny-*")
        await user.should_see(f"Matches now: {MODEL}")
        only(user, content="Use engine").set_value(NEW)
        user.find("Add rule").click()
        await user.should_see(f"Models named 'pub/Tiny-*' → {NEW}", retries=100)
        assert ctx.engine_library.choose(ctx.registry.get(MODEL)).source == "rule"
        await user.should_not_see("does not include the architecture")
        user.find("Remove rule").click()
        await user.should_see("No rules.", retries=100)
        only(user, content="Model name").set_value("pub/Tiny-*")
        only(user, content="Use engine").set_value(OLD)
        user.find("Add rule").click()
        await user.should_see(f"{OLD} cannot load {MODEL}", retries=100)
        user.find("Remove rule").click()
        await user.should_see("No rules.", retries=100)
    assert ctx.engine_library.rules() == []


async def test_removing_an_engine_a_model_chose_by_itself_says_so(
    ctx: tabs.GuiContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    real = ctx.engine_library.users

    def users(tag: str, **kwargs: Any) -> dict[str, list[str]]:
        return {**real(tag, **kwargs), "automatic": [MODEL]}

    monkeypatch.setattr(ctx.engine_library, "users", users)
    async with panel(ctx, engines_page) as user:
        await user.should_see(f"chosen automatically for: {MODEL}", retries=100)
        _press(user, [b for b in buttons(user, "Remove") if b.enabled][-1])
        await user.should_see("Another installed engine takes over", retries=50)


# ---------------------------------------------------------------------------
# A model's engine
# ---------------------------------------------------------------------------


async def test_a_model_the_default_cannot_load_is_fixed_with_one_click(
    ctx: tabs.GuiContext,
) -> None:
    ctx.config.engine.auto_select = False
    async with panel(ctx, model_page) as user:
        await user.should_see("This engine cannot load the model.", retries=100)
        assert f"Uses {OLD}: it uses the default engine." in all_text(user)
        advice = [line for line in all_text(user).splitlines() if "The installed engine" in line]
        assert any("sfctl" not in line for line in advice), "the button does it, not the shell"
        _press(user, await shown(user, f"Use {NEW} for this model"))
        await user.should_see("this model is pinned to it.", retries=100)
        await user.should_not_see("This engine cannot load the model.", retries=50)
    assert ctx.registry.get(MODEL).settings.engine_tag == NEW


async def test_choosing_an_engine_for_a_running_model_offers_the_reload(
    ctx: tabs.GuiContext,
) -> None:
    running(ctx, OLD)
    async with panel(ctx, model_page) as user:
        await user.should_see("Engine to use", retries=100)
        only(user, content="Engine to use").set_value(FORK)
        await user.should_see(f"It is running on {OLD} now: reload to apply.", retries=100)
        await user.should_see("Reload to apply")
        only(user, content="Engine to use").set_value("")
        for _ in range(100):
            if ctx.registry.get(MODEL).settings.engine_tag is None:
                break
            await asyncio.sleep(0.05)
    assert ctx.registry.get(MODEL).settings.engine_tag is None


async def test_the_settings_dialog_has_the_same_picker(ctx: tabs.GuiContext) -> None:
    from studioforge.gui.tabs import models

    record = ctx.registry.get(MODEL)

    def dialog(page_ctx: tabs.GuiContext) -> None:
        models._settings_dialog(page_ctx, record, None)

    async with panel(ctx, dialog) as user:
        await user.should_see("Expert", retries=50)
        assert "Engine tag override" not in all_text(user)
        picker = only(user, content="Engine", kind=ui.select)
        for _ in range(100):
            if NEW in picker.options:
                break
            await asyncio.sleep(0.05)
        assert picker.options[OLD] == f"{OLD} · does not include this architecture"
        assert picker.value == ""


def test_a_model_on_its_own_engine_is_labelled_not_warned_about(ctx: tabs.GuiContext) -> None:
    running(ctx, FORK)
    (instance,) = ctx.supervisor.list()
    ctx.config.engine.auto_select = False
    drift = engines.running_engine_badge(ctx, instance, OLD)
    assert drift is not None and drift[1] == "warning", "nothing gives it that engine now"
    asyncio.run(engines.set_model_engine(ctx, MODEL, FORK))
    own = engines.running_engine_badge(ctx, instance, OLD)
    assert own is not None and own[:2] == (f"engine {FORK}", "info")
    assert engines.running_engine_badge(ctx, instance, FORK) is None


def test_a_persona_points_at_its_base(tmp_path: Path) -> None:
    from studioforge.gui import state as st

    persona = record_for(tmp_path / "x.gguf").model_copy(
        update={"id": "v/p", "is_virtual": True, "base_model_id": MODEL}
    )
    assert st.shares_base_instance(persona)
    rule = EngineRule(id="1", engine_tag=NEW, model="pub/Tiny-*")
    assert engines.matching_models(rule, [persona]) == ["v/p"], "a rule covers the copies"

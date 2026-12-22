"""The Models page's upkeep controls, clicked: tags and note, tag filter, verify, disk use,
and what the delete dialog says and refuses (D100)."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from nicegui import ui

from studioforge.api.model_files_routes import verify_jobs
from studioforge.config import Config
from studioforge.core.model_notes import ModelNotes
from studioforge.core.registry import Registry
from studioforge.db import Database
from studioforge.gui import nav, tabs
from studioforge.gui.tabs import models_page
from studioforge.types import ModelSettings
from tests.unit.test_gui import _FakeState
from tests.unit.test_model_files import BASE, OTHER, downloaded, make_gguf
from tests.unit.test_panel_four_tabs import _Manager, _Supervisor
from tests.unit.test_panel_interactions import all_text, only, panel


@pytest.fixture()
def state(tmp_path: Path) -> Iterator[Any]:
    config = Config(data_dir=tmp_path / "data", models={"dir": tmp_path / "models"})
    config.ensure_dirs()
    for model_id in (BASE, OTHER):
        make_gguf(tmp_path / "models" / f"{model_id}.gguf")
    db = Database(config.db_path)
    db.migrate()
    fake = _FakeState(config)
    fake.db = db  # type: ignore[attr-defined]
    fake.registry = Registry(config, db)  # type: ignore[assignment]
    fake.registry.scan()
    fake.supervisor = _Supervisor([])  # type: ignore[assignment]
    fake.manager = _Manager()  # type: ignore[assignment]
    yield fake
    verify_jobs(fake).close()
    db.close()


@pytest.fixture()
def ctx(state: Any) -> tabs.GuiContext:
    return tabs.GuiContext(config=state.config, api_state=state)


def page(ctx: tabs.GuiContext, model: str | None = None) -> None:
    location = nav.Location(nav.MODELS, model=model)
    models_page.render(ctx, location, lambda _location: None)


async def test_tags_are_saved_shown_and_filtered_by(ctx: tabs.GuiContext, state: Any) -> None:
    async with panel(ctx, lambda c: page(c, BASE)) as user:
        await user.should_see("Files & notes", retries=50)
        only(user, kind=ui.expansion, content="Files & notes").open()
        only(user, content="Tags, separated by commas").set_value("Coding, fast")
        only(user, kind=ui.textarea, content="Note").set_value("good at maths")
        user.find("Save tags and note").click()
        await user.should_see(f"tags and note saved for {BASE}", retries=50)
        saved = ModelNotes(state.db).get(BASE)
        assert saved.tags == ("coding", "fast") and saved.note == "good at maths"

        await user.should_see("2 model(s)", retries=50)
        picker = next(
            e
            for e in user.find(kind=ui.select).elements
            if e.props.get("aria-label") == "Tag filter"
        )
        picker.set_value("coding")
        await user.should_see("1 of 2 model(s)", retries=50)
    assert state.registry.get(BASE).settings == ModelSettings(), "not a setting"


async def test_verify_from_the_drawer_shows_the_result(
    ctx: tabs.GuiContext, state: Any, tmp_path: Path
) -> None:
    downloaded(state.db, tmp_path / "models" / f"{BASE}.gguf")
    async with panel(ctx, lambda c: page(c, BASE)) as user:
        await user.should_see("Files & notes", retries=50)
        only(user, kind=ui.expansion, content="Files & notes").open()
        await user.should_see("not verified yet", retries=50)
        user.find("Verify files").click()
        await user.should_see("Every file matches the sha256", retries=100)
        assert "sha256 recorded · ok" in all_text(user)


async def test_the_disk_dialog_lists_models_and_folders(ctx: tabs.GuiContext) -> None:
    async with panel(ctx, page) as user:
        user.find("Disk use").click()
        await user.should_see("Largest first", retries=100)
        text = all_text(user)
        assert "in 2 model(s)" in text and "free on" in text and OTHER in text


async def test_the_delete_dialog_names_copies_and_drafts(
    ctx: tabs.GuiContext, state: Any, tmp_path: Path
) -> None:
    state.registry.create_virtual_model(id="v/p", base_model_id=BASE, name=None, adapters=[])
    state.registry.save_settings(OTHER, ModelSettings(draft_model_id=BASE))
    path = tmp_path / "models" / f"{BASE}.gguf"
    async with panel(ctx, lambda c: page(c, BASE)) as user:
        await user.should_see("Delete…", retries=50)
        user.find("Delete…").click()
        await user.should_see("a rescan does not bring them back: v/p", retries=50)
        only(user, content="also delete the GGUF files from disk").set_value(True)
        delete = [e for e in user.find(kind=ui.button).elements if e.text == "Delete"]
        _press(user, delete[0])
        await user.should_see("is the draft model of", retries=50)
        assert path.exists() and state.registry.get(BASE) is not None

        only(user, content=f"delete the files even though {OTHER}").set_value(True)
        _press(user, delete[0])
        await user.should_see(f"{BASE} removed", retries=50)
    assert not path.exists()


async def test_the_delete_dialog_sees_a_copy_on_its_own_server(
    ctx: tabs.GuiContext, state: Any
) -> None:
    """The dialog asked only whether the base's own id was loaded."""
    state.registry.create_virtual_model(
        id="v/own", base_model_id=BASE, name=None, adapters=[], settings=ModelSettings(ctx_size=512)
    )
    state.supervisor.instances = [
        SimpleNamespace(model_id="v/own", state="ready", active_requests=0, plan=None, port=1)
    ]
    async with panel(ctx, lambda c: page(c, BASE)) as user:
        await user.should_see("Delete…", retries=50)
        user.find("Delete…").click()
        await user.should_see("is loaded (serving as 'v/own')", retries=50)


def _press(user: Any, element: Any) -> None:
    from nicegui.testing.user_interaction import UserInteraction

    UserInteraction(user=user, elements={element}, target=None).click()

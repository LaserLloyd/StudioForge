"""The panel cards of D102 actually build and show their data (NiceGUI simulation)."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest

from studioforge.gui import tabs
from studioforge.gui.tabs import advanced, users_keys
from tests.unit.native_stub import StubChild, build_app, instance, record
from tests.unit.test_panel_interactions import all_text, panel

pytestmark = pytest.mark.usefixtures("restore_logging")

CHAT = "vendor/chat-Q4_K_M"


@pytest.fixture()
def app(tmp_path: Path) -> Any:
    # Not installed: it patches httpx.AsyncClient, which the page simulation uses.
    return build_app(tmp_path, [record(CHAT)], [instance(CHAT)], StubChild())


def ctx_of(app: Any) -> tabs.GuiContext:
    return tabs.GuiContext(config=app.state.config, api_state=app.state)


async def shows(user: Any, needle: str) -> None:
    for _ in range(100):
        if needle in all_text(user):
            return
        await asyncio.sleep(0.05)
    raise AssertionError(f"{needle!r} never appeared:\n{all_text(user)[-2000:]}")


async def test_accounts_and_keys_shows_the_usage_table(app: Any) -> None:
    app.state.usage.add(
        "key:abc", "laptop", CHAT, prompt=1234, completion=5, error=False, unknown=False
    )
    async with panel(ctx_of(app), users_keys.render) as user:
        await user.should_see("Usage by key")
        await shows(user, "laptop")
        await shows(user, "1 requests, 0 errors, 1,234 prompt and 5 completion tokens")


async def test_the_config_page_offers_backup_and_restore(app: Any) -> None:
    async with panel(ctx_of(app), advanced.config_page) as user:
        await user.should_see("Backup and restore")
        await user.should_see("Download a backup")
        await user.should_see("Restore these changes")
        assert "could not be shown" not in all_text(user)


async def test_the_webhook_address_has_a_field_of_its_own(app: Any) -> None:
    """As a secret it is left out of the generated settings, and had no control at all."""
    from nicegui import ui

    from studioforge.gui.tabs import setup

    url = "http://127.0.0.1:8099/hook/very-private-part"
    async with panel(ctx_of(app), setup._webhook_card) as user:
        await user.should_see("notices stay on the Status page")
        field = next(iter(user.find(kind=ui.input).elements))
        save = next(b for b in user.find(kind=ui.button).elements if "save" in b.text.lower())
        field.value = "http://evil.example/x"
        user.find(kind=ui.button, content=save.text).click()
        for _ in range(100):
            if any("evil.example" in text for text in user.notify.messages):
                break
            await asyncio.sleep(0.05)
        assert "nothing was saved" in " ".join(user.notify.messages)
        assert app.state.config.notices.webhook_url is None
        field.value = url
        user.find(kind=ui.button, content=save.text).click()
        for _ in range(100):
            if app.state.config.notices.webhook_url:
                break
            await asyncio.sleep(0.05)
        assert app.state.config.notices.webhook_url == url
        await shows(user, "currently")
        assert "very-private-part" not in all_text(user)

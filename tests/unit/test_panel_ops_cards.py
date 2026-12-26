"""The panel cards of D102 actually build and show their data (NiceGUI simulation)."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest

from studioforge.gui import tabs
from studioforge.gui.tabs import users_keys
from tests.unit.native_stub import StubChild, build_app, instance, record
from tests.unit.panel_driver import Settings, press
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
        await user.should_see("Usage")
        await shows(user, "laptop")
        await shows(user, "1 requests, 0 errors, 1,234 prompt and 5 completion tokens")


async def test_about_and_updates_offers_backup_and_restore(app: Any) -> None:
    async with panel(ctx_of(app), Settings("about").builder) as user:
        await user.should_see("Backup and restore")
        await user.should_see("Download a backup")
        await user.should_see("Restore these changes")
        assert "could not be shown" not in all_text(user)


async def test_the_webhook_address_has_a_field_of_its_own(app: Any) -> None:
    """As a secret it is left out of the generated settings, and had no control at all."""
    url = "http://127.0.0.1:8099/hook/very-private-part"
    key = "notices.webhook_url"
    settings = Settings("notices")
    async with panel(ctx_of(app), settings.builder) as user:
        await user.should_see("Notices stay on the Status page")
        settings.type(key, "http://evil.example/x")
        press(user, "Save")
        for _ in range(100):
            if settings.field(key).error:
                break
            await asyncio.sleep(0.05)
        assert "may not send there" in settings.field(key).error
        assert "Nothing was saved" in settings.bar_text
        assert app.state.config.notices.webhook_url is None
        settings.type(key, url)
        press(user, "Save")
        for _ in range(100):
            if app.state.config.notices.webhook_url:
                break
            await asyncio.sleep(0.05)
        assert app.state.config.notices.webhook_url == url
        await shows(user, "Set: ")
        assert not settings.bar_shown and settings.field(key).raw == ""
        assert "very-private-part" not in all_text(user)

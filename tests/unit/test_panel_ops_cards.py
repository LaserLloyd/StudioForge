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

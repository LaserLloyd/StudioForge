"""``server.min_password_length``: one configured minimum for every new password.

Covers the setting itself (default, range, refused at load and on every write
path), each place a password is set (the account store, the API, the CLI, the
``RESET_LOGIN`` file, the CLI and panel setup wizards, the panel's Accounts &
keys page), the guard that keeps it off the network (``PATCH /api/config`` from
this machine with an admin credential only; the panel's viewer; never the MCP
tools or the watchdog), the doctor warning, and what it never touches: existing
passwords and the 16-character API key minimum.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
import yaml
from fastapi.testclient import TestClient
from pydantic import ValidationError
from typer.testing import CliRunner

import studioforge.__main__ as entry
from studioforge.__main__ import app as cli
from studioforge.api.app import build_state, create_app
from studioforge.api.auth import GUARD
from studioforge.auditlog import AuditLog
from studioforge.config import (
    MIN_API_KEY_LENGTH,
    Config,
    apply_overrides,
    check_config_file,
)
from studioforge.core.accounts import MIN_PASSWORD_LENGTH, AccountStore
from studioforge.core.doctor import run_doctor
from studioforge.db import Database
from studioforge.errors import AuthError, BadRequestError, ConfigError, StudioForgeError
from studioforge.gui import tabs
from studioforge.gui.tabs import users_keys
from studioforge.gui.tabs.setup_wizard_page import PanelServices, drive_step
from studioforge.login_reset import SENTINEL_NAME, apply_sentinel
from studioforge.mcp.management import build_management_mcp
from studioforge.setup_wizard import LiveServices, SetupWizard, WizardOptions
from tests.unit.test_gui import _FakeState
from tests.unit.test_mcp import call as mcp_call
from tests.unit.test_mcp import state  # noqa: F401 - pytest fixture
from tests.unit.test_setup_wizard import FakeServices, ScriptedPrompter
from tests.unit.test_watchdog import Harness, build_mcp
from tests.unit.test_watchdog import call as wd_call

pytestmark = pytest.mark.usefixtures("restore_logging")

KEY = "server.min_password_length"
LOOPBACK = ("127.0.0.1", 50000)
REMOTE = ("192.168.1.50", 50000)
PIN = "12345678"  # scrub-ok: fixture
LONG = "a-long-enough-password"


@pytest.fixture(autouse=True)
def _fresh_guard() -> Iterator[None]:
    GUARD.reset()
    yield
    GUARD.reset()


def make_config(tmp_path: Path, **server: Any) -> Config:
    config = Config(
        data_dir=tmp_path / "data",
        models={"dir": tmp_path / "models"},
        server={"port": 11234, **server},
        gui={"enabled": False, "port": 18080},
        watchdog={"enabled": False, "port": 11235},
        mcp={"pin": PIN},
        logging={"level": "ERROR"},
    )
    config.ensure_dirs()
    return config


def make_store(tmp_path: Path, minimum: int | None = None) -> AccountStore:
    db = Database(tmp_path / "registry.sqlite3")
    db.migrate()
    if minimum is None:
        return AccountStore(db, tmp_path)
    return AccountStore(db, tmp_path, min_password_length=minimum)


def make_app(tmp_path: Path, **server: Any) -> Any:
    config = make_config(tmp_path, **server)
    return create_app(config, state=build_state(config), start_background=False)


# ---------------------------------------------------------------------------
# The setting
# ---------------------------------------------------------------------------


def test_the_default_is_ten_and_the_range_is_four_to_one_hundred_twenty_eight(
    tmp_path: Path,
) -> None:
    assert Config().server.min_password_length == 10 == MIN_PASSWORD_LENGTH
    assert make_config(tmp_path, min_password_length=4).server.min_password_length == 4
    assert make_config(tmp_path, min_password_length=128).server.min_password_length == 128
    for bad in (3, 129, 0, -1):
        with pytest.raises(ValidationError, match="min_password_length"):
            make_config(tmp_path, min_password_length=bad)


def test_an_out_of_range_value_in_config_yaml_is_refused_at_load(tmp_path: Path) -> None:
    path = tmp_path / "config.yaml"
    path.write_text("server:\n  min_password_length: 3\n", encoding="utf-8")
    check = check_config_file(path)
    assert [key for key, _reason in check.problems] == [KEY]


def test_an_out_of_range_value_is_refused_on_a_write_even_for_a_local_admin(
    tmp_path: Path,
) -> None:
    config = make_config(tmp_path)
    for bad in (3, 129):
        with pytest.raises(ConfigError, match="min_password_length"):
            apply_overrides(config, {KEY: bad}, local_admin=True)
    assert apply_overrides(config, {KEY: 4}, local_admin=True).server.min_password_length == 4


def test_the_api_key_minimum_is_not_the_password_minimum(tmp_path: Path) -> None:
    config = make_config(tmp_path, min_password_length=4)
    assert config.server.min_password_length == 4
    with pytest.raises(ConfigError, match=str(MIN_API_KEY_LENGTH)):
        apply_overrides(config, {"server.api_key": "short-key-123"})


# ---------------------------------------------------------------------------
# The account store
# ---------------------------------------------------------------------------


def test_the_store_enforces_the_configured_minimum(tmp_path: Path) -> None:
    store = make_store(tmp_path, 4)
    assert store.min_password_length == 4
    with pytest.raises(BadRequestError, match="at least 4 characters"):
        store.create_account("alice", "abc")
    store.create_account("alice", "abcd")
    assert store.verify_password("alice", "abcd") is not None
    with pytest.raises(BadRequestError, match="at least 4 characters"):
        store.set_password("alice", "xyz")
    store.set_password("alice", "wxyz")
    with pytest.raises(BadRequestError, match="at least 4 characters"):
        store.reset_login("alice", "abc")


def test_a_callable_minimum_is_read_on_every_check(tmp_path: Path) -> None:
    current = {"n": 4}
    db = Database(tmp_path / "registry.sqlite3")
    db.migrate()
    store = AccountStore(db, tmp_path, min_password_length=lambda: current["n"])
    store.create_account("alice", "abcd")
    current["n"] = 12
    with pytest.raises(BadRequestError, match="at least 12 characters"):
        store.create_account("bob", "abcdefghijk")


def test_existing_passwords_are_not_re_checked(tmp_path: Path) -> None:
    short = make_store(tmp_path, 4)
    short.create_account("alice", "abcd")
    strict = make_store(tmp_path)  # the default, 10
    assert strict.verify_password("alice", "abcd") is not None
    with pytest.raises(BadRequestError, match="at least 10 characters"):
        strict.set_password("alice", "abcdefghi")


# ---------------------------------------------------------------------------
# The API
# ---------------------------------------------------------------------------


def test_the_users_api_follows_the_setting_and_a_saved_change_applies_live(
    tmp_path: Path,
) -> None:
    app = make_app(tmp_path, min_password_length=4)
    with TestClient(app, client=LOOPBACK) as client:
        short = client.post("/api/users", json={"username": "x", "password": "abc"})
        assert short.status_code == 400 and "at least 4 characters" in short.text
        ok = client.post("/api/users", json={"username": "alice", "password": "abcd"})
        assert ok.status_code == 200, ok.text
        _record, token = app.state.accounts.create_key("admin", "admin")
        bearer = {"Authorization": f"Bearer {token}"}
        raised = client.patch("/api/config", json={KEY: 6}, headers=bearer)
        assert raised.status_code == 200, raised.text
        refused = client.post(
            "/api/users", json={"username": "bob", "password": "abcde"}, headers=bearer
        )
        assert refused.status_code == 400 and "at least 6 characters" in refused.text
        bad = client.patch("/api/config", json={KEY: 3}, headers=bearer)
        assert bad.status_code == 400 and bad.json()["error"]["code"] == "invalid_config"
    assert app.state.config.server.min_password_length == 6


# ---------------------------------------------------------------------------
# The remote-write guard
# ---------------------------------------------------------------------------


def _on_disk(app: Any) -> Any:
    path = app.state.config.config_path
    if not path or not path.exists():
        return None
    return (
        (yaml.safe_load(path.read_text("utf-8")) or {}).get("server", {}).get("min_password_length")
    )


def test_patch_without_an_admin_credential_is_refused_even_from_loopback(tmp_path: Path) -> None:
    app = make_app(tmp_path)
    with TestClient(app, client=LOOPBACK) as client:
        refused = client.patch("/api/config", json={KEY: 4})
        assert refused.status_code == 403
        assert refused.json()["error"]["code"] == "local_only_setting"
        # The section form is held to the same rule.
        section = client.get("/api/config").json()["config"]["server"]
        whole = client.patch("/api/config", json={"server": {**section, "min_password_length": 4}})
        assert whole.status_code == 403
        assert whole.json()["error"]["code"] == "local_only_setting"
        # Other settings still save the way they did, and an unchanged value is no change.
        assert client.patch("/api/config", json={"models.default_ctx": 4096}).status_code == 200
        assert client.patch("/api/config", json={KEY: 10}).status_code == 200
    assert app.state.config.server.min_password_length == 10
    assert _on_disk(app) in (None, 10)


def test_patch_with_an_admin_key_from_loopback_is_accepted(tmp_path: Path) -> None:
    app = make_app(tmp_path)
    _record, token = app.state.accounts.create_key("admin", "admin")
    with TestClient(app, client=LOOPBACK) as client:
        ok = client.patch(
            "/api/config", json={KEY: 4}, headers={"Authorization": f"Bearer {token}"}
        )
        assert ok.status_code == 200, ok.text
    assert app.state.config.server.min_password_length == 4
    assert _on_disk(app) == 4


def test_patch_from_the_network_is_refused_with_an_admin_key_or_the_pin(tmp_path: Path) -> None:
    app = make_app(tmp_path)
    with TestClient(app, client=REMOTE) as client:
        # Open install: the PIN passes the D32 gate for other settings, not this one.
        pinned = client.patch("/api/config", json={KEY: 4}, headers={"X-MCP-Pin": PIN})
        assert pinned.status_code == 403
        assert pinned.json()["error"]["code"] == "local_only_setting"
        _record, token = app.state.accounts.create_key("admin", "admin")
        keyed = client.patch(
            "/api/config", json={KEY: 4}, headers={"Authorization": f"Bearer {token}"}
        )
        assert keyed.status_code == 403
        assert keyed.json()["error"]["code"] == "local_only_setting"
    assert app.state.config.server.min_password_length == 10


async def test_the_mcp_set_config_tool_never_changes_it(state: Any) -> None:  # noqa: F811
    server = build_management_mcp(state)
    payload = await mcp_call(server, "set_config", updates={KEY: 4})
    assert payload["ok"] is False
    assert payload["error"]["code"] == "local_only_setting"
    assert state.config.server.min_password_length == 10


@pytest.fixture
def harness(tmp_path: Path) -> Iterator[Harness]:
    instance = Harness(tmp_path)
    try:
        yield instance
    finally:
        instance.cleanup()


async def test_the_watchdog_never_changes_it_even_in_recovery(harness: Harness) -> None:
    server = build_mcp(harness.watchdog())
    before = harness.read_config_from_disk()
    result = await wd_call(server, "set_config", updates={KEY: 4})
    assert result["ok"] is False and "only from this machine" in result["error"]["message"]
    assert harness.read_config_from_disk() == before

    # A config that no longer validates takes the raw-merge recovery path.
    broken = dict(before)
    broken["server"] = {**broken["server"], "port": 0}
    harness.config_path.write_text(yaml.safe_dump(broken), encoding="utf-8")
    result = await wd_call(
        server, "set_config", updates={"server.port": harness.server_port, KEY: 4}
    )
    assert result["ok"] is False and "only from this machine" in result["error"]["message"]
    assert harness.read_config_from_disk() == broken


def test_apply_overrides_refuses_by_default(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    with pytest.raises(AuthError) as info:
        apply_overrides(config, {KEY: 4})
    assert info.value.code == "local_only_setting"


# ---------------------------------------------------------------------------
# The panel
# ---------------------------------------------------------------------------


@pytest.fixture
def panel(tmp_path: Path) -> tuple[tabs.GuiContext, AccountStore]:
    config = Config(data_dir=tmp_path / "data")
    config.models.dir = tmp_path / "models"
    config.models.dir.mkdir(parents=True, exist_ok=True)
    config.ensure_dirs()
    store = make_store(tmp_path, 4)
    fake = _FakeState(config)
    fake.accounts = store  # type: ignore[attr-defined]
    fake.audit = AuditLog(config.logs_dir)  # type: ignore[attr-defined]
    return tabs.GuiContext(config=config, api_state=fake), store


async def test_the_panel_accounts_page_follows_the_store(
    panel: tuple[tabs.GuiContext, AccountStore],
) -> None:
    ctx, store = panel
    with pytest.raises(BadRequestError, match="at least 4 characters"):
        await users_keys.create_account(ctx, "alice", "abc", "abc")
    await users_keys.create_account(ctx, "alice", "abcd", "abcd")
    with pytest.raises(BadRequestError, match="at least 4 characters"):
        await users_keys.change_password(ctx, "alice", "xyz", "xyz")
    await users_keys.change_password(ctx, "alice", "wxyz", "wxyz")
    assert store.verify_password("alice", "wxyz") is not None


async def test_the_panel_setting_needs_a_signed_in_viewer_on_this_machine(
    panel: tuple[tabs.GuiContext, AccountStore], monkeypatch: pytest.MonkeyPatch
) -> None:
    ctx, store = panel
    # No sign-in (an open install, or a direct call): refused.
    with pytest.raises(StudioForgeError) as info:
        await tabs.apply_config_updates(ctx, {KEY: 6})
    assert info.value.code == "local_only_setting"
    # Signed in, but from another machine: refused.
    store.create_key("admin", "admin")
    monkeypatch.setattr(tabs, "viewer_actor", lambda: "owner:alice")
    monkeypatch.setattr(tabs, "viewer_host", lambda: "192.168.1.50")
    with pytest.raises(StudioForgeError) as info:
        await tabs.apply_config_updates(ctx, {KEY: 6})
    assert info.value.code == "local_only_setting"
    assert ctx.config.server.min_password_length == 10
    # Signed in on this machine: accepted, and other settings never asked.
    monkeypatch.setattr(tabs, "viewer_host", lambda: "127.0.0.1")
    await tabs.apply_config_updates(ctx, {KEY: 6})
    assert ctx.config.server.min_password_length == 6


def test_the_panel_wizard_creates_the_owner_with_the_configured_minimum(
    panel: tuple[tabs.GuiContext, AccountStore],
) -> None:
    ctx, store = panel
    svc = PanelServices(ctx)
    assert svc.password_minimum() == 4
    wizard = SetupWizard(svc, WizardOptions(interactive=False, username="bob", password="abc"))
    failed = drive_step(wizard, "account")
    assert failed.status == "failed" and "at least 4 characters" in failed.detail
    wizard = SetupWizard(svc, WizardOptions(interactive=False, username="bob", password="abcd"))
    assert drive_step(wizard, "account").status == "done"
    assert store.verify_password("bob", "abcd") is not None


# ---------------------------------------------------------------------------
# The CLI: users, the setup wizard, RESET_LOGIN
# ---------------------------------------------------------------------------

runner = CliRunner()


@pytest.fixture
def cfg(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("SF_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("SF_GPU_PROBE", "null")
    config = make_config(tmp_path, min_password_length=4)
    return config.save(tmp_path / "data" / "config.yaml")


def run(cfg: Path, *args: str, input: str | None = None) -> Any:  # noqa: A002
    return runner.invoke(cli, [*args, "--config", str(cfg)], input=input)


def test_cli_users_follow_the_configured_minimum(cfg: Path) -> None:
    short = run(cfg, "users", "add", "alice", "--password-stdin", input="abc\n")
    assert short.exit_code == 1 and "at least 4 characters" in short.stderr
    made = run(cfg, "users", "add", "alice", "--password-stdin", input="abcd\n")
    assert made.exit_code == 0, made.output
    again = run(cfg, "users", "passwd", "alice", "--password-stdin", input="xyz\n")
    assert again.exit_code == 1 and "at least 4 characters" in again.stderr
    assert run(cfg, "users", "passwd", "alice", "--password-stdin", input="wxyz\n").exit_code == 0


def test_cli_prompts_name_the_configured_minimum(cfg: Path) -> None:
    prompted = run(cfg, "users", "create", "bob", input="abcd\nabcd\n")
    assert prompted.exit_code == 0, prompted.output
    assert "Password (4+ characters)" in prompted.output


def test_the_cli_wizard_asks_with_the_configured_minimum(tmp_path: Path) -> None:
    prompter = ScriptedPrompter(["owner", "abcd"])
    services = FakeServices(password_minimum=lambda: 4)
    wizard = SetupWizard(services, WizardOptions(interactive=True), prompter=prompter)
    assert wizard.step_account().status == "done"
    assert "Owner password (4+ characters)" in prompter.asked


def test_the_cli_wizard_live_services_use_the_config(tmp_path: Path) -> None:
    live = LiveServices(make_config(tmp_path, min_password_length=4))
    assert live.password_minimum() == 4
    with pytest.raises(BadRequestError, match="at least 4 characters"):
        live.create_owner("owner", "abc")
    live.create_owner("owner", "abcd")
    assert live.has_owner()


def test_reset_login_follows_the_store(tmp_path: Path) -> None:
    store = make_store(tmp_path, 4)
    store.create_account("alice", LONG)
    (tmp_path / SENTINEL_NAME).write_text("alice:abc", encoding="utf-8")
    rejected = apply_sentinel(tmp_path, store)
    assert rejected is not None and not rejected.applied
    assert "at least 4 characters" in (rejected.error or "")
    (tmp_path / SENTINEL_NAME).write_text("alice:abcd", encoding="utf-8")
    applied = apply_sentinel(tmp_path, store)
    assert applied is not None and applied.applied
    assert store.verify_password("alice", "abcd") is not None


def test_reset_login_at_start_reads_the_config(tmp_path: Path) -> None:
    config = make_config(tmp_path, min_password_length=4)
    (config.data_dir / SENTINEL_NAME).write_text("alice:abcd", encoding="utf-8")
    entry._apply_login_reset(config)
    db = Database(config.db_path)
    try:
        assert AccountStore(db, config.data_dir).verify_password("alice", "abcd") is not None
    finally:
        db.close()


# ---------------------------------------------------------------------------
# The doctor
# ---------------------------------------------------------------------------

_ONLY_AUTH = frozenset(
    {"connectivity", "ports", "gpu", "engine", "disk", "permissions", "certificate", "migrations"}
)


@pytest.mark.parametrize(("minimum", "warned"), [(4, True), (9, True), (10, False), (32, False)])
def test_the_doctor_warns_below_ten_only(tmp_path: Path, minimum: int, warned: bool) -> None:
    config = make_config(tmp_path, min_password_length=minimum)
    report = run_doctor(config, skip=_ONLY_AUTH)
    found = [f for f in report.findings if f.check_id == "auth.short_password_minimum"]
    assert bool(found) is warned
    if warned:
        assert found[0].severity == "warn"
        assert "trusted network" in found[0].message and found[0].fix

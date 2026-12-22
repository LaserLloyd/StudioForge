"""Regressions from the review of the live key handling, 2026-12-23 (D101).

Each test is one finding: it failed on the code that was live that night.
"""

from __future__ import annotations

import asyncio
import json
import os
import sqlite3
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient
from starlette.datastructures import Headers

from studioforge import authkeys
from studioforge.api.auth import GUARD
from studioforge.auditlog import DENIED_BURST, AuditLog
from studioforge.authkeys import SnapshotVerifier, mask_tokens, snapshot_path
from studioforge.core import accounts as accounts_module
from studioforge.core.accounts import AccountStore
from studioforge.credential_guard import FREE_ATTEMPTS, CredentialGuard, client_key
from studioforge.db import Database
from studioforge.errors import AuthError, BadRequestError
from studioforge.gui.app import COOKIE_NAME, authorize, session_token
from tests.unit.test_auth_scopes import LAN, LEGACY, LOOPBACK, PIN, bearer, make_app

DAY = 86400.0


@pytest.fixture(autouse=True)
def _fresh_guards() -> Iterator[None]:
    from studioforge.watchdog.server import _CREDENTIAL_GUARD

    GUARD.reset()
    _CREDENTIAL_GUARD.reset()
    yield
    GUARD.reset()
    _CREDENTIAL_GUARD.reset()


class Clock:
    def __init__(self) -> None:
        self.now = time.time()

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def clock() -> Clock:
    return Clock()


@pytest.fixture
def store(tmp_path: Path, clock: Clock) -> AccountStore:
    db = Database(tmp_path / "registry.sqlite3")
    db.migrate()
    return AccountStore(db, tmp_path, clock=clock)


# ---------------------------------------------------------------------------
# 1. Routes where a credential is optional are not a way to guess it
# ---------------------------------------------------------------------------


@pytest.fixture
def watchdog(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    from studioforge.watchdog.server import Watchdog, create_asgi_app

    main = make_app(tmp_path, server={"api_key": LEGACY})
    config = main.state.config
    monkeypatch.setenv("SF_DATA_DIR", str(config.data_dir))
    config.save()
    dog = Watchdog(config.data_dir / "config.yaml")

    async def health() -> dict[str, Any]:
        return {"status": "up", "ok": True, "config_path": "secret-layout"}

    monkeypatch.setattr(dog, "health", health)
    app, _server = create_asgi_app(dog)
    return SimpleNamespace(app=app, main=main, audit=AuditLog(config.logs_dir))


async def _health(watchdog: Any, **headers: str) -> dict[str, Any]:
    transport = httpx.ASGITransport(app=watchdog.app, client=LAN)
    async with httpx.AsyncClient(transport=transport, base_url="http://x") as client:
        reply = await client.get("/health", headers=headers)
    assert reply.status_code == 200, "liveness never depends on a credential"
    return dict(reply.json())


async def test_watchdog_health_is_not_an_oracle_for_the_pin_or_the_shared_key(
    watchdog: Any,
) -> None:
    assert "config_path" in await _health(watchdog, **{"X-MCP-Pin": PIN})
    for n in range(FREE_ATTEMPTS + 6):
        assert "config_path" not in await _health(watchdog, **{"X-MCP-Pin": f"{n:08d}"})
    # Locked out: the right answer looks like a wrong one, for both.
    assert "config_path" not in await _health(watchdog, **{"X-MCP-Pin": PIN})
    assert "config_path" not in await _health(watchdog, **bearer(LEGACY))
    # An issued key cannot be guessed and still works.
    token = watchdog.main.state.accounts.create_key("viewer", "read")[1]
    assert "config_path" in await _health(watchdog, **bearer(token))
    entries = [e for e in watchdog.audit.tail(50) if e["surface"] == "watchdog"]
    assert {e["detail"] for e in entries} == {"invalid_api_key"}
    assert {e["peer"] for e in entries} == {LAN[0]}


async def test_a_health_poller_with_one_stale_key_does_not_lock_its_address(
    watchdog: Any,
) -> None:
    for _ in range(20):
        await _health(watchdog, **bearer("an-old-shared-key-value"))
        await _health(watchdog)
    assert "config_path" in await _health(watchdog, **{"X-MCP-Pin": PIN})


def test_an_open_listing_is_not_an_oracle_for_the_pin(tmp_path: Path) -> None:
    client = TestClient(make_app(tmp_path), client=LAN)

    def redacted(**headers: str) -> Any:
        reply = client.get("/api/logs", headers=headers)
        return reply.json().get("redacted") if reply.status_code == 200 else reply.status_code

    assert redacted(**{"X-MCP-Pin": PIN}) is False
    answers = [redacted(**{"X-MCP-Pin": f"{n:08d}"}) for n in range(FREE_ATTEMPTS + 6)]
    assert False not in answers and answers[-1] == 429
    assert redacted(**{"X-MCP-Pin": PIN}) == 429


def test_a_made_up_key_on_a_server_that_needs_none_is_not_a_guess(tmp_path: Path) -> None:
    client = TestClient(make_app(tmp_path), client=LAN, headers=bearer("lm-studio"))
    for _ in range(12):
        assert client.get("/api/logs").json()["redacted"] is True
    assert GUARD.retry_after(LAN[0]) == 0


def test_the_panels_pages_are_not_an_oracle_for_the_shared_key(tmp_path: Path) -> None:
    app = make_app(tmp_path, server={"api_key": LEGACY})
    config, accounts, accepted = app.state.config, app.state.accounts, set[str]()

    def signed_in(**headers: str) -> str | None:
        return authorize(
            Headers(headers),
            config,
            accounts,
            lambda: "secret",
            client=LAN[0],
            accepted=accepted,
        )

    good = {"cookie": f"{COOKIE_NAME}={session_token(LEGACY)}"}
    stale = {"cookie": f"{COOKIE_NAME}={session_token('the key before this one')}"}
    for _ in range(30):  # one page load sends its cookie dozens of times
        assert signed_in(**stale) is None
    assert signed_in(**good) == "legacy"
    for n in range(FREE_ATTEMPTS + 6):
        assert signed_in(**bearer(f"guess number {n}")) is None
    assert GUARD.retry_after(LAN[0]) > 0
    assert signed_in(**bearer(LEGACY)) is None
    assert signed_in(**good) == "legacy", "whoever was signed in stays so"
    accepted.clear()
    assert signed_in(**good) is None
    admin = accounts.create_key("root", "admin")[1]
    assert signed_in(**bearer(admin)) is not None


# ---------------------------------------------------------------------------
# 2. The watchdog's key list
# ---------------------------------------------------------------------------


def _hold_open(monkeypatch: pytest.MonkeyPatch) -> dict[str, bool]:
    """Another process has the file: it can be neither replaced nor rewritten."""
    held = {"on": True}
    real_replace, real_write = Path.replace, authkeys.write_private

    def replace(self: Path, target: Any) -> Any:
        if held["on"] and Path(target).name == authkeys.SNAPSHOT_NAME:
            raise PermissionError("in use")
        return real_replace(self, target)

    def write(path: Path, data: Any, **kw: Any) -> None:
        if held["on"] and Path(path).name == authkeys.SNAPSHOT_NAME:
            raise PermissionError("in use")
        real_write(path, data, **kw)

    monkeypatch.setattr(Path, "replace", replace)
    monkeypatch.setattr(authkeys, "write_private", write)
    monkeypatch.setattr(authkeys.time, "sleep", lambda _s: None)
    return held


def test_a_revoke_the_watchdog_was_not_told_says_so_and_is_made_good(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = make_app(tmp_path)
    accounts = app.state.accounts
    admin = accounts.create_key("root", "admin")[1]
    record, token = accounts.create_key("leaked", "admin")
    verifier = SnapshotVerifier(app.state.config.data_dir)
    assert verifier.verify(token) is not None
    held = _hold_open(monkeypatch)
    reply = TestClient(app, client=LAN, headers=bearer(admin)).delete(f"/api/keys/{record.id}")
    body = reply.json()
    assert body["key"]["revoked"] is True and body["watchdog_updated"] is False
    assert "watchdog" in body["warning"]
    assert verifier.verify(token) is not None, "what the warning is about"
    assert accounts.repair_snapshot() is False
    held["on"] = False
    assert accounts.repair_snapshot() is True
    assert verifier.verify(token) is None


def test_a_file_that_cannot_be_replaced_is_rewritten_in_place(
    tmp_path: Path, store: AccountStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    _record, token = store.create_key("leaked", "admin")
    real = Path.replace

    def replace(self: Path, target: Any) -> Any:
        if Path(target).name == authkeys.SNAPSHOT_NAME:
            raise PermissionError("open for reading elsewhere")
        return real(self, target)

    monkeypatch.setattr(Path, "replace", replace)
    monkeypatch.setattr(authkeys.time, "sleep", lambda _s: None)
    store.revoke_key("leaked")
    assert store.snapshot_current and SnapshotVerifier(tmp_path).verify(token) is None
    assert list(tmp_path.glob("*.tmp")) == []


def test_two_writers_cannot_cross(
    tmp_path: Path, store: AccountStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The older list, read before a revocation, was written after it and brought the key back."""
    _record, token = store.create_key("leaked", "admin")
    other = AccountStore(Database(tmp_path / "registry.sqlite3"), tmp_path)  # the CLI
    real = authkeys.write_snapshot
    reading, go_on = threading.Event(), threading.Event()

    def slow(data_dir: Path, payload: dict[str, Any]) -> bool:
        if threading.current_thread().name == "slow":
            reading.set()
            go_on.wait(5)
        return real(data_dir, payload)

    monkeypatch.setattr(accounts_module, "write_snapshot", slow)
    writer = threading.Thread(target=store.sync_snapshot, name="slow")
    writer.start()
    assert reading.wait(5)  # it has read its list, with the key still in it
    revoke = threading.Thread(target=other.revoke_key, args=("leaked",))
    revoke.start()
    time.sleep(0.2)
    go_on.set()
    writer.join(10)
    revoke.join(10)
    assert SnapshotVerifier(tmp_path).verify(token) is None
    other.db.close()


def test_a_change_made_elsewhere_reaches_the_file(tmp_path: Path, store: AccountStore) -> None:
    _record, token = store.create_key("bench", "read")
    raw = sqlite3.connect(tmp_path / "registry.sqlite3")
    raw.execute("UPDATE api_keys SET revoked_at = 1 WHERE name = 'bench'")
    raw.commit()
    raw.close()
    assert SnapshotVerifier(tmp_path).verify(token) is not None
    assert store.repair_snapshot() is True
    assert SnapshotVerifier(tmp_path).verify(token) is None
    before = snapshot_path(tmp_path).stat().st_mtime_ns
    store.repair_snapshot()
    assert snapshot_path(tmp_path).stat().st_mtime_ns == before, "nothing to do, nothing written"


async def test_the_server_checks_the_file_by_itself_and_survives_a_bad_round(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from studioforge.api import app as app_module

    monkeypatch.setattr(app_module, "KEY_LIST_CHECK_S", 0.01)
    calls: list[int] = []

    def repair() -> bool:
        calls.append(1)
        if len(calls) == 1:
            raise sqlite3.OperationalError("locked")
        return True

    task = asyncio.create_task(app_module._keep_key_list(SimpleNamespace(repair_snapshot=repair)))
    for _ in range(200):
        if len(calls) > 2:
            break
        await asyncio.sleep(0.01)
    task.cancel()
    assert len(calls) > 2


# ---------------------------------------------------------------------------
# 3 and 6. A replaced secret stays replaced
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("again", [False, True])
def test_a_leaked_secret_that_is_also_the_shared_key_stops_working(
    tmp_path: Path, again: bool
) -> None:
    app = make_app(tmp_path)
    accounts, config = app.state.accounts, app.state.config
    record, leaked = accounts.create_key("leaked", "read")
    config.server.api_key = leaked
    client = TestClient(app, client=LAN, headers=bearer(leaked))
    assert client.get("/v1/models").status_code == 200
    accounts.rotate_key(record.id, overlap_hours=0)
    if again:  # the one remembered "previous" secret is another by now
        accounts.rotate_key(record.id, overlap_hours=0)
    accounts.adopt_legacy_key(leaked)  # what every start does
    reply = client.get("/v1/models")
    assert reply.status_code == 401 and reply.json()["error"]["code"] == "api_key_revoked"
    assert not any(k.name == "legacy" for k in accounts.list_keys())
    assert SnapshotVerifier(config.data_dir).legacy_revoked(leaked), "and on the watchdog"


def test_within_the_overlap_it_is_the_old_secret_of_its_key_not_an_admin(tmp_path: Path) -> None:
    from studioforge.gui.app import _legacy_still_valid

    app = make_app(tmp_path)
    accounts, config = app.state.accounts, app.state.config
    _record, old = accounts.create_key("bench", "read")
    config.server.api_key = old
    accounts.rotate_key("bench", overlap_hours=5)
    client = TestClient(app, client=LAN, headers=bearer(old))
    who = client.get("/api/whoami").json()
    assert who["scope"] == "read" and who["principal"]["replaced_by_rotation"] is True
    assert client.get("/api/keys").status_code == 403
    assert _legacy_still_valid(accounts, old) is False


def test_migration_022_remembers_what_was_rotated_before_it(tmp_path: Path) -> None:
    db = Database(tmp_path / "registry.sqlite3")
    db.migrate()
    store = AccountStore(db, tmp_path)
    _record, old = store.create_key("bench", "read")
    store.rotate_key("bench", overlap_hours=0)
    db.execute_write("DROP TABLE retired_key_hashes")
    db.execute_write("DELETE FROM schema_migrations WHERE version = 22")
    db.migrate()
    assert store.is_retired(authkeys.hash_token(old))


def test_renewing_a_lapsed_key_does_not_bring_its_old_secret_back(
    tmp_path: Path, store: AccountStore, clock: Clock
) -> None:
    _record, old = store.create_key("bench", "read", expires_in_days=1)
    _rotated, new = store.rotate_key("bench", overlap_hours=24 * 30)
    clock.now += 2 * DAY
    store.renew_key("bench", days=60)
    assert store.authenticate(new) is not None
    with pytest.raises(AuthError):
        store.authenticate(old)
    rows = json.loads(snapshot_path(tmp_path).read_text(encoding="utf-8"))["keys"]
    ends = [r["expires_at"] for r in rows if r["hash"] == authkeys.hash_token(old)]
    assert all(end < clock.now for end in ends), "nor on the watchdog"


def test_a_row_written_before_the_fix_is_ended_too(store: AccountStore, clock: Clock) -> None:
    record, old = store.create_key("bench", "read", expires_in_days=1)
    store.rotate_key("bench")
    store.db.execute_write(
        "UPDATE api_keys SET prev_expires_at = ? WHERE id = ?", (clock.now + 30 * DAY, record.id)
    )
    clock.now += 2 * DAY
    store.update_key("bench", expires_in_days=60)
    with pytest.raises(AuthError):
        store.authenticate(old)


def test_an_extension_before_the_end_leaves_the_overlap_alone(
    store: AccountStore, clock: Clock
) -> None:
    _record, old = store.create_key("bench", "read", expires_in_days=10)
    store.rotate_key("bench", overlap_hours=24)
    store.renew_key("bench", days=60)
    principal = store.authenticate(old)
    assert principal is not None and principal.valid_until == pytest.approx(clock.now + DAY)


# ---------------------------------------------------------------------------
# 4. A key pasted where an id belongs
# ---------------------------------------------------------------------------


def test_a_pasted_key_reaches_no_log_and_no_answer(tmp_path: Path) -> None:
    app = make_app(tmp_path)
    accounts = app.state.accounts
    admin = accounts.create_key("root", "admin")[1]
    _record, token = accounts.create_key("bench", "inference")
    client = TestClient(app, client=LAN, headers=bearer(admin))
    replies = [
        client.post(f"/api/keys/{token}/renew"),
        client.post(f"/api/keys/{token}/rotate"),
        client.patch(f"/api/keys/{token}", json={"name": "x"}),
        client.delete(f"/api/keys/{token}"),
        client.post("/api/keys", json={"name": token}),
        client.patch("/api/keys/bench", json={"name": token}),
    ]
    for reply in replies:
        assert reply.status_code == 400 and "secret, not its id" in reply.text
        assert token not in reply.text
    TestClient(app, client=LAN).post(f"/api/nothing/{token}")
    text = app.state.audit.path.read_text(encoding="utf-8")
    assert token not in text and token[5:20] not in text and "sf-i-***" in text
    assert accounts.find_key("bench") is not None


def test_text_is_masked_whole_or_cut_and_the_rest_is_left_alone(tmp_path: Path) -> None:
    from studioforge.logging import _scrub_text

    token = authkeys.generate_token("admin")
    assert mask_tokens(f"DELETE /api/keys/{token}/x") == "DELETE /api/keys/sf-a-***/x"
    assert mask_tokens(token[:20]) == "sf-a-***" and _scrub_text(token) == "sf-a-***"
    for plain in ("sf-i-abcd", "vendor/sf-model-7b", "key:3f9a1c2b4d5e", ""):
        assert mask_tokens(plain) == plain
    log = AuditLog(tmp_path)
    # Cut to 300 characters after masking, not before.
    log.record(actor=token, action="x" * 290 + token, target=token, detail=token)
    assert token[5:15] not in log.path.read_text(encoding="utf-8")


def test_the_command_lines_refuse_a_pasted_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from typer.testing import CliRunner

    from studioforge.__main__ import app as cli
    from tests.unit.test_auth_scopes import make_config

    monkeypatch.setenv("SF_DATA_DIR", str(tmp_path / "data"))
    config = make_config(tmp_path)
    config.ensure_dirs()
    path = str(config.save(tmp_path / "data" / "config.yaml"))
    token = authkeys.generate_token("read")
    for verb in ("revoke", "rotate", "renew"):
        done = CliRunner().invoke(cli, ["keys", verb, token, "--config", path])
        assert done.exit_code == 1 and "secret, not its id" in done.output, verb
        assert token not in done.output


# ---------------------------------------------------------------------------
# 5, 7. Proxies and buckets
# ---------------------------------------------------------------------------


async def test_a_notice_never_goes_through_a_proxy_from_the_environment(
    store: AccountStore, clock: Clock, monkeypatch: pytest.MonkeyPatch
) -> None:
    from studioforge.core import key_notices

    seen: dict[str, Any] = {}
    real = httpx.AsyncClient

    def client(**kw: Any) -> httpx.AsyncClient:
        seen.update(kw)
        return real(**kw)

    monkeypatch.setattr(key_notices.httpx, "AsyncClient", client)
    store.create_key("bench", "read", expires_in_days=5, notice_url="http://127.0.0.1:9/x")
    transport = httpx.MockTransport(lambda _r: httpx.Response(204))
    assert await key_notices.KeyNotices(store, transport=transport, clock=clock).check() == 1
    assert seen["trust_env"] is False


def test_private_ipv6_machines_are_apart_in_the_lockout() -> None:
    guard = CredentialGuard()
    for _ in range(FREE_ATTEMPTS + 2):
        guard.record_failure(client_key("fd7a:115c:a1e0::1"))
    assert guard.retry_after(client_key("fd7a:115c:a1e0::1")) > 0
    assert guard.retry_after(client_key("fd7a:115c:a1e0::2")) == 0


def test_the_audit_throttle_counts_as_the_lockout_does(tmp_path: Path) -> None:
    log = AuditLog(tmp_path)
    for n in range(DENIED_BURST * 3):
        log.record(actor="anonymous", action="x", result="denied", peer=f"2001:db8:1:2::{n:x}")
    entries = log.tail(1000)
    assert len(entries) == DENIED_BURST
    assert entries[1]["peer"] == "2001:db8:1:2::1", "the line has the address, not the bucket"


# ---------------------------------------------------------------------------
# 8, 9. Smaller ones
# ---------------------------------------------------------------------------


def test_the_panel_knows_the_shared_key_and_the_pin(tmp_path: Path) -> None:
    from studioforge.gui import tabs
    from studioforge.gui.tabs.users_keys import check_token

    app = make_app(tmp_path, server={"api_key": LEGACY})
    ctx = tabs.GuiContext(config=app.state.config, api_state=app.state)
    works, text = check_token(ctx, LEGACY)
    assert works and "server.api_key" in text and LEGACY not in text
    works, text = check_token(ctx, PIN)
    assert works and "pairing PIN" in text
    assert check_token(ctx, "nothing")[0] is False


def test_two_config_edits_at_once_both_survive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A secret saved in a worker thread wrote back the settings it had read before a PATCH."""
    from studioforge.config import Config

    app = make_app(tmp_path)
    client = TestClient(app, client=LOOPBACK)
    real = Config.save
    saving, go_on = threading.Event(), threading.Event()

    def slow(self: Config, path: Path | None = None) -> Path:
        if threading.current_thread().name == "secret":
            saving.set()
            go_on.wait(5)
        return real(self, path)

    monkeypatch.setattr(Config, "save", slow)
    worker = threading.Thread(
        target=app.state.held_secrets.set,
        args=("hf.token", "hf_synthetic_0123456789"),
        name="secret",
    )
    worker.start()
    assert saving.wait(5)
    threading.Timer(0.3, go_on.set).start()
    assert client.patch("/api/config", json={"models.default_ctx": 12345}).status_code == 200
    worker.join(10)
    config = app.state.config
    assert config.models.default_ctx == 12345 and config.hf.token == "hf_synthetic_0123456789"
    saved = config.config_path.read_text(encoding="utf-8")
    assert "12345" in saved and "hf_synthetic" in saved


def test_per_key_usage_in_metrics_is_for_an_admin(tmp_path: Path) -> None:
    app = make_app(tmp_path)
    admin = app.state.accounts.create_key("root", "admin")[1]
    reader = app.state.accounts.create_key("viewer", "read")[1]

    def scrape(token: str) -> str:
        return TestClient(app, client=LAN, headers=bearer(token)).get("/metrics").text

    assert "studioforge_key_requests_total" in scrape(admin)
    plain = scrape(reader)
    assert "studioforge_key_" not in plain and "studioforge_api_keys_active" in plain


def test_the_lock_file_does_not_stop_a_writer_for_good(
    tmp_path: Path, store: AccountStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    from studioforge.core.instance_lock import _lock_fd, _unlock_fd

    monkeypatch.setattr(accounts_module, "SNAPSHOT_LOCK_WAIT_S", 0.1)
    store.create_key("one", "read")
    descriptor = os.open(tmp_path / accounts_module.SNAPSHOT_LOCK_FILE, os.O_RDWR)
    try:
        _lock_fd(descriptor)
        _record, token = store.create_key("two", "read")
        assert SnapshotVerifier(tmp_path).verify(token) is not None
        _unlock_fd(descriptor)
    finally:
        os.close(descriptor)


def test_a_refused_id_names_the_field(store: AccountStore) -> None:
    with pytest.raises(BadRequestError) as refused:
        store.revoke_key(authkeys.generate_token("read"))
    assert refused.value.param == "key_id"
    assert json.dumps(refused.value.to_payload()).count("sf-") == 0

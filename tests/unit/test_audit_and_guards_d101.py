"""The audit log's gaps and the open-install guards closed in D101.

Each of these was reproduced against the code before it was fixed: a page whose name
was re-pointed at 127.0.0.1 could read ``GET /api/audit`` and stop the server; a web
page could make an open install load a model; a client with no credential could write
audit lines without limit; and after the first rotation the audit view never showed a
new entry again.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from studioforge import auditlog
from studioforge.api.auth import GUARD
from studioforge.auditlog import AuditFilter, AuditLog, parse_when
from studioforge.credential_guard import FREE_ATTEMPTS, CredentialGuard, client_key
from studioforge.logfiles import rotate
from tests.unit.test_auth_scopes import LAN, LEGACY, LOOPBACK, PIN, bearer, make_app

EVIL = "https://evil.test"


@pytest.fixture(autouse=True)
def _fresh_guard() -> Iterator[None]:
    GUARD.reset()
    yield
    GUARD.reset()


# ---------------------------------------------------------------------------
# The file
# ---------------------------------------------------------------------------


def _write(log: AuditLog, *actions: str, **fields: Any) -> None:
    for action in actions:
        log.record(actor="key:abc", action=action, **fields)


def test_reading_back_starts_with_the_live_file_after_a_rotation(tmp_path: Path) -> None:
    log = AuditLog(tmp_path)
    _write(log, "old.1", "old.2", "old.3")
    rotate(log.path, backup_count=5)
    _write(log, "new.1")
    assert [e["action"] for e in log.tail(1)] == ["new.1"]
    assert [e["action"] for e in log.tail(3)] == ["old.2", "old.3", "new.1"]
    assert [e["action"] for e in log.search(AuditFilter(action="."), 2)] == ["old.3", "new.1"]


def test_the_filters(tmp_path: Path) -> None:
    log = AuditLog(tmp_path)
    log.record(actor="owner:pat", action="panel.key.create", target="bench", surface="panel")
    log.record(actor="anonymous", action="api.PATCH /api/config", result="denied", peer="10.0.0.9")
    log.path.open("a", encoding="utf-8").write('{"torn": \n[1, 2]\n')

    def found(**where: Any) -> list[str]:
        return [e["actor"] for e in log.search(AuditFilter(**where), 10)]

    assert found(actor="owner:") == ["owner:pat"]
    assert found(result="DENIED") == ["anonymous"]
    assert found(peer="10.0.0.9") == ["anonymous"] and found(peer="10.0.0") == []
    assert found(surface="panel", text="BENCH") == ["owner:pat"]
    assert found(action="/api/config") == ["anonymous"]
    assert found(since=parse_when("1h")) == ["owner:pat", "anonymous"]
    assert found(until=parse_when("1h")) == []


def test_the_times_a_person_types() -> None:
    now = datetime(2026, 12, 10, 12, 0, tzinfo=UTC)
    assert parse_when("24h", now=now) == "2026-12-09T12:00:00.000Z"
    assert parse_when("2026-12-01") == "2026-12-01T00:00:00.000Z"
    assert parse_when("2026-12-01T09:30+09:00") == "2026-12-01T00:30:00.000Z"
    assert parse_when("") is None
    for wrong in ("soon", "h", "99999999999w"):
        with pytest.raises(ValueError):
            parse_when(wrong)


def test_refusals_from_one_address_cannot_flush_the_log(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = [1000.0]
    monkeypatch.setattr(auditlog.time, "monotonic", lambda: clock[0])
    log = AuditLog(tmp_path)
    for _ in range(500):
        log.record(actor="anonymous", action="x", result="denied", peer="10.0.0.9")
    assert len(log.tail(1000)) == auditlog.DENIED_BURST
    # Nobody else is held back, and a change that happened is always written.
    log.record(actor="anonymous", action="y", result="denied", peer="10.0.0.10")
    log.record(actor="key:abc", action="z", result="ok", peer="10.0.0.9")
    assert [e["action"] for e in log.tail(2)] == ["y", "z"]
    clock[0] += auditlog.DENIED_REFILL_S
    log.record(actor="anonymous", action="x", result="denied", peer="10.0.0.9")
    assert log.tail(1)[0]["suppressed"] == 500 - auditlog.DENIED_BURST


def test_a_caller_chosen_name_or_path_is_cut_short(tmp_path: Path) -> None:
    log = AuditLog(tmp_path)
    log.record(actor="owner:" + "a" * 9000, action="api.GET /" + "b" * 9000)
    assert log.path.stat().st_size < 1200


# ---------------------------------------------------------------------------
# What is recorded over HTTP
# ---------------------------------------------------------------------------


def test_refused_credentials_are_recorded_on_reads_too_and_missing_ones_are_not(
    tmp_path: Path,
) -> None:
    app = make_app(tmp_path)
    accounts = app.state.accounts
    record, reader = accounts.create_key("viewer", "read")
    _gone, revoked = accounts.create_key("gone", "read")
    accounts.revoke_key("gone")

    def get(path: str, headers: dict[str, str] | None = None) -> int:
        return TestClient(app, client=LAN, headers=headers or {}).get(path).status_code

    assert get("/v1/models") == 401
    assert app.state.audit.tail(10) == []
    assert get("/api/audit", bearer(reader)) == 403
    assert get("/v1/models", bearer("sf-a-" + "x" * 43)) == 401  # scrub-ok: synthetic
    assert get("/v1/models", bearer(revoked)) == 401
    denied, wrong, dead = app.state.audit.tail(10)
    assert denied["actor"] == f"key:{record.id}" and denied["detail"] == "permission_denied"
    assert (wrong["actor"], wrong["detail"]) == ("anonymous", "invalid_api_key")
    assert dead["detail"].startswith("api_key_revoked: ") and "'gone'" in dead["detail"]
    assert {e["peer"] for e in (denied, wrong, dead)} == {LAN[0]}
    assert "xxxx" not in json.dumps([denied, wrong, dead])


def test_a_change_that_crashes_half_way_is_recorded(tmp_path: Path) -> None:
    app = make_app(tmp_path)

    @app.post("/api/crash")
    async def crash() -> None:
        raise RuntimeError("boom")

    client = TestClient(app, client=LOOPBACK, raise_server_exceptions=False)
    assert client.post("/api/crash").status_code == 500
    [entry] = app.state.audit.tail(5)
    assert entry["result"] == "error" and entry["detail"] == "HTTP 500 RuntimeError"


def test_the_audit_route_filters_and_explains_a_bad_time(tmp_path: Path) -> None:
    app = make_app(tmp_path)
    client = TestClient(app, client=LOOPBACK)
    client.patch("/api/config", json={"gui.refresh_interval_s": 3})
    client.patch("/api/config", json={"no.such": 1})
    assert len(client.get("/api/audit").json()["entries"]) == 2
    failed = client.get("/api/audit", params={"result": "error", "since": "1h"}).json()["entries"]
    assert len(failed) == 1
    reply = client.get("/api/audit", params={"since": "whenever"})
    assert reply.status_code == 400 and "24h" in reply.json()["error"]["message"]


def test_a_password_is_not_quoted_back_in_a_validation_error(tmp_path: Path) -> None:
    client = TestClient(make_app(tmp_path), client=LOOPBACK)
    reply = client.post("/api/users", json={"password": "hunter2-hunter2"})
    assert reply.status_code == 400 and "username" in reply.text
    assert "hunter2" not in reply.text


async def test_an_mcp_call_that_raises_is_recorded_with_its_address(tmp_path: Path) -> None:
    from types import SimpleNamespace

    from studioforge.authkeys import LOCAL_ADMIN
    from studioforge.mcp_policy import PolicyExtension

    log = AuditLog(tmp_path)
    policy = PolicyExtension("gateway", lambda _headers: LOCAL_ADMIN, log)
    ctx = SimpleNamespace(
        request=SimpleNamespace(headers={}, client=SimpleNamespace(host="192.168.1.50"))
    )

    async def boom(_ctx: Any) -> None:
        raise RuntimeError("boom")

    call = SimpleNamespace(name="delete_model", arguments={"model_id": "m"})
    with pytest.raises(RuntimeError):
        await policy.intercept_tool_call(call, ctx, boom)  # type: ignore[arg-type]
    [entry] = log.tail(5)
    assert (entry["result"], entry["target"], entry["peer"]) == ("error", "m", "192.168.1.50")


def test_a_panel_change_is_recorded_and_so_is_a_refused_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from studioforge.errors import StudioForgeError
    from studioforge.gui import tabs

    app = make_app(tmp_path)
    ctx = tabs.GuiContext(config=app.state.config, api_state=app.state)
    tabs.require_local_admin(ctx, "delete", "vendor/model")
    monkeypatch.setattr(tabs, "viewer_host", lambda: "192.168.1.50")
    with pytest.raises(StudioForgeError):
        tabs.require_local_admin(ctx, "delete", "vendor/model")
    done, refused = app.state.audit.tail(5)
    assert (done["action"], done["target"], done["result"]) == (
        "panel.delete",
        "vendor/model",
        "started",
    )
    assert (refused["result"], refused["peer"]) == ("denied", "192.168.1.50")


# ---------------------------------------------------------------------------
# An install with no credentials, and the browser
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("path", ["/v1/chat/completions", "/completion", "/api/models/x/load"])
@pytest.mark.parametrize(
    ("headers", "allowed"),
    [
        ({"Origin": EVIL}, False),
        ({"Origin": "null"}, False),
        ({"Origin": "http://evil.test", "Host": "evil.test"}, False),
        ({}, True),
        ({"Origin": "http://127.0.0.1:3000"}, True),
        ({"Origin": "http://192.168.1.5:1234", "Host": "192.168.1.5:1234"}, True),
        ({"Origin": "chrome-extension://abcdef"}, True),
    ],
)
def test_a_foreign_page_cannot_run_models_on_an_open_install(
    tmp_path: Path, path: str, headers: dict[str, str], allowed: bool
) -> None:
    """``text/plain`` needs no preflight, so the browser sends it to any address."""
    client = TestClient(make_app(tmp_path), client=LOOPBACK)
    reply = client.post(
        path, content='{"model": "nope"}', headers={"Content-Type": "text/plain", **headers}
    )
    refused = reply.json()["error"]["code"] == "origin_not_allowed"
    assert refused is not allowed


def test_an_image_tag_cannot_run_the_deep_health_check(tmp_path: Path) -> None:
    client = TestClient(make_app(tmp_path), client=LOOPBACK)
    embedded = {"Sec-Fetch-Site": "cross-site"}
    assert client.get("/health?deep=true", headers=embedded).status_code == 403
    assert client.get("/health", headers=embedded).status_code == 200
    assert client.get("/health?deep=true").status_code == 200


@pytest.mark.parametrize("origins", [["https://app.test"], ["*"]])
def test_a_listed_origin_may_still_use_an_open_install(tmp_path: Path, origins: list[str]) -> None:
    client = TestClient(make_app(tmp_path, server={"cors_origins": origins}), client=LOOPBACK)
    reply = client.post(
        "/v1/chat/completions", json={"model": "nope"}, headers={"Origin": "https://app.test"}
    )
    assert reply.status_code == 404


def test_slots_hide_what_was_said_from_everyone_but_an_admin(tmp_path: Path) -> None:
    from studioforge.api import native_routes

    app = make_app(tmp_path)
    tokens = {s: app.state.accounts.create_key(s, s)[1] for s in ("read", "admin")}

    async def child(_request: Any, _path: str) -> tuple[httpx.Response, None, None]:
        row = {"id": 0, "n_ctx": 4096, "prompt": "private", "generated": "words"}
        return httpx.Response(200, json=[row]), None, None

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(native_routes, "_proxy_get", child)
        read, admin = (
            TestClient(app, client=LAN, headers=bearer(tokens[s])).get("/slots").json()
            for s in ("read", "admin")
        )
    assert read == [{"id": 0, "n_ctx": 4096}]
    assert admin[0]["prompt"] == "private"


# ---------------------------------------------------------------------------
# Lockouts
# ---------------------------------------------------------------------------


def test_an_admin_sees_who_is_locked_out_and_can_let_them_back(tmp_path: Path) -> None:
    app = make_app(tmp_path)
    admin = app.state.accounts.create_key("root", "admin")[1]
    reader = app.state.accounts.create_key("viewer", "read")[1]
    stale = TestClient(app, client=LAN, headers=bearer("sf-i-" + "z" * 43))  # scrub-ok: synthetic
    for _ in range(FREE_ATTEMPTS + 1):
        stale.get("/v1/models")
    assert stale.get("/v1/models").status_code == 429

    owner = TestClient(app, client=LOOPBACK, headers=bearer(admin))
    [row] = owner.get("/api/auth/lockouts").json()["lockouts"]
    assert row["address"] == LAN[0] and row["failures"] == FREE_ATTEMPTS + 1
    assert owner.delete(f"/api/auth/lockouts/{LAN[0]}").json()["cleared"] is True
    assert TestClient(app, client=LAN, headers=bearer(reader)).get("/v1/models").status_code == 200
    assert owner.get("/api/auth/lockouts").json() == {"lockouts": []}


def _lock(address: str) -> None:
    for _ in range(FREE_ATTEMPTS + 5):  # 16 s: longer than the test
        GUARD.record_failure(address)


def test_a_valid_key_works_from_a_locked_out_address_and_nothing_guessable_does(
    tmp_path: Path,
) -> None:
    """On 2026-11-15 one stale key on 127.0.0.1 stopped every other program of the machine."""
    app = make_app(tmp_path, server={"api_key": LEGACY})
    accounts = app.state.accounts
    good = accounts.create_key("bench", "inference")[1]
    revoked = accounts.create_key("gone", "admin")[1]
    accounts.revoke_key("gone")
    expired_record, expired = accounts.create_key("old", "admin", expires_in_days=1)
    app.state.db.execute_write(
        "UPDATE api_keys SET expires_at = 1 WHERE id = ?", (expired_record.id,)
    )

    def status(path: str = "/v1/models", **headers: str) -> int:
        return TestClient(app, client=LAN, headers=headers).get(path).status_code

    def auth(token: str) -> dict[str, str]:
        return {"Authorization": f"Bearer {token}"}

    assert status(**auth(good)) == status(**auth(LEGACY)) == 200
    _lock(LAN[0])
    assert status(**auth(good)) == 200
    assert status("/api/keys", **auth(good)) == 403, "let in, with no more than its scope"
    for token in (LEGACY, revoked, expired, PIN, "sf-i-" + "z" * 43):  # scrub-ok: synthetic
        assert status(**auth(token)) == 429, token[:5]
    assert status("/mcp", **{"X-MCP-Pin": PIN}) == 429
    assert GUARD.retry_after(LAN[0]) > 0


def test_a_config_key_that_looks_like_an_issued_one_stays_locked(tmp_path: Path) -> None:
    """``server.api_key`` is mirrored into the key table; its row must not open the door."""
    chosen = "sf-a-" + "a" * 43  # scrub-ok: synthetic
    app = make_app(tmp_path, server={"api_key": chosen})
    client = TestClient(app, client=LAN, headers=bearer(chosen))
    assert client.get("/v1/models").status_code == 200
    _lock(LAN[0])
    assert client.get("/v1/models").status_code == 429


def test_a_valid_key_neither_ends_a_lockout_nor_forgives_what_led_to_it(tmp_path: Path) -> None:
    """A PIN guesser sharing the address with an admin tool that polls must keep waiting."""
    app = make_app(tmp_path)
    admin = app.state.accounts.create_key("tray", "admin")[1]
    wrong = {"X-MCP-Pin": "00000000"}

    def mcp(headers: dict[str, str]) -> int:
        return TestClient(app, client=LAN, headers=headers).post("/mcp", json={}).status_code

    for _ in range(FREE_ATTEMPTS + 1):
        assert mcp(wrong) == 401  # failures count as they always did
    assert GUARD.retry_after(LAN[0]) > 0
    _lock(LAN[0])
    before = GUARD.locked()[0]["failures"]
    tray = TestClient(app, client=LAN, headers=bearer(admin))
    assert tray.get("/api/keys").status_code == 200
    assert mcp(wrong) == 429
    assert GUARD.locked()[0]["failures"] == before
    # Carrying a good key beside a guess does not get the guess compared.
    both = {**bearer(admin), "X-MCP-Pin": "00000000"}
    assert TestClient(app, client=LAN, headers=both).get("/api/keys").status_code == 200
    assert GUARD.locked()[0]["failures"] == before


def test_a_key_over_its_rate_limit_is_told_so_during_a_lockout(tmp_path: Path) -> None:
    app = make_app(tmp_path)
    token = app.state.accounts.create_key("slow", "read", rate_limit_rpm=1)[1]
    client = TestClient(app, client=LAN, headers=bearer(token))
    _lock(LAN[0])
    assert client.get("/v1/models").status_code == 200
    assert client.get("/v1/models").json()["error"]["code"] == "key_rate_limited"


def test_the_panel_takes_an_admin_key_from_a_locked_out_address_but_no_password(
    tmp_path: Path,
) -> None:
    from studioforge.gui.app import create_gui_app

    app = make_app(tmp_path)
    accounts = app.state.accounts
    admin = accounts.create_key("root", "admin")[1]
    accounts.create_account("pat", "correct horse battery")
    panel = TestClient(
        create_gui_app(app.state.config, api_state=app.state), client=LAN, follow_redirects=False
    )
    _lock(LAN[0])
    password = {"username": "pat", "credential": "correct horse battery"}
    assert panel.post("/login", data=password).status_code == 429
    assert panel.post("/login", data={"credential": "sf-a-nope"}).status_code == 429
    assert panel.post("/login", data={"credential": admin}).status_code == 303
    assert GUARD.retry_after(LAN[0]) > 0


async def test_the_watchdog_applies_the_same_rule(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from studioforge.watchdog import server as watchdog_server

    main = make_app(tmp_path, server={"api_key": LEGACY})
    config = main.state.config
    monkeypatch.setenv("SF_DATA_DIR", str(config.data_dir))
    config.save()
    reader = main.state.accounts.create_key("viewer", "read")[1]
    app, _server = watchdog_server.create_asgi_app(
        watchdog_server.Watchdog(config.data_dir / "config.yaml")
    )
    guard = watchdog_server._CREDENTIAL_GUARD
    guard.reset()
    transport = httpx.ASGITransport(app=app, client=LAN)
    try:
        async with httpx.AsyncClient(transport=transport, base_url="http://x") as client:

            async def restart(headers: dict[str, str]) -> int:
                return (await client.post("/restart", headers=headers)).status_code

            for _ in range(FREE_ATTEMPTS + 5):
                guard.record_failure(LAN[0])
            assert await restart(bearer(reader)) == 403  # let in, and not enough scope
            assert await restart(bearer(LEGACY)) == 429
            assert await restart({"X-MCP-Pin": PIN}) == 429
            assert guard.retry_after(LAN[0]) > 0
    finally:
        guard.reset()


def test_one_ipv6_subscriber_is_one_address() -> None:
    guard = CredentialGuard()
    for n in range(FREE_ATTEMPTS + 1):
        guard.record_failure(client_key(f"2001:db8:1:2::{n:x}"))
    assert guard.retry_after(client_key("2001:db8:1:2:ffff::1")) > 0
    assert guard.retry_after(client_key("2001:db8:1:3::1")) == 0
    assert client_key("::1") == "::1" and client_key("::ffff:10.0.0.9") == "10.0.0.9"
    assert client_key("fe80::1%eth0") != client_key("fe80::2%eth0")


# ---------------------------------------------------------------------------
# The watchdog
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("headers", "status"),
    [
        ({"Host": "127.0.0.1:1235"}, 200),
        ({"Host": "rig.example.test"}, 403),
        ({"Host": "127.0.0.1:1235", "X-Forwarded-For": "203.0.113.9"}, 403),
    ],
)
async def test_the_watchdog_does_not_take_a_proxied_client_for_this_machine(
    tmp_path: Path, headers: dict[str, str], status: int
) -> None:
    from studioforge.watchdog.server import wrap_asgi
    from tests.unit.test_watchdog_restart_route import _FakeWatchdog, _inner

    app = wrap_asgi(_inner, _FakeWatchdog(), credentials=lambda: (None, None))
    transport = httpx.ASGITransport(app=app, client=LOOPBACK)
    async with httpx.AsyncClient(transport=transport, base_url="http://x") as client:
        reply = await client.post("/restart", headers=headers)
    assert reply.status_code == status


async def test_the_watchdog_records_a_wrong_credential_and_hides_paths_from_a_read_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from studioforge.authkeys import Principal
    from studioforge.mcp_policy import _CALLER
    from studioforge.watchdog.server import Watchdog, create_asgi_app

    config = make_app(tmp_path).state.config
    monkeypatch.setenv("SF_DATA_DIR", str(config.data_dir))
    config.save()
    (config.logs_dir / "studioforge.log").write_text(
        "loaded C:\\Users\\somebody\\models\\a.gguf\n",  # scrub-ok: synthetic
        encoding="utf-8",
    )
    app, server = create_asgi_app(Watchdog(config.data_dir / "config.yaml"))
    transport = httpx.ASGITransport(app=app, client=LAN)
    async with httpx.AsyncClient(transport=transport, base_url="http://x") as client:
        assert (await client.post("/restart", headers=bearer("wrong"))).status_code == 401
    [entry] = AuditLog(config.logs_dir).tail(5)
    assert (entry["surface"], entry["result"], entry["peer"]) == ("watchdog", "denied", LAN[0])

    async def logs(scope: str) -> str:
        token = _CALLER.set(Principal("key", "k", "k", scope))
        try:
            return json.dumps(str(await server.call_tool("tail_logs", {})))
        finally:
            _CALLER.reset(token)

    assert "somebody" in await logs("admin")
    redacted = await logs("read")
    assert "somebody" not in redacted and "a.gguf" in redacted

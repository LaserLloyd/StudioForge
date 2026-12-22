"""Rotating, renaming and renewing API keys, and the warnings before one lapses (D101)."""

from __future__ import annotations

import json
import sqlite3
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from studioforge.__main__ import app as cli
from studioforge.api.auth import GUARD
from studioforge.auditlog import AuditLog
from studioforge.authkeys import (
    KeyRecord,
    Principal,
    SnapshotVerifier,
    hash_token,
    key_warnings,
    lapse_notice,
)
from studioforge.core.accounts import AccountStore
from studioforge.db import Database, _migration_sources, _split_statements
from studioforge.errors import AuthError, BadRequestError
from studioforge.gui import tabs
from studioforge.gui.app import _key_fingerprint, _session_actor, make_session_cookie
from studioforge.gui.tabs import users_keys
from tests.unit.test_auth_scopes import LAN, LEGACY, LOOPBACK, bearer, make_app

DAY = 86400.0
HOUR = 3600.0

pytestmark = pytest.mark.usefixtures("restore_logging")


@pytest.fixture(autouse=True)
def _fresh_guard() -> Iterator[None]:
    GUARD.reset()
    yield
    GUARD.reset()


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
# The store
# ---------------------------------------------------------------------------


def test_both_secrets_work_until_the_overlap_ends_and_the_key_stays_the_same(
    store: AccountStore, clock: Clock
) -> None:
    record, old = store.create_key("bench", "inference", rate_limit_rpm=600)
    rotated, new = store.rotate_key("bench", overlap_hours=2)
    assert new != old and (rotated.id, rotated.name, rotated.scope) == (
        record.id,
        "bench",
        "inference",
    )
    assert rotated.rate_limit_rpm == 600

    fresh, stale = store.authenticate(new), store.authenticate(old)
    assert fresh is not None and stale is not None
    # Leases and tenant registrations are stamped with the actor: it must not change.
    assert fresh.actor == stale.actor == f"key:{record.id}"
    assert (fresh.previous_secret, stale.previous_secret) == (False, True)
    assert stale.valid_until == pytest.approx(clock.now + 2 * HOUR)

    clock.now += 2 * HOUR + 1
    assert store.authenticate(new) is not None
    with pytest.raises(AuthError) as refused:
        store.authenticate(old)
    assert refused.value.code == "api_key_revoked" and "new secret" in refused.value.message


def test_no_overlap_stops_the_old_secret_at_once(store: AccountStore) -> None:
    _record, old = store.create_key("leaked", "admin")
    _rotated, new = store.rotate_key("leaked", overlap_hours=0)
    with pytest.raises(AuthError):
        store.authenticate(old)
    assert store.authenticate(new) is not None


def test_a_second_rotation_does_not_silently_cut_off_the_first_ones_clients(
    store: AccountStore,
) -> None:
    _record, first = store.create_key("bench", "inference")
    _rotated, second = store.rotate_key("bench")
    with pytest.raises(BadRequestError) as refused:
        store.rotate_key("bench")
    assert refused.value.code == "key_rotation_pending" and refused.value.status_code == 409
    assert store.authenticate(first) is not None, "a refused rotation changes nothing"

    _again, third = store.rotate_key("bench", replace_previous=True)
    assert store.authenticate(first) is None
    assert store.authenticate(second) is not None and store.authenticate(third) is not None


def test_the_overlap_can_be_ended_early_and_revoking_kills_both(store: AccountStore) -> None:
    record, old = store.create_key("bench", "inference")
    _rotated, new = store.rotate_key("bench")
    store.update_key("bench", end_overlap=True)
    with pytest.raises(AuthError):
        store.authenticate(old)
    assert store.authenticate(new) is not None

    _rotated, newest = store.rotate_key("bench")
    store.revoke_key(record.id)
    for token in (new, newest):
        with pytest.raises(AuthError) as refused:
            store.authenticate(token)
        assert refused.value.code == "api_key_revoked"


def test_the_old_secret_never_outlives_the_keys_own_expiry(
    store: AccountStore, clock: Clock
) -> None:
    _record, old = store.create_key("temp", "read", expires_in_days=1)
    store.rotate_key("temp", overlap_hours=72)
    principal = store.authenticate(old)
    assert principal is not None and principal.valid_until == pytest.approx(clock.now + DAY)
    clock.now += DAY + 1
    with pytest.raises(AuthError) as refused:
        store.authenticate(old)
    assert refused.value.code == "api_key_expired"


def test_an_expired_key_needs_a_new_expiry_and_its_old_secret_stays_dead(
    store: AccountStore, clock: Clock
) -> None:
    _record, old = store.create_key("temp", "read", expires_in_days=1)
    clock.now += 2 * DAY
    with pytest.raises(BadRequestError, match="new expiry"):
        store.rotate_key("temp")
    _rotated, new = store.rotate_key("temp", expires_in_days=30)
    assert store.authenticate(new) is not None
    with pytest.raises(AuthError):
        store.authenticate(old)


def test_the_watchdog_honours_the_overlap_from_the_snapshot(
    tmp_path: Path, store: AccountStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    record, old = store.create_key("ops", "admin")
    _rotated, new = store.rotate_key("ops", overlap_hours=1)
    verifier = SnapshotVerifier(tmp_path)
    for token in (old, new):
        found = verifier.verify(token)
        assert found is not None and found.actor == f"key:{record.id}"
    text = (tmp_path / "keys.snapshot.json").read_text(encoding="utf-8")
    assert old not in text and new not in text

    later = time.time() + 2 * HOUR
    monkeypatch.setattr("studioforge.authkeys.time.time", lambda: later)
    assert verifier.verify(old) is None and verifier.verify(new) is not None


def test_no_secret_reaches_the_database(tmp_path: Path, store: AccountStore) -> None:
    _record, old = store.create_key("bench", "inference")
    _rotated, new = store.rotate_key("bench")
    store.db.close()
    for file in tmp_path.glob("registry.sqlite3*"):
        raw = file.read_bytes()
        assert old.encode() not in raw and new.encode() not in raw


def test_update_changes_only_what_is_given(store: AccountStore, clock: Clock) -> None:
    _record, token = store.create_key("old", "read", expires_in_days=5, rate_limit_rpm=10)
    renamed = store.update_key("old", name="new")
    assert renamed.name == "new" and renamed.rate_limit_rpm == 10
    assert renamed.expires_at == pytest.approx(clock.now + 5 * DAY)
    renewed = store.update_key("new", expires_in_days=90)
    assert renewed.expires_at == pytest.approx(clock.now + 90 * DAY)
    open_ended = store.update_key("new", expires_in_days=None, rate_limit_rpm=None)
    assert open_ended.expires_at is None and open_ended.rate_limit_rpm is None
    assert store.authenticate(token) is not None, "none of it touches the secret"


def test_renewing_brings_an_expired_key_back(store: AccountStore, clock: Clock) -> None:
    _record, token = store.create_key("temp", "read", expires_in_days=1)
    clock.now += 2 * DAY
    store.update_key("temp", expires_in_days=30)
    assert store.authenticate(token) is not None


def test_the_servers_own_key_names_are_not_for_clients(store: AccountStore) -> None:
    """A client key called ``legacy`` was revoked at the next start without
    ``server.api_key``, and one called ``local-cli`` whenever cli.key was re-made."""
    for name in ("legacy", "local-cli", " legacy "):
        with pytest.raises(BadRequestError):
            store.create_key(name, "inference")
    store.create_key("mine", "inference")
    with pytest.raises(BadRequestError):
        store.update_key("mine", name="legacy")

    store.adopt_legacy_key(LEGACY)
    store.local_cli_key()
    for name in ("legacy", "local-cli"):
        with pytest.raises(BadRequestError, match="manages the key"):
            store.rotate_key(name)
        with pytest.raises(BadRequestError, match="manages the key"):
            store.update_key(name, name="other")


def test_an_ambiguous_or_revoked_key_is_said_to_be_one(store: AccountStore) -> None:
    first, _token = store.create_key("twin", "read")
    store.create_key("twin", "read")
    with pytest.raises(BadRequestError, match="use the id"):
        store.rotate_key("twin")
    store.revoke_key(first.id)
    with pytest.raises(BadRequestError, match="revoked"):
        store.rotate_key(first.id)
    with pytest.raises(BadRequestError, match="no key"):
        store.rotate_key("nobody")


def test_where_a_key_was_used_and_a_client_still_on_the_old_secret_are_recorded(
    store: AccountStore, clock: Clock
) -> None:
    record, old = store.create_key("bench", "inference")
    _rotated, new = store.rotate_key("bench")
    store.authenticate(new, used_from="127.0.0.1 (new-client)")
    # Same second, same key: the busy client on the new secret must not hide this one.
    store.authenticate(old, used_from="127.0.0.1 (old-client)")
    found = store.find_key(record.id)
    assert found is not None
    assert found.last_used_from == "127.0.0.1 (old-client)"
    assert found.prev_last_used_at == clock.now
    assert [w["kind"] for w in key_warnings(found, clock.now)] == ["previous_in_use"]


def test_an_existing_database_keeps_every_key_working(tmp_path: Path) -> None:
    token = "sf-i-" + "K" * 43  # scrub-ok: synthetic
    path = tmp_path / "registry.sqlite3"
    conn = sqlite3.connect(path)
    conn.execute(
        "CREATE TABLE schema_migrations (version INTEGER PRIMARY KEY, applied_at REAL, name TEXT)"
    )
    for version, name, sql in _migration_sources():
        if version < 19:
            for statement in _split_statements(sql):
                conn.execute(statement)
            conn.execute("INSERT INTO schema_migrations VALUES (?, 0, ?)", (version, name))
    conn.execute(
        "INSERT INTO api_keys (id, name, scope, key_hash, prefix, created_at, created_by) "
        "VALUES ('k1', 'old', 'inference', ?, 'sf-i-KKKK', 1000, 'cli')",
        (hash_token(token),),
    )
    conn.commit()
    conn.close()

    db = Database(path)
    db.migrate()
    store = AccountStore(db, tmp_path)
    principal = store.authenticate(token)
    assert principal is not None
    assert (principal.id, principal.scope, principal.valid_until) == ("k1", "inference", None)
    _rotated, new = store.rotate_key("old")
    assert store.authenticate(token) is not None and store.authenticate(new) is not None


# ---------------------------------------------------------------------------
# Warnings
# ---------------------------------------------------------------------------


def _key(**overrides: Any) -> KeyRecord:
    base: dict[str, Any] = {
        "id": "k",
        "name": "bench",
        "scope": "inference",
        "key_hash": "h",
        "prefix": "sf-i-aaaa",
        "created_at": 0.0,
        "last_used_at": 100 * DAY,
    }
    return KeyRecord(**{**base, **overrides})


@pytest.mark.parametrize(
    ("overrides", "kinds"),
    [
        ({}, []),
        ({"expires_at": 130 * DAY}, []),
        ({"expires_at": 105 * DAY}, ["expires_soon"]),
        ({"expires_at": 99 * DAY}, ["expired"]),
        ({"last_used_at": 5 * DAY}, ["unused"]),
        ({"last_used_at": None}, ["unused"]),
        ({"last_used_at": None, "created_at": 95 * DAY}, []),
        ({"scope": "admin"}, ["admin_never_expires"]),
        ({"scope": "admin", "expires_at": 300 * DAY}, []),
        ({"scope": "admin", "last_used_at": None, "revoked_at": 1.0}, []),
        ({"scope": "admin", "name": "local-cli"}, []),
    ],
)
def test_which_keys_are_pointed_out(overrides: dict[str, Any], kinds: list[str]) -> None:
    assert [w["kind"] for w in key_warnings(_key(**overrides), 100 * DAY)] == kinds


def test_a_client_is_told_about_its_own_secret_only() -> None:
    def notice(**kw: Any) -> str | None:
        return lapse_notice(Principal("key", "k", "bench", "read", **kw), 0.0)

    assert notice() is None and notice(valid_until=60 * DAY) is None
    assert notice(valid_until=5 * DAY) == "this key expires in 5 days"
    assert "new secret" in str(notice(valid_until=60 * DAY, previous_secret=True))


# ---------------------------------------------------------------------------
# HTTP
# ---------------------------------------------------------------------------


def test_the_routes_rotate_and_edit_and_leave_an_audit_line_without_the_secret(
    tmp_path: Path,
) -> None:
    app = make_app(tmp_path)
    _admin, admin = app.state.accounts.create_key("root", "admin")
    record, old = app.state.accounts.create_key("bench", "inference")
    client = TestClient(app, client=LOOPBACK, headers=bearer(admin))

    reply = client.post(f"/api/keys/{record.id}/rotate", json={"overlap_hours": 48})
    assert reply.status_code == 200
    body = reply.json()
    token = body["token"]
    assert body["previous_valid_until"] == pytest.approx(time.time() + 48 * HOUR, abs=60)
    assert body["key"]["id"] == record.id

    # A program sees its own standing, from the reply and on request.
    with_old = TestClient(app, client=LAN, headers=bearer(old)).get("/api/auth/status")
    assert "new secret" in with_old.headers["X-SF-Key-Notice"]
    assert with_old.json()["you"]["previous_secret"] is True
    with_new = TestClient(app, client=LAN, headers=bearer(token)).get("/api/auth/status")
    assert "X-SF-Key-Notice" not in with_new.headers
    assert with_new.json()["you"]["name"] == "bench"

    assert client.post(f"/api/keys/{record.id}/rotate").status_code == 409
    edited = client.patch(f"/api/keys/{record.id}", json={"name": "bench-2", "expires_in_days": 7})
    assert edited.json()["key"]["name"] == "bench-2"
    assert "expires_soon" in [w["kind"] for w in edited.json()["key"]["warnings"]]
    cleared = client.patch("/api/keys/bench-2", json={"expires_in_days": None})
    assert cleared.json()["key"]["expires_at"] is None
    assert client.patch("/api/keys/bench-2", json={}).status_code == 400
    assert client.patch("/api/keys/bench-2", json={"name": "legacy"}).status_code == 400

    entries = app.state.audit.tail(20)
    assert any("overlap_hours=48" in e["target"] for e in entries)
    assert any("(was bench)" in e["target"] for e in entries)
    dumped = json.dumps(entries) + json.dumps(client.get("/api/keys").json())
    for secret in (old, token, admin, hash_token(token), hash_token(old)):
        assert secret not in dumped


def test_an_inference_key_cannot_rotate_even_itself(tmp_path: Path) -> None:
    app = make_app(tmp_path)
    record, token = app.state.accounts.create_key("bench", "inference")
    client = TestClient(app, client=LAN, headers=bearer(token))
    assert client.post(f"/api/keys/{record.id}/rotate").status_code == 403
    assert client.patch(f"/api/keys/{record.id}", json={"name": "x"}).status_code == 403


def test_a_panel_session_survives_the_overlap_and_ends_with_it(
    store: AccountStore, clock: Clock
) -> None:
    record, _old = store.create_key("root", "admin")
    cookie = make_session_cookie("s", "key", record.id, _key_fingerprint(record))
    store.rotate_key("root", overlap_hours=1)
    assert _session_actor(cookie, "s", store) == f"key:{record.id}"
    store.update_key("root", end_overlap=True)
    clock.now += 1
    assert _session_actor(cookie, "s", store) is None


# ---------------------------------------------------------------------------
# CLI, doctor, panel
# ---------------------------------------------------------------------------


@pytest.fixture
def scratch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    from tests.unit.test_auth_scopes import make_config

    monkeypatch.setenv("SF_DATA_DIR", str(tmp_path / "data"))
    config = make_config(tmp_path)
    config.ensure_dirs()
    return config.save(tmp_path / "data" / "config.yaml")


def _run(scratch: Path, *args: str) -> Any:
    return CliRunner().invoke(cli, [*args, "--config", str(scratch)])


def test_the_cli_rotates_updates_warns_and_shows_the_audit_log(scratch: Path) -> None:
    made = json.loads(
        _run(scratch, "keys", "create", "--name", "root", "--scope", "admin", "--json").stdout
    )
    listed = _run(scratch, "keys", "list")
    assert "admin key with no expiry" in listed.stdout

    rotated = _run(scratch, "keys", "rotate", "root", "--overlap-hours", "1")
    assert rotated.exit_code == 0 and "keeps working until" in rotated.stdout
    assert "sf-a-" in rotated.stdout and made["token"] not in rotated.stdout
    again = _run(scratch, "keys", "rotate", "root")
    assert again.exit_code == 1 and "rotated already" in again.output

    updated = _run(scratch, "keys", "update", "root", "--name", "ops", "--expires-in-days", "60")
    assert updated.exit_code == 0
    assert _run(scratch, "keys", "update", "ops").exit_code == 2
    assert (
        _run(scratch, "keys", "update", "ops", "--never-expires", "--expires-in-days", "1")
    ).exit_code == 2
    assert _run(scratch, "keys", "revoke", "ops").exit_code == 0

    entries = json.loads(_run(scratch, "audit", "--actor", "cli", "--json").stdout)
    assert [e["action"] for e in entries] == [
        "cli.key.create",
        "cli.key.rotate",
        "cli.key.update",
        "cli.key.revoke",
    ]
    own = json.loads(_run(scratch, "audit", "--actor", "server", "--json").stdout)
    assert [e["action"] for e in own] == ["key.create_local"]
    table = _run(scratch, "audit", "--action", "rotate", "--since", "1h")
    assert "cli.key.rotate" in table.stdout and "cli.key.create" not in table.stdout
    assert _run(scratch, "audit", "--since", "yesterday-ish").exit_code == 2


def test_the_doctor_names_the_keys_that_need_attention(
    store: AccountStore, clock: Clock, tmp_path: Path
) -> None:
    from studioforge.core.doctor import DoctorReport, _check_keys

    store.create_key("root", "admin")
    _record, token = store.create_key("soon", "read", expires_in_days=3)
    report = DoctorReport()
    _check_keys(report, store)
    found = {f.check_id: f for f in report.findings}
    assert set(found) == {"auth.key_expires_soon", "auth.key_admin_never_expires"}
    assert found["auth.key_expires_soon"].severity == "warn"
    assert "soon" in found["auth.key_expires_soon"].message
    assert token not in str(report.to_dict())


async def test_the_panel_rotates_and_edits_through_the_same_routes(
    tmp_path: Path, store: AccountStore
) -> None:
    from studioforge.config import Config
    from tests.unit.test_gui import _FakeState

    config = Config(data_dir=tmp_path / "data")
    config.ensure_dirs()
    state = _FakeState(config)
    state.accounts = store  # type: ignore[attr-defined]
    state.audit = AuditLog(config.logs_dir)  # type: ignore[attr-defined]
    ctx = tabs.GuiContext(config=config, api_state=state)
    record, _old = store.create_key("bench", "inference")
    store.local_cli_key()

    row, token = await users_keys.rotate_key(ctx, record.id, overlap_hours=24)
    assert row["previous_valid_until"] and store.authenticate(token) is not None
    renamed = await users_keys.update_key(ctx, record.id, {"name": "bench-2"})
    assert renamed["name"] == "bench-2"

    rows = {r["name"]: r for r in users_keys.key_rows(ctx)}
    assert rows["bench-2"]["old_until"] and rows["bench-2"]["managed"] is False
    assert rows["local-cli"]["managed"] is True
    entries = users_keys.audit_rows(ctx, text="panel.key", period="1h")
    assert [e["action"] for e in entries] == ["panel.key.update", "panel.key.rotate"]
    assert users_keys.audit_rows(ctx, result="denied") == []
    assert token not in json.dumps(entries)

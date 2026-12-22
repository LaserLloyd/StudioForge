"""Extending a key's life, and telling its owner before it lapses (D101)."""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from studioforge.__main__ import app as cli
from studioforge.auditlog import AuditLog
from studioforge.authkeys import SnapshotVerifier, key_warnings
from studioforge.core.accounts import AccountStore
from studioforge.core.key_notices import MAX_ATTEMPTS, RETRY_AFTER_S, KeyNotices
from studioforge.db import Database
from studioforge.errors import AuthError, BadRequestError
from tests.unit.test_auth_scopes import LAN, LOOPBACK, bearer, make_app

DAY = 86400.0
HOOK = "http://127.0.0.1:9999/hook?token=receiver-secret"

pytestmark = pytest.mark.usefixtures("restore_logging")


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
# Renewing
# ---------------------------------------------------------------------------


def test_a_renewal_changes_the_expiry_and_nothing_else(store: AccountStore, clock: Clock) -> None:
    record, token = store.create_key("bench", "inference", expires_in_days=90, rate_limit_rpm=7)
    clock.now += 80 * DAY
    done = store.renew_key("bench")
    assert done.changed and not done.had_lapsed
    assert done.previous_expires_at == record.expires_at
    assert done.key.expires_at == pytest.approx(clock.now + 90 * DAY), "as long as it was made for"
    same = ("id", "name", "scope", "key_hash", "prefix", "rate_limit_rpm", "created_at")
    assert all(getattr(done.key, f) == getattr(record, f) for f in same)
    principal = store.authenticate(token)
    assert principal is not None and principal.actor == f"key:{record.id}"
    # Asked for once with another length, the original one stays the default.
    store.renew_key("bench", days=200)
    clock.now += 199 * DAY
    assert store.renew_key("bench").key.expires_at == pytest.approx(clock.now + 90 * DAY)


def test_a_renewal_never_shortens_a_key_unless_asked(store: AccountStore, clock: Clock) -> None:
    store.create_key("bench", "read", expires_in_days=60)
    before = store.find_key("bench").expires_at  # type: ignore[union-attr]
    kept = store.renew_key("bench", days=5)
    assert not kept.changed and kept.key.expires_at == before and "left as it is" in kept.message
    shorter = store.renew_key("bench", days=5, allow_shorter=True)
    assert shorter.changed and shorter.key.expires_at == pytest.approx(clock.now + 5 * DAY)

    store.create_key("forever", "read")
    kept = store.renew_key("forever", days=30)
    assert not kept.changed and kept.key.expires_at is None and "no expiry" in kept.message
    limited = store.renew_key("forever", allow_shorter=True)
    assert limited.key.expires_at == pytest.approx(clock.now + 30 * DAY), "30 days by default"


def test_a_lapsed_key_works_again_and_the_answer_says_it_had_lapsed(
    tmp_path: Path, store: AccountStore, clock: Clock
) -> None:
    _record, token = store.create_key("bench", "inference", expires_in_days=1)
    clock.now += 3 * DAY
    with pytest.raises(AuthError):
        store.authenticate(token)
    done = store.renew_key("bench", days=10)
    assert done.had_lapsed and "had lapsed" in done.message and "works again" in done.message
    assert store.authenticate(token) is not None
    assert SnapshotVerifier(tmp_path).verify(token) is not None, "the watchdog takes it too"
    assert [w["kind"] for w in key_warnings(done.key, clock.now)] == ["expires_soon"]


def test_a_revoked_or_managed_key_is_refused_plainly(store: AccountStore) -> None:
    record, token = store.create_key("bench", "read", expires_in_days=1)
    store.revoke_key("bench")
    with pytest.raises(BadRequestError, match=r"revoked, which is final\. Create a new one"):
        store.renew_key(record.id)
    with pytest.raises(AuthError):
        store.authenticate(token)
    store.local_cli_key()
    with pytest.raises(BadRequestError, match="manages the key"):
        store.renew_key("local-cli")


def test_over_http_the_audit_line_has_the_old_and_the_new_expiry(tmp_path: Path) -> None:
    app = make_app(tmp_path)
    admin = app.state.accounts.create_key("root", "admin")[1]
    record, token = app.state.accounts.create_key("bench", "inference", expires_in_days=5)
    client = TestClient(app, client=LOOPBACK, headers=bearer(admin))
    reply = client.post(f"/api/keys/{record.id}/renew", json={"days": 40})
    body = reply.json()
    assert reply.status_code == 200 and body["changed"] is True and body["had_lapsed"] is False
    assert body["previous_expires_at"] == record.expires_at
    assert body["expires_at"] == pytest.approx(time.time() + 40 * DAY, abs=60)
    assert body["key"]["renewal_days"] == 5 and token not in reply.text
    assert client.post(f"/api/keys/{record.id}/renew").json()["changed"] is False
    renewal, _unchanged = app.state.audit.tail(2)
    old, new = (
        time.strftime("%Y-%m-%dT", time.gmtime(t)) for t in (record.expires_at, body["expires_at"])
    )
    assert f"expires {old}" in renewal["target"] and f"-> {new}" in renewal["target"]

    client.patch(f"/api/keys/{record.id}", json={"expires_in_days": 90})
    assert f"expires {new}" in app.state.audit.tail(1)[0]["target"]

    own = TestClient(app, client=LAN, headers=bearer(token))
    assert own.post(f"/api/keys/{record.id}/renew").status_code == 403, "not by itself"


def test_the_cli_renews_and_both_lists_warn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests.unit.test_auth_scopes import make_config

    monkeypatch.setenv("SF_DATA_DIR", str(tmp_path / "data"))
    config = make_config(tmp_path)
    config.ensure_dirs()
    path = str(config.save(tmp_path / "data" / "config.yaml"))

    def run(*args: str) -> Any:
        return CliRunner().invoke(cli, [*args, "--config", path])

    run("keys", "create", "--name", "bench", "--expires-in-days", "3")
    assert "! bench" in run("keys", "list").stdout and "expires in" in run("keys", "list").stdout
    done = run("keys", "renew", "bench", "--days", "60")
    assert done.exit_code == 0 and "Renewed 'bench'" in done.stdout
    assert "! bench" not in run("keys", "list").stdout
    assert "Not changed" in run("keys", "renew", "bench").stdout
    entries = json.loads(run("audit", "--action", "renew", "--json").stdout)
    assert len(entries) == 1 and " -> " in entries[0]["target"]
    run("keys", "revoke", "bench")
    row = json.loads(run("keys", "list", "--all", "--json").stdout)[0]
    refused = run("keys", "renew", row["id"])
    assert refused.exit_code == 1 and "revoked" in refused.output


# ---------------------------------------------------------------------------
# Telling the owner
# ---------------------------------------------------------------------------


class Receiver:
    """Stands in for the owner's endpoint; remembers what it was sent."""

    def __init__(self, status: int = 204) -> None:
        self.status = status
        self.error: Exception | None = None
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if self.error is not None:
            raise self.error
        return httpx.Response(self.status, headers={"Location": "http://169.254.169.254/"})

    @property
    def events(self) -> list[str]:
        return [json.loads(r.content)["event"] for r in self.requests]


@pytest.fixture
def receiver() -> Receiver:
    return Receiver()


def notices(store: AccountStore, receiver: Receiver, clock: Clock, **kw: Any) -> KeyNotices:
    return KeyNotices(store, transport=httpx.MockTransport(receiver), clock=clock, **kw)


async def test_the_owner_is_told_three_times_and_never_shown_the_key(
    tmp_path: Path, store: AccountStore, clock: Clock, receiver: Receiver
) -> None:
    audit = AuditLog(tmp_path / "logs")
    record, token = store.create_key("bench", "read", expires_in_days=30, notice_url=HOOK)
    checks = notices(store, receiver, clock, audit=audit)
    for _day in range(33):
        await checks.check()
        await checks.check()
        clock.now += DAY
    assert receiver.events == ["expires_in_14_days", "expires_in_3_days", "lapsed"]
    first = json.loads(receiver.requests[0].content)
    assert (first["key_id"], first["key_name"]) == (record.id, "bench")
    assert 13 <= first["days_left"] <= 14 and "keys renew" in first["how_to_renew"]
    sent = b"".join(r.content for r in receiver.requests).decode()
    for secret in (token, token[:9], token[-4:], record.key_hash):
        assert secret not in sent
    lines = audit.tail(10)
    assert [e["action"] for e in lines] == ["key.notice"] * 3
    assert "127.0.0.1:9999" in lines[0]["target"] and "receiver-secret" not in json.dumps(lines)


async def test_a_restart_repeats_nothing_and_a_renewal_starts_afresh(
    store: AccountStore, clock: Clock, receiver: Receiver
) -> None:
    store.create_key("bench", "read", expires_in_days=10, notice_url=HOOK)
    await notices(store, receiver, clock).check()
    await notices(store, receiver, clock).check()  # a new process, the same database
    assert receiver.events == ["expires_in_14_days"]
    # Off for a while: only what applies now, not everything that was missed.
    clock.now += 20 * DAY
    await notices(store, receiver, clock).check()
    assert receiver.events[1:] == ["lapsed"]
    store.renew_key("bench")
    await notices(store, receiver, clock).check()
    assert receiver.events[2:] == ["expires_in_14_days"]


async def test_a_crash_while_sending_counts_as_sent(
    store: AccountStore, clock: Clock, receiver: Receiver
) -> None:
    store.create_key("bench", "read", expires_in_days=10, notice_url=HOOK)
    receiver.error = asyncio.CancelledError()  # type: ignore[assignment]
    await notices(store, receiver, clock).check()
    receiver.error = None
    clock.now += RETRY_AFTER_S * 2
    await notices(store, receiver, clock).check()
    assert len(receiver.requests) == 1


async def test_a_dead_receiver_is_tried_three_times_an_hour_apart_and_breaks_nothing(
    store: AccountStore, clock: Clock, receiver: Receiver
) -> None:
    store.create_key("dead", "read", expires_in_days=10, notice_url=HOOK)
    receiver.error = httpx.ConnectTimeout("no")
    checks = notices(store, receiver, clock)
    for _ in range(12):
        assert await checks.check() == 0
        clock.now += RETRY_AFTER_S / 2
    assert len(receiver.requests) == MAX_ATTEMPTS


async def test_a_redirect_is_a_failure_and_is_not_followed(
    store: AccountStore, clock: Clock, receiver: Receiver
) -> None:
    receiver.status = 307
    store.create_key("bench", "read", expires_in_days=10, notice_url=HOOK)
    assert await notices(store, receiver, clock).check() == 0
    assert [r.url.host for r in receiver.requests] == ["127.0.0.1"]


async def test_nothing_is_sent_for_a_revoked_an_endless_or_a_silent_key(
    store: AccountStore, clock: Clock, receiver: Receiver
) -> None:
    store.create_key("silent", "read", expires_in_days=1)
    store.create_key("endless", "read", notice_url=HOOK)
    store.create_key("revoked", "read", expires_in_days=1, notice_url=HOOK)
    store.revoke_key("revoked")
    assert await notices(store, receiver, clock).check() == 0 and receiver.requests == []


async def test_the_address_follows_the_tenant_rule_when_saved_and_when_used(
    store: AccountStore, clock: Clock, receiver: Receiver
) -> None:
    for bad in (
        "http://192.168.1.9/x",
        "https://example.com/x",
        "file:///x",
        "http://u:p@127.0.0.1/",
    ):
        with pytest.raises(BadRequestError) as refused:
            store.create_key("bench", "read", notice_url=bad)
        assert refused.value.code == "tenant_url_refused"
    store.notice_hosts = lambda: ["hooks.example.com"]
    store.create_key("bench", "read", expires_in_days=2, notice_url="https://hooks.example.com/x")
    # Taken off the list since: not called any more.
    assert await notices(store, receiver, clock, allowed_hosts=list).check() == 0
    assert receiver.requests == []


def test_the_url_is_set_and_cleared_over_http(tmp_path: Path) -> None:
    app = make_app(tmp_path)
    client = TestClient(app, client=LOOPBACK)
    made = client.post("/api/keys", json={"name": "bench", "scope": "admin", "notice_url": HOOK})
    client.headers.update(bearer(made.json()["token"]))
    assert made.json()["key"]["notice_url"] == HOOK
    key = f"/api/keys/{made.json()['key']['id']}"
    refused = client.patch(key, json={"notice_url": "http://10.0.0.1/"})
    assert refused.status_code == 400
    assert refused.json()["error"]["code"] == "tenant_url_refused"
    assert client.patch(key, json={"notice_url": None}).json()["key"]["notice_url"] is None


async def test_the_task_starts_stops_and_outlives_a_failing_round(
    store: AccountStore, receiver: Receiver, clock: Clock, monkeypatch: pytest.MonkeyPatch
) -> None:
    from studioforge.core import key_notices

    monkeypatch.setattr(key_notices, "FIRST_CHECK_S", 0.0)
    monkeypatch.setattr(key_notices, "CHECK_EVERY_S", 0.01)
    store.create_key("bench", "read", expires_in_days=10, notice_url=HOOK)
    real, calls = store.list_keys, []

    def flaky(**kw: Any) -> Any:
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError("database is locked")
        return real(**kw)

    monkeypatch.setattr(store, "list_keys", flaky)
    task = notices(store, receiver, clock)
    task.start()
    for _ in range(200):
        if receiver.requests:
            break
        await asyncio.sleep(0.02)
    await task.stop()
    assert receiver.events == ["expires_in_14_days"]

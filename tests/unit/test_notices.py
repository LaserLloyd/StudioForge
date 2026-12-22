"""Notices (D104): one row per episode, what raises each kind, and the webhook."""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from studioforge.api.app import build_state, create_app
from studioforge.api.auth import GUARD
from studioforge.config import Config
from studioforge.core import notices as module
from studioforge.core.notices import Condition, NoticeService, NoticeStore
from studioforge.db import Database
from studioforge.gui import tabs
from studioforge.gui.tabs import notices_panel, status
from tests.unit.native_stub import StubChild, build_app, instance, record
from tests.unit.test_auth_scopes import LAN, LOOPBACK, bearer, keys_for, make_app
from tests.unit.test_panel_interactions import all_text, panel

pytestmark = pytest.mark.usefixtures("restore_logging")

GIB = 1024**3
CHAT = "vendor/chat-Q4_K_M"
HOOK = "http://127.0.0.1:9/hook"
SECRET_PATH = "http://127.0.0.1:9/t/very-secret-token-0123456789"  # scrub-ok: fixture


@pytest.fixture(autouse=True)
def _fresh_guard() -> Any:
    GUARD.reset()
    yield
    GUARD.reset()


class Clock:
    def __init__(self, now: float = 1_800_000_000.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now


@pytest.fixture()
def store(tmp_path: Path) -> Any:
    db = Database(tmp_path / "r.sqlite3")
    db.migrate()
    clock = Clock()
    found = NoticeStore(db, clock=clock)
    found.clock = clock  # type: ignore[attr-defined]
    yield found
    db.close()


def condition(severity: str = "warning", message: str = "m", **more: Any) -> Condition:
    return Condition("k:1", "kind", severity, "subject", message, "do this", **more)


class Hook:
    """A receiver: what it was sent, and the status it answers with."""

    def __init__(self, status: int = 200) -> None:
        self.status = status
        self.bodies: list[dict[str, Any]] = []
        self.urls: list[str] = []
        self.transport = httpx.MockTransport(self.handle)

    def handle(self, request: httpx.Request) -> httpx.Response:
        self.urls.append(str(request.url))
        self.bodies.append(json.loads(request.content))
        headers = {"location": "http://127.0.0.1:9/elsewhere"} if self.status == 302 else {}
        return httpx.Response(self.status, headers=headers)


# ---------------------------------------------------------------------------
# One row per episode
# ---------------------------------------------------------------------------


def test_a_condition_is_stored_once_and_resolved_once(store: NoticeStore) -> None:
    assert store.raise_(condition()) == "raised"
    assert store.raise_(condition(message="still, 2 GiB")) is None
    (row,) = store.recent()
    assert row["active"] and not row["read"] and row["message"] == "still, 2 GiB"
    assert store.mark_read([row["id"]]) == 1 and store.counts() == {"unread": 0, "active": 1}

    assert store.resolve("k:1") is True
    assert store.resolve("k:1") is False
    (row,) = store.recent()
    assert not row["active"] and row["resolved_at"] and not row["read"]  # news once more
    assert store.recent(active=True) == []

    assert store.raise_(condition()) == "raised"  # a new episode, a new row
    assert len(store.recent()) == 2


def test_only_getting_worse_is_announced_again(store: NoticeStore) -> None:
    store.raise_(condition("info"))
    store.mark_read()
    assert store.raise_(condition("error", message="now bad")) == "updated"
    assert store.counts()["unread"] == 1
    assert store.raise_(condition("info", message="better")) is None
    (row,) = store.recent()
    assert row["severity"] == "error"  # an episode keeps its worst


def test_sync_resolves_what_no_longer_holds_and_only_of_that_kind(store: NoticeStore) -> None:
    store.raise_(Condition("a", "one", "info", "a", "a", "a"))
    store.raise_(Condition("b", "other", "info", "b", "b", "b"))
    store.sync("one", [])
    assert {r["subject"]: r["active"] for r in store.recent()} == {"a": False, "b": True}


def test_old_resolved_notices_are_pruned_and_open_ones_kept(store: NoticeStore) -> None:
    store.raise_(Condition("a", "one", "info", "a", "a", "a"))
    store.raise_(Condition("b", "one", "info", "b", "b", "b"))
    store.resolve("a")
    store.clock.now += 91 * 86400  # type: ignore[attr-defined]
    store.prune()
    assert [r["subject"] for r in store.recent()] == ["b"]


# ---------------------------------------------------------------------------
# What raises each kind
# ---------------------------------------------------------------------------


@pytest.fixture()
def state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setenv("SF_GPU_PROBE", "null")
    config = Config(
        data_dir=tmp_path / "data",
        models={"dir": tmp_path / "models"},
        engine={"stub": False},
        notices={"low_disk_gb": 0},
        logging={"level": "ERROR"},
    )
    config.models.dir.mkdir(parents=True)
    built = build_state(config)
    active = SimpleNamespace(tag="b100", smoke_result="passed")
    monkeypatch.setattr(built.engine_manager, "active", lambda: active)
    monkeypatch.setattr(built.engine_manager, "installed", lambda: [active])
    yield built
    built.db.close()


def open_now(built: Any) -> dict[str, dict[str, Any]]:
    asyncio.run(built.notices.check())
    return {row["kind"]: row for row in built.notices.store.recent(active=True)}


def test_a_quiet_server_has_nothing_to_report(state: Any) -> None:
    assert open_now(state) == {}


def test_a_model_given_up_on(state: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    info = SimpleNamespace(
        model_id=CHAT, state="failed", last_error="boom\n Last output:\nthe prompt"
    )
    monkeypatch.setattr(state.supervisor, "list", lambda: [info])
    row = open_now(state)["model_gave_up"]
    assert row["severity"] == "error" and CHAT in row["message"] and "boom" in row["message"]
    assert "prompt" not in row["message"]  # child output is never repeated
    info.state = "ready"
    assert open_now(state) == {}
    assert state.notices.store.recent()[0]["resolved_at"]


def test_a_drive_that_went_away_and_came_back(state: Any, tmp_path: Path) -> None:
    away = tmp_path / "elsewhere"
    state.config.models.extra_dirs = [away]
    row = open_now(state)["library_drive"]
    assert str(away) in row["message"]
    away.mkdir()
    assert open_now(state) == {}


def test_the_main_folder_of_a_new_install_is_not_a_missing_drive(state: Any) -> None:
    state.config.models.dir = state.config.models.dir / "not-made-yet"
    assert open_now(state) == {}


def test_the_main_folder_that_was_there_and_is_gone_is(state: Any) -> None:
    assert open_now(state) == {}
    state.config.models.dir.rmdir()
    assert "library_drive" in open_now(state)


def test_low_disk_space_once_per_drive(state: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    state.config.notices.low_disk_gb = 20
    free = {"bytes": 2 * GIB}
    monkeypatch.setattr(
        module.shutil, "disk_usage", lambda _path: SimpleNamespace(free=free["bytes"])
    )
    row = open_now(state)["disk_space"]
    assert row["severity"] == "error" and "2.0 GiB free" in row["message"]
    assert len(state.notices.store.recent(active=True)) == 1  # models and data share a drive
    free["bytes"] = int(21 * GIB)  # above the line, not yet clear of it
    assert "disk_space" in open_now(state)
    free["bytes"] = 30 * GIB
    assert open_now(state) == {}


def test_a_key_about_to_lapse_escalates_and_is_not_sent_twice(state: Any) -> None:
    state.config.notices.webhook_url = HOOK
    state.accounts.create_key("laptop", "inference", expires_in_days=10)
    state.accounts.create_key("told", "inference", expires_in_days=2, notice_url=HOOK)
    asyncio.run(state.notices.check())
    rows = {r["subject"]: r for r in state.notices.store.recent()}
    assert rows["laptop"]["severity"] == "info" and rows["told"]["severity"] == "warning"
    # The second key's owner notice already goes to that very address.
    assert [r["subject"] for r in state.notices.store.owed()] == ["laptop"]


def test_an_engine_that_failed_its_check(state: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    bad = SimpleNamespace(tag="b200", smoke_result="failed")
    good = SimpleNamespace(tag="b100", smoke_result="passed")
    monkeypatch.setattr(state.engine_manager, "installed", lambda: [good, bad])
    row = open_now(state)["engine_check"]
    assert row["severity"] == "warning" and "b200" in row["message"]
    monkeypatch.setattr(state.engine_manager, "active", lambda: None)
    assert "No llama.cpp engine" in open_now(state)["engine_check"]["message"]


def test_a_failed_download_without_its_signed_url(state: Any) -> None:
    signed = "https://u:pw@host.invalid/m.gguf?X-Signature=abcdef0123456789"  # scrub-ok
    state.db.upsert_download(
        {
            "id": "d1",
            "repo_id": "vendor/repo",
            "filename": "m.gguf",
            "dest_path": str(state.config.models.dir / "m.gguf"),
            "status": "failed",
            "error": f"403 for {signed}",
            "group_id": "g1",
        }
    )
    row = open_now(state)["download_failed"]
    assert "https://host.invalid/m.gguf" in row["message"]
    assert "Signature" not in row["message"] and "u:pw" not in row["message"]
    state.db.execute_write("UPDATE downloads SET status = 'canceled'")
    assert open_now(state) == {}


def test_damaged_files_until_they_are_replaced(state: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    path = state.config.models.dir / "m.gguf"
    path.write_bytes(b"x" * 10)
    model = SimpleNamespace(id=CHAT, is_virtual=False, all_files=[path])
    monkeypatch.setattr(state.registry, "all", lambda: [model])
    stat = path.stat()
    state.db.execute_write(
        "INSERT INTO file_checks (path_key, status, size_bytes, mtime, checked_at) "
        "VALUES (?, 'mismatch', ?, ?, ?)",
        (module.path_key(path), stat.st_size, stat.st_mtime, time.time()),
    )
    row = open_now(state)["damaged_files"]
    assert row["subject"] == CHAT and "m.gguf" in row["message"]
    path.write_bytes(b"y" * 11)  # downloaded again: the old result is about another file
    assert open_now(state) == {}


def test_a_failed_backup_until_one_works(state: Any) -> None:
    state.notices.backup_result(OSError("disk full"))
    assert "disk full" in open_now(state)["backup"]["message"]  # no periodic check ends it
    state.notices.backup_result(None)
    assert open_now(state) == {}


def test_a_check_that_breaks_leaves_its_notices_alone(
    state: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    state.config.models.extra_dirs = [tmp_path / "gone"]
    assert "library_drive" in open_now(state)

    def broken() -> Any:
        raise RuntimeError("no")

    monkeypatch.setattr(state.notices, "_library_drives", broken)
    assert "library_drive" in open_now(state)


def test_turned_off_it_records_nothing(state: Any, tmp_path: Path) -> None:
    state.config.notices.enabled = False
    state.config.models.extra_dirs = [tmp_path / "gone"]
    state.notices.backup_result(OSError("x"))
    assert open_now(state) == {}


# ---------------------------------------------------------------------------
# The webhook
# ---------------------------------------------------------------------------


def service(store: NoticeStore, hook: Hook, url: str | None = HOOK) -> NoticeService:
    config = Config(data_dir=Path("unused"), notices={"webhook_url": url})
    return NoticeService(SimpleNamespace(config=config), store, transport=hook.transport)


def test_each_moment_is_posted_once(store: NoticeStore) -> None:
    hook = Hook()
    sender = service(store, hook)
    store.raise_(condition())
    assert asyncio.run(sender.deliver()) == 1
    assert asyncio.run(sender.deliver()) == 0
    store.raise_(condition("error", message="worse"))
    asyncio.run(sender.deliver())
    store.resolve("k:1")
    asyncio.run(sender.deliver())
    assert [b["event"] for b in hook.bodies] == ["raised", "updated", "resolved"]
    last = hook.bodies[-1]
    assert last["schema"] == "studioforge.notice/v1" and last["resolved_at"]
    assert last["text"] == "Resolved: worse"


def test_a_refusing_receiver_is_tried_three_times_and_no_more(store: NoticeStore) -> None:
    hook = Hook(500)
    sender = service(store, hook)
    store.raise_(condition())
    for _ in range(6):
        assert asyncio.run(sender.deliver()) == 0
        store.clock.now += 3600  # type: ignore[attr-defined]
    assert len(hook.bodies) == 3 and sender.webhook_error == "HTTP 500"


def test_a_redirect_is_not_followed(store: NoticeStore) -> None:
    hook = Hook(302)
    sender = service(store, hook)
    store.raise_(condition())
    assert asyncio.run(sender.deliver()) == 0
    assert hook.urls == [HOOK] and sender.webhook_error == "HTTP 302"


def test_an_address_outside_the_tenant_rule_is_never_called(store: NoticeStore) -> None:
    hook = Hook()
    sender = service(store, hook, "http://203.0.113.9/t/secret-path-value")
    store.raise_(condition())
    asyncio.run(sender.deliver())
    assert hook.urls == [] and "203.0.113.9" in (sender.webhook_error or "")
    assert "secret-path-value" not in (sender.webhook_error or "")
    result = asyncio.run(sender.test())
    assert result["ok"] is False and "secret-path-value" not in result["detail"]


def test_with_no_webhook_nothing_queues_up(store: NoticeStore) -> None:
    store.raise_(condition())
    asyncio.run(service(store, Hook(), None).deliver())
    hook = Hook()
    asyncio.run(service(store, hook).deliver())
    assert hook.bodies == []  # setting one later does not replay the past
    assert asyncio.run(service(store, hook, None).test())["ok"] is False


def test_secrets_never_leave_and_the_url_is_shown_as_a_host(store: NoticeStore) -> None:
    hook = Hook()
    config = Config(
        data_dir=Path("unused"),
        notices={"webhook_url": SECRET_PATH},
        hf={"token": "hf_fixturefixturefixturefixture"},  # scrub-ok: fixture
    )
    sender = NoticeService(SimpleNamespace(config=config), store, transport=hook.transport)
    store.raise_(condition(message="bad token hf_fixturefixturefixturefixture"))  # scrub-ok
    asyncio.run(sender.deliver())
    assert "hf_fixture" not in json.dumps(hook.bodies)
    assert sender.webhook_status() == {
        "configured": True,
        "host": "127.0.0.1:9",
        "last_error": None,
    }


# ---------------------------------------------------------------------------
# API, config, CLI, panel
# ---------------------------------------------------------------------------


def test_only_an_operator_reads_or_changes_notices(tmp_path: Path) -> None:
    app = make_app(tmp_path)
    keys = keys_for(app)
    app.state.notices.store.raise_(condition())
    with TestClient(app, client=LAN) as client:
        for scope in ("read", "inference"):
            assert client.get("/api/notices", headers=bearer(keys[scope])).status_code == 403
            reply = client.post(
                "/api/notices/read", json={"all": True}, headers=bearer(keys[scope])
            )
            assert reply.status_code == 403
            assert client.post("/api/notices/test", headers=bearer(keys[scope])).status_code == 403
        admin = bearer(keys["admin"])
        body = client.get("/api/notices", headers=admin).json()
        assert body["unread"] == 1 and body["notices"][0]["message"] == "m"
        assert body["webhook"] == {"configured": False, "host": None, "last_error": None}
        for bad in ({}, {"ids": []}, {"ids": [True]}, {"ids": ["1"]}, {"ids": [2**70]}):
            assert client.post("/api/notices/read", json=bad, headers=admin).status_code == 400
        reply = client.post(
            "/api/notices/read", json={"ids": [body["notices"][0]["id"]]}, headers=admin
        )
        assert reply.json() == {"marked": 1, "unread": 0, "active": 1}


def test_an_open_install_keeps_notices_from_other_machines(tmp_path: Path) -> None:
    app = make_app(tmp_path)
    assert TestClient(app, client=LAN).get("/api/notices").status_code == 403
    assert TestClient(app, client=LOOPBACK).get("/api/notices").status_code == 200


def test_the_webhook_url_is_treated_as_a_secret(tmp_path: Path) -> None:
    app = make_app(tmp_path, notices={"webhook_url": SECRET_PATH})
    with TestClient(app, client=LOOPBACK) as client:
        assert "very-secret-token" not in client.get("/api/config").text
        backup = client.post("/api/backup")
    assert backup.status_code == 200 and b"very-secret-token" not in backup.content


def test_a_backup_that_cannot_be_made_raises_a_notice(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from studioforge.core import backup as backups

    app = make_app(tmp_path)

    def fail(*_args: Any, **_kwargs: Any) -> bytes:
        raise OSError("no room")

    monkeypatch.setattr(backups, "create_backup", fail)
    with TestClient(app, client=LOOPBACK, raise_server_exceptions=False) as client:
        assert client.post("/api/backup").status_code >= 500
        (row,) = client.get("/api/notices").json()["notices"]
    assert row["kind"] == "backup" and "no room" in row["message"]


def test_the_real_boot_starts_the_checker(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    started: list[bool] = []
    monkeypatch.setattr(NoticeService, "start", lambda _self: started.append(True))
    config = Config(
        data_dir=tmp_path / "data",
        models={"dir": tmp_path / "models"},
        engine={"stub": True},
        gui={"enabled": False},
        watchdog={"enabled": False},
        logging={"level": "ERROR"},
    )
    monkeypatch.setenv("SF_GPU_PROBE", "fake")
    app = create_app(config, state=build_state(config), start_background=True)
    with TestClient(app, client=LOOPBACK):
        deadline = time.monotonic() + 30
        while not started and time.monotonic() < deadline:
            time.sleep(0.05)
    assert started == [True]


def test_sfctl_lists_marks_and_tests(monkeypatch: pytest.MonkeyPatch) -> None:
    from tests.unit.test_companion import cli_module

    seen: list[tuple[str, str]] = []
    row = {
        "message": "Drive [E:] gone",
        "action": "plug it in",
        "severity": "error",
        "raised_at": 1_800_000_000.0,
        "resolved_at": None,
        "read": False,
    }

    class _Client:
        async def request(self, method: str, path: str, **kwargs: Any) -> Any:
            seen.append((method, path))
            if path == "notices/test":
                return {"ok": False, "detail": "HTTP 500"}
            if path == "notices/read":
                return {"marked": 2}
            return {"notices": [row], "webhook": {"host": "h", "last_error": "HTTP 500"}}

    monkeypatch.setattr(cli_module, "with_client", lambda work: asyncio.run(work(_Client())))
    runner = CliRunner()
    listed = runner.invoke(cli_module.app, ["notices"])
    assert listed.exit_code == 0 and "* " in listed.output
    assert "Drive [E:] gone" in listed.output and "plug it in" in listed.output
    assert "marked 2" in runner.invoke(cli_module.app, ["notices", "--mark-read"]).output
    assert runner.invoke(cli_module.app, ["notices", "--test"]).exit_code == 1
    assert seen == [("GET", "notices"), ("POST", "notices/read"), ("POST", "notices/test")]


async def test_status_shows_the_inbox_and_marks_it_read(tmp_path: Path) -> None:
    app = build_app(tmp_path, [record(CHAT)], [instance(CHAT)], StubChild())
    app.state.notices.store.raise_(condition(message="The drive is gone."))
    ctx = tabs.GuiContext(config=app.state.config, api_state=app.state)
    async with panel(ctx, status.render) as user:
        await user.should_see("Notices")
        for _ in range(100):
            if "The drive is gone." in all_text(user):
                break
            await asyncio.sleep(0.05)
        assert "The drive is gone." in all_text(user) and "could not be shown" not in all_text(user)
    assert await notices_panel.mark_read(ctx) == 1
    rows, counts = await notices_panel.snapshot(ctx)
    assert counts["unread"] == 0 and notices_panel.heading(counts) == "Notices"

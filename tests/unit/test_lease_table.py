# SPDX-License-Identifier: MIT-0
"""While the table of GPU leases cannot be read, every GPU counts as leased (D111).

With the broker off, observing and deciding: nothing is loaded or leased, what is loaded serves,
holders renew, and the server recovers by itself or by the owner's word.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi.testclient import TestClient

from studioforge.api import app as app_module
from studioforge.api.app import BootStatus, _boot, tell_lease_table
from studioforge.core.leases import DatabaseLeaseStore
from studioforge.errors import StudioForgeError
from tests.fixtures.classic_script import BASE_URL, CHAT, LOOPBACK, make_app
from tests.fixtures.enforce_rig import Machine, machine

DECLARE = "/api/leases/declare-empty"


class Table:
    """The stored leases; ``broken``: they cannot be read or written."""

    broken = False


@pytest.fixture
def table(monkeypatch: pytest.MonkeyPatch) -> Iterator[Table]:
    found = Table()
    for name in ("load", "put", "delete"):
        real = getattr(DatabaseLeaseStore, name)

        def call(store: Any, *args: Any, real: Any = real) -> Any:
            if found.broken:
                raise OSError("disk I/O error")
            return real(store, *args)

        monkeypatch.setattr(DatabaseLeaseStore, name, call)
    yield found


@pytest.fixture(params=["observe", "enforce"])
async def rig(request: Any, tmp_path: Path, table: Table) -> AsyncIterator[Machine]:
    async with machine(tmp_path, mode=request.param) as made:
        yield made


def said_by(rig: Machine) -> dict[str, Any]:
    """The notices that stand, by key."""
    told: dict[str, Any] = {}
    rig.app.state.notices = SimpleNamespace(
        report=lambda found: told.update({found.key: found}), clear=lambda key: told.pop(key, None)
    )
    return told


async def chat(rig: Machine, model: str, who: str = "chat") -> tuple[int, str | None]:
    body = {"model": model, "messages": [{"role": "user", "content": "x"}]}
    reply = await rig.http.post("/v1/chat/completions", json=body, headers=rig.key(who))
    error = reply.json().get("error") or {}
    return reply.status_code, error.get("code")


async def boot_again(
    rig: Machine, monkeypatch: pytest.MonkeyPatch
) -> tuple[asyncio.Task[None], dict[str, Any]]:
    """A restart of which the start has waited long enough for the table."""
    await rig.stop()
    rig.build()
    state = rig.app.state
    state.leases._leases.clear()
    for name in ("LEASES_RETRY_S", "LEASES_START_WAIT_S", "LEASES_CHECK_S"):
        monkeypatch.setattr(app_module, name, 0.05)
    state.registry.scan = lambda: SimpleNamespace(
        added=[], removed=[], unchanged=0, errors=[], duration_s=0.0
    )
    told = said_by(rig)
    state.boot = BootStatus()
    state.boot.leases_pending, state.leases.known = True, False
    state.manager.boot_gate = state.boot.done
    await asyncio.wait_for(_boot(state, start_background=False), 20)
    rig.start()
    return state.leases_watch, told


async def test_unreadable_at_the_start_nothing_touches_a_gpu_until_it_answers(
    rig: Machine, table: Table, monkeypatch: pytest.MonkeyPatch
) -> None:
    held = await rig.hold("painter", [0], model_ids=["m/agent"])
    table.broken = True
    watch, told = await boot_again(rig, monkeypatch)
    try:
        assert told["leases:unreadable"].severity == "error"
        assert await chat(rig, "m/chat") == (503, "leases_unreadable")
        with pytest.raises(StudioForgeError) as refused:
            await rig.manager.load("m/small", source="autoload")
        assert refused.value.code == "leases_unreadable"
        assert rig.supervisor.instances == {}
        painter, admin = rig.key("painter"), rig.key("admin", "admin")
        for method, path in (("GET", ""), ("POST", ""), ("PATCH", f"/{held}")):
            reply = await rig.http.request(
                method, f"/api/leases{path}", json={"holder": "x", "devices": [1]}, headers=painter
            )
            assert (reply.status_code, reply.json()["error"]["code"]) == (503, "leases_unreadable")
            assert reply.headers["retry-after"] == "30"
        assert (await rig.http.get("/api/status", headers=admin)).json()["lease_table"] == (
            "unreadable"
        )
        assert (await rig.state())["lease_table"] == "unreadable"
        assert rig.runtime.mode == "observe" and rig.manager.broker_gate is None
        table.broken = False
        for _ in range(200):
            if not rig.book.blocked:
                break
            await asyncio.sleep(0.02)
        await asyncio.sleep(0.05)
        assert told.get("leases:unreadable") is None
        listed = (await rig.http.get("/api/leases", headers=painter)).json()
        assert [row["id"] for row in listed["leases"]] == [held] and "lease_table" not in listed
        assert (await chat(rig, "m/chat"))[0] == 200
        assert rig.supervisor.instances["m/chat"].plan.devices != [0], "that card is leased"
    finally:
        watch.cancel()


async def test_unreadable_while_running_the_book_stands_and_nothing_new_begins(
    rig: Machine, table: Table
) -> None:
    told = said_by(rig)
    held = await rig.hold("painter", [0])
    left = await rig.hold("translator", [1])
    rig.supervisor.put("m/small", [2])
    await rig.settle()
    table.broken = True
    assert await rig.manager.check_leases() is False
    tell_lease_table(rig.app.state)
    assert "leases:unreadable" in told
    assert await chat(rig, "m/small") == (200, None), "what is loaded serves"
    assert await chat(rig, "m/chat") == (503, "leases_unreadable")
    asked = await rig.ask("video", [3])
    assert (asked.status_code, asked.json()["error"]["code"]) == (503, "leases_unreadable")
    assert (await rig.ask("video", [3], force=True)).status_code == 503
    with pytest.raises(StudioForgeError):
        await rig.manager.grant_lease([3], holder="the-mcp-tool")
    assert (await rig.renew("painter", held)).status_code == 200, "nobody loses a lease by it"
    assert (await rig.release("translator", left)).status_code == 200
    listed = (await rig.http.get("/api/leases", headers=rig.key("painter"))).json()
    assert [row["id"] for row in listed["leases"]] == [held]
    assert listed["lease_table"] == "unreadable"
    table.broken = False
    assert await rig.manager.check_leases() is True
    tell_lease_table(rig.app.state)
    assert told == {}
    stored = [lease.id for lease in rig.book.store.load()]
    assert stored == [held], "the table follows the book: a released lease does not come back"
    assert (await rig.ask("video", [3])).status_code == 200


async def test_a_write_that_fails_on_a_dead_table_is_noticed_at_once(
    rig: Machine, table: Table
) -> None:
    table.broken = True
    assert (await rig.ask("painter", [0])).status_code == 200, "it was not known yet"
    assert rig.book.blocked
    assert (await rig.ask("video", [1])).status_code == 503


async def test_no_ticket_is_granted_while_the_table_is_away(tmp_path: Path, table: Table) -> None:
    async with machine(tmp_path) as rig:
        held = await rig.hold("translator", [0])
        ticket = await rig.ticket("video", [0])
        table.broken = True
        await rig.manager.check_leases()
        await rig.release("translator", held)
        await rig.pass_(120, step=10)
        assert not (await rig.see("video", ticket)).get("done")
        assert rig.book.all() == []
        table.broken = False
        await rig.manager.check_leases()
        for _ in range(60):
            await rig.pass_(10, step=5)
            if rig.book.all():
                break
        assert [lease.devices for lease in rig.book.all()] == [[0]], "it kept its place"


async def test_the_owner_may_declare_it_empty(
    rig: Machine, table: Table, monkeypatch: pytest.MonkeyPatch
) -> None:
    old = await rig.hold("painter", [0])
    admin = rig.key("admin", "admin")
    early = await rig.http.post(DECLARE, json={"confirm": True}, headers=admin)
    assert (early.status_code, early.json()["error"]["code"]) == (409, "leases_readable")
    table.broken = True
    watch, told = await boot_again(rig, monkeypatch)
    try:
        for body, who, status in (
            ({"confirm": True}, rig.key("painter"), 403),
            ({}, admin, 400),
            ({"confirm": True}, admin, 200),
        ):
            reply = await rig.http.post(DECLARE, json=body, headers=who)
            assert reply.status_code == status, reply.text
        assert reply.json() == {"lease_table": "declared_empty", "standing": 0}
        assert told["leases:unreadable"].severity == "warning"
        assert (await chat(rig, "m/chat"))[0] == 200
        new = await rig.hold("video", [1])
        assert (await rig.state())["lease_table"] == "declared_empty"
        table.broken = False
        await rig.manager.check_leases()
        assert rig.book.table == "ok"
        assert [lease.id for lease in rig.book.store.load()] == [new]
        assert rig.book.get(old) is None, "and what was declared over does not come back"
    finally:
        watch.cancel()


def test_it_is_the_same_with_the_broker_off(tmp_path: Path, table: Table) -> None:
    app = make_app(tmp_path, "off")
    assert app.state.broker is None
    body = {"model": CHAT, "messages": [{"role": "user", "content": "x"}]}
    with TestClient(app, client=LOOPBACK, base_url=BASE_URL) as http:
        table.broken = True
        assert http.portal is not None
        assert http.portal.call(app.state.manager.check_leases) is False
        for path, sent in (
            ("/v1/chat/completions", body),
            ("/api/leases", {"holder": "x", "devices": [0]}),
        ):
            reply = http.post(path, json=sent)
            assert (reply.status_code, reply.json()["error"]["code"]) == (503, "leases_unreadable")
            assert reply.headers["retry-after"] == "30"
        assert http.get("/api/status").json()["lease_table"] == "unreadable"
        table.broken = False
        assert http.portal.call(app.state.manager.check_leases) is True
        assert http.post("/api/leases", json={"holder": "x", "devices": [0]}).status_code == 200


def test_every_word_of_the_panel_has_its_state() -> None:
    from studioforge.gui.tabs import lease_table_panel

    assert set(lease_table_panel.WORDS) == {"unreadable", "damaged_rows", "declared_empty"}


# -- a single damaged row ----------------------------------------------------------------------


def damage(rig: Machine, lease_id: str, column: str, value: str = "not json") -> None:
    db = rig.app.state.db.connect()
    db.execute(f"UPDATE gpu_leases SET {column} = ? WHERE id = ?", (value, lease_id))
    db.commit()


@pytest.mark.parametrize(
    ("column", "value"), [("model_ids_json", "not json"), ("created_at", "yesterday")]
)
async def test_a_damaged_row_keeps_its_cards_and_only_those(
    rig: Machine, monkeypatch: pytest.MonkeyPatch, column: str, value: str
) -> None:
    good = await rig.hold("translator", [1])
    bad = await rig.hold("painter", [0], idle_ttl_s=60)
    damage(rig, bad, column, value)
    watch, told = await boot_again(rig, monkeypatch)
    try:
        await rig.settle()
        assert rig.runtime.mode == rig.mode, "the broker decides as it was told to"
        assert bad in told["leases:unreadable"].message
        for force in (False, True):
            asked = await rig.ask("video", [0], priority=1, force=force)
            error = asked.json()["error"]
            assert asked.status_code == 409 and f"damaged lease row {bad}" in error["message"]
        blocked = rig.book.blocked_for("m/chat")
        assert 0 in blocked, "what the planner may not use"
        assert f"damaged lease row {bad}" in str(rig.manager.planner._lease_lines(blocked))
        assert (await rig.ask("video", [2])).status_code == 200, "other cards work"
        assert (await chat(rig, "m/chat"))[0] == 200
        assert rig.supervisor.instances["m/chat"].plan.devices == [3]
        assert (await rig.state())["lease_table"] == "damaged_rows"
        await rig.pass_(4000, step=100)
        assert rig.book.get(bad) is not None, "nobody can say when it ends"
        assert "unknown" not in str((await rig.state()).get("unmatched_labels"))
        reply = await rig.http.post(
            DECLARE, json={"confirm": True}, headers=rig.key("admin", "admin")
        )
        assert reply.json()["lease_table"] == "ok"
        assert "leases:unreadable" not in told
        assert rig.book.get(bad) is None and bad not in {x.id for x in rig.book.store.load()}
        assert rig.book.store.damaged == {}
        assert (await rig.ask("video", [0])).status_code == 200
        assert good not in rig.book.damaged
    finally:
        watch.cancel()


@pytest.mark.parametrize("value", ["not json", "[]", '["0"]', "[77]"])
async def test_a_damaged_row_whose_cards_cannot_be_read_blocks_them_all(
    rig: Machine, monkeypatch: pytest.MonkeyPatch, value: str
) -> None:
    good = await rig.hold("translator", [1])
    bad = await rig.hold("painter", [0])
    damage(rig, bad, "devices_json", value)
    damage(rig, bad, "model_ids_json")
    watch, told = await boot_again(rig, monkeypatch)
    try:
        assert told["leases:unreadable"].severity == "error"
        assert await chat(rig, "m/chat") == (503, "leases_unreadable")
        asked = await rig.ask("video", [2])
        assert asked.status_code == 503 and bad in asked.json()["error"]["message"]
        assert (await rig.renew("translator", good)).status_code == 200, "that one is known"
        assert (await rig.renew("painter", bad)).status_code == 503, "not 404: it has not ended"
        assert (await rig.state())["lease_table"] == "unreadable"
        reply = await rig.http.post(
            DECLARE, json={"confirm": True}, headers=rig.key("admin", "admin")
        )
        assert reply.json() == {"lease_table": "ok", "standing": 1}
        assert (await rig.ask("video", [2])).status_code == 200
        assert rig.book.store.load() and rig.book.store.damaged == {}
    finally:
        watch.cancel()


@pytest.mark.parametrize("column", ["devices_json", "model_ids_json"])
async def test_a_row_mended_by_hand_comes_back_by_itself(
    rig: Machine, monkeypatch: pytest.MonkeyPatch, column: str
) -> None:
    bad = await rig.hold("painter", [0])
    damage(rig, bad, column)
    watch, told = await boot_again(rig, monkeypatch)
    try:
        assert rig.book.table != "ok"
        damage(rig, bad, column, "[0]" if column == "devices_json" else "[]")
        for _ in range(100):
            await asyncio.sleep(0.02)
            if not told:
                break
        assert rig.book.table == "ok" and told == {}
        lease = rig.book.get(bad)
        assert lease is not None and (lease.holder, lease.devices) == ("painter", [0])
    finally:
        watch.cancel()

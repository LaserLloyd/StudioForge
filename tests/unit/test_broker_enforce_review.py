# SPDX-License-Identifier: MIT-0
"""The way in and the way out, clients that go away, and a store that does not answer (D111, D112).

Most of these failed on one of the builds that the independent reviews of 2026-12-24 looked at; the
others hold still what must not change with the fixes.
"""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import AsyncIterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import anyio.to_thread
import httpx
import pytest

from studioforge.api import app as app_module
from studioforge.api.app import BootStatus, _boot
from studioforge.broker.model import (
    AskToVacate,
    Caller,
    EndLease,
    RestoreResident,
    ShrinkLease,
    UnloadResident,
)
from studioforge.config import Config
from studioforge.core.broker_gate import CURRENT_CALL, CallNote
from studioforge.core.leases import DatabaseLeaseStore
from studioforge.errors import InsufficientVramError, ModelBusyError
from tests.fixtures.enforce_rig import BASE, Machine, machine

VACATE = {"vacate_url": "http://127.0.0.1:9/vacate"}


@pytest.fixture
async def rig(tmp_path: Path) -> AsyncIterator[Machine]:
    async with machine(tmp_path) as made:
        yield made


async def patch_mode(rig: Machine, mode: str, **more: Any) -> httpx.Response:
    return await rig.http.patch(
        "/api/config", json={"broker.mode": mode, **more}, headers=rig.key("admin", "admin")
    )


def no_saving(monkeypatch: pytest.MonkeyPatch) -> None:
    def full(*_a: Any, **_k: Any) -> None:
        raise OSError("no space left on the disk")

    monkeypatch.setattr(Config, "save", full)


# -- the way out (M5) ---------------------------------------------------------------------------


async def test_the_way_out_does_not_need_the_disk(
    rig: Machine, monkeypatch: pytest.MonkeyPatch
) -> None:
    no_saving(monkeypatch)
    try:
        reply = await patch_mode(rig, "observe")
        assert reply.status_code >= 400
    except OSError:
        pass  # what the disk said; a served app makes a 500 of it
    assert (rig.runtime.mode, rig.manager.broker_gate) == ("observe", None)
    assert rig.runtime.held_back == "switched_off", "and a restart does not switch it on again"


async def test_the_way_out_does_not_need_the_rest_of_the_change_to_be_valid(rig: Machine) -> None:
    reply = await patch_mode(rig, "observe", **{"server.port": "nonsense"})
    assert reply.status_code >= 400
    assert (rig.runtime.mode, rig.manager.broker_gate) == ("observe", None)


async def test_after_an_ordinary_switch_off_nothing_is_held_back(rig: Machine) -> None:
    assert (await patch_mode(rig, "observe")).status_code == 200
    assert (rig.runtime.mode, rig.runtime.held_back) == ("observe", None)


# -- the way in (M6) ----------------------------------------------------------------------------


async def test_a_failed_switch_to_enforce_leaves_everything_as_it_was(tmp_path: Path) -> None:
    async with machine(tmp_path, mode="observe") as rig:
        rig.runtime.stopped_because = "hangs"
        reply = await patch_mode(rig, "enforce")
        assert (reply.status_code, reply.json()["error"]["code"]) == (503, "broker_not_ready")
        assert rig.runtime.mode == "observe" and rig.manager.broker_gate is None
        assert rig.app.state.config.broker.mode == "observe"
        saved = [f.read_text("utf-8") for f in rig.folder.rglob("config.yaml")]
        assert saved and all("mode: enforce" not in text for text in saved), "the next start"


async def test_a_switch_that_finds_the_lock_taken_does_not_come_true_later(tmp_path: Path) -> None:
    import threading

    async with machine(tmp_path, mode="observe") as rig:
        rig.runtime.held_back = "unclean_stop"
        held, release = threading.Event(), threading.Event()

        def stuck() -> None:
            with rig.runtime.service.changed:
                held.set()
                release.wait(30)

        threading.Thread(target=stuck, daemon=True).start()
        held.wait(5)
        try:
            reply = await patch_mode(rig, "enforce")
        finally:
            release.set()
        assert reply.status_code == 503
        assert not rig.runtime.deciding
        await rig.settle()
        await asyncio.sleep(0.1)
        assert rig.runtime.service.broker._settling(rig.runtime.service.clock.now()) is None
        assert (rig.runtime.mode, rig.runtime.held_back) == ("observe", "unclean_stop")


# -- reading and writing (M7) -------------------------------------------------------------------


async def test_a_cut_lease_makes_only_its_own_holder_ask_the_broker(
    rig: Machine, monkeypatch: pytest.MonkeyPatch
) -> None:
    await rig.hold("painter", [0], client_capabilities=["preempt_notice"])
    await rig.ticket("video", [0], priority=1)
    await rig.pass_(120)
    assert any(x.phase == "preempted" for x in rig.runtime.service.broker.leases.values())
    asked: list[Any] = []
    real = rig.runtime.check_call

    async def counted(caller: Any, *rest: Any) -> Any:
        asked.append(caller.label)
        return await real(caller, *rest)

    monkeypatch.setattr(rig.runtime, "check_call", counted)
    body = {"model": "m/small", "messages": [{"role": "user", "content": "x"}]}
    for who in ("chat", "translator"):
        reply = await rig.http.post("/v1/chat/completions", json=body, headers=rig.key(who))
        assert reply.status_code == 200, reply.text
    assert asked == []


async def test_a_question_saves_nothing(rig: Machine, monkeypatch: pytest.MonkeyPatch) -> None:
    await rig.settle()
    saves: list[Any] = []
    real = rig.runtime.service._settle
    monkeypatch.setattr(rig.runtime.service, "_settle", lambda: saves.append(1) or real())
    assert rig.runtime.service.read(lambda broker: broker.memory.level) == "ok"
    assert saves == []


# -- a client that goes away (M8) ---------------------------------------------------------------


async def test_a_repeat_after_a_lost_connection_is_not_in_progress_for_ever(
    rig: Machine, monkeypatch: pytest.MonkeyPatch
) -> None:
    headers = {**rig.key("painter"), "Idempotency-Key": "k-1"}
    body = {"holder": "painter", "devices": [0]}
    real, begun = rig.manager.grant_lease, asyncio.Event()

    async def slow(*args: Any, **more: Any) -> Any:
        begun.set()
        await asyncio.sleep(30)
        return await real(*args, **more)

    monkeypatch.setattr(rig.manager, "grant_lease", slow)
    call = asyncio.create_task(rig.http.post("/api/leases", json=body, headers=headers))
    await asyncio.wait_for(begun.wait(), 10)
    call.cancel()
    await asyncio.gather(call, return_exceptions=True)
    monkeypatch.setattr(rig.manager, "grant_lease", real)
    again = await rig.http.post("/api/leases", json=body, headers=headers)
    assert again.status_code == 200, again.text


# -- the leases of before the restart -----------------------------------------------------------


async def test_leases_that_cannot_be_read_never_look_like_none(
    rig: Machine, monkeypatch: pytest.MonkeyPatch
) -> None:
    held = await rig.hold("painter", [0], model_ids=["m/agent"])
    await rig.crash()
    rig.build()
    state = rig.app.state
    state.leases._leases.clear()
    real, broken = DatabaseLeaseStore.load, True

    def load(store: DatabaseLeaseStore) -> Any:
        if broken:
            raise OSError("the database is locked")
        return real(store)

    monkeypatch.setattr(DatabaseLeaseStore, "load", load)
    monkeypatch.setattr(app_module, "LEASES_RETRY_S", 0.02)
    monkeypatch.setattr(app_module, "SCAN_WAIT_S", 0.05)
    state.config.gateway.load_timeout_s = 1
    state.registry.scan = lambda: SimpleNamespace(
        added=[], removed=[], unchanged=0, errors=[], duration_s=0.0
    )
    state.boot = BootStatus()
    state.boot.leases_pending = True
    state.manager.boot_gate = state.boot.done
    state.leases.readable = False
    boot = asyncio.create_task(_boot(state, start_background=False))
    try:
        await asyncio.sleep(0.2)
        listed = await rig.http.get("/api/leases", headers=rig.key("painter"))
        assert (listed.status_code, listed.json()["error"]["code"]) == (503, "server_starting")
        with pytest.raises(ModelBusyError) as refused:
            await state.manager.ensure_loaded("m/chat")
        assert refused.value.code == "server_starting", "its card may be leased"
        broken = False
        await asyncio.wait_for(state.boot.scanned.wait(), 10)
        listed = await rig.http.get("/api/leases", headers=rig.key("painter"))
        assert [row["id"] for row in listed.json()["leases"]] == [held]
        assert state.leases.readable
    finally:
        boot.cancel()
        await asyncio.gather(boot, return_exceptions=True)
        rig.start()


# -- a benchmark's model (B1): the paths beside the scheduler --------------------------------------


async def test_a_model_newer_than_the_picture_is_not_evicted_by_a_load(rig: Machine) -> None:
    await rig.settle()
    for card in (0, 1):  # no round has seen them
        rig.supervisor.put("m/bench" if card else "m/bench:2", [card], loaded_by_client="bench")
    gate = rig.runtime.gate
    assert gate.keeps("m/bench", 1) and gate.keeps("m/bench:2", 3)
    assert not gate.keeps("m/chat", 1)


async def test_a_lease_that_names_a_benchmarks_model_does_not_take_it_down(rig: Machine) -> None:
    rig.supervisor.put("m/bench", [0], loaded_by_client="bench")
    await rig.settle()
    lease = await rig.hold("painter", [0], model_ids=["m/bench"])
    await rig.settle()
    assert (await rig.release("painter", lease)).status_code == 200
    await rig.settle()
    assert "m/bench" in rig.supervisor.instances


# -- why something went (design) ----------------------------------------------------------------


async def test_the_eviction_list_names_the_decision(rig: Machine) -> None:
    rig.supervisor.put("m/small", [0], priority=3)
    await rig.settle()
    await rig.ticket("video", [0], priority=1)
    await rig.pass_(30)
    (row,) = [e for e in rig.manager.evictions() if e["evicted"] == "m/small"]
    decisions = await rig.decisions()
    (why,) = [d for d in decisions if d.get("ref") == row["decision"]]
    assert (why["kind"], why["rule"], why["tenant"]) == ("unload", "higher_priority", "video")


# -- the last look before an unload -------------------------------------------------------------


async def test_a_call_let_in_just_before_an_unload_is_seen(rig: Machine) -> None:
    rig.supervisor.put("m/small", [0], priority=3)
    await rig.settle()
    await rig.ticket("video", [0], priority=1)
    seen_going = False
    for _ in range(40):
        rig.clock.pass_(1)
        await asyncio.to_thread(rig.runtime.round)
        for _ in range(4):
            await asyncio.sleep(0)
        if "m/small" in rig.runtime.gate.going:
            seen_going = True
            request = rig.supervisor.mark_request_start("m/small")
            rig.supervisor.instances["m/small"].in_flight[-1].priority = 1
            break
    assert seen_going
    await asyncio.sleep(0.2)
    assert rig.supervisor.stopped == [], "a person's answer began in that moment"
    rig.supervisor.mark_request_end("m/small", request_id=request)


async def test_a_class_1_answer_on_a_cut_leases_instance_outlives_a_switch_off(
    rig: Machine,
) -> None:
    asked = {"instances": [{"model": "m/agent"}], "client_capabilities": ["preempt_notice"]}
    held = (await rig.ask("painter", [0], prefer=True, **asked)).json()["id"]
    await rig.quiet()
    (instance,) = rig.book.get(held).instances
    rig.supervisor.put(instance.id, [0], priority=3)
    request = rig.supervisor.mark_request_start(instance.id)
    rig.supervisor.instances[instance.id].in_flight[-1].priority = 1
    await rig.ticket("video", [0], priority=1)
    await rig.pass_(200)
    assert rig.book.get(held) is None, "the lease has been cut"
    assert rig.supervisor.stopped == [], "its unload waits for the answer"
    await rig.switch("observe")
    await asyncio.sleep(0.6)
    assert rig.supervisor.stopped == [], "and goes on waiting"
    rig.supervisor.mark_request_end(instance.id, request_id=request)
    for _ in range(200):
        if rig.supervisor.stopped:
            break
        await asyncio.sleep(0.02)
    assert rig.supervisor.stopped == [(instance.id, None)]


# -- old clients while a place is kept for them ---------------------------------------------------


async def test_an_old_client_reads_todays_answers_while_room_is_made_for_it(
    tmp_path: Path,
) -> None:
    """The recording (test_classic_recorded.py) with a stand-in that acts."""
    got: dict[str, list[tuple[int, str]]] = {}
    for mode in ("observe", "enforce"):
        async with machine(tmp_path / mode, mode=mode) as rig:
            rig.supervisor.put("m/agent", [0], priority=3)
            rig.supervisor.mark_request_start("m/agent")
            await rig.settle()
            answers = []
            for _ in range(3):
                reply = await rig.ask("video", [0], priority=1)
                answers.append((reply.status_code, json.dumps(reply.json(), sort_keys=True)))
                await rig.pass_(10)
            got[mode] = answers
            places = [r for r in rig.runtime.service.broker.requests.values() if r.stand_in]
            assert bool(places) is (mode == "enforce")
    assert got["enforce"] == got["observe"]
    assert 200 not in {status for status, _ in got["enforce"]}


async def test_the_locked_out_reader_hears_so(
    rig: Machine, monkeypatch: pytest.MonkeyPatch
) -> None:
    import threading

    from studioforge.broker import service

    monkeypatch.setattr(service, "LOCK_WAIT_S", 0.2)
    held, release = threading.Event(), threading.Event()

    def stuck() -> None:
        with rig.runtime.service.changed:
            held.set()
            release.wait(30)

    threading.Thread(target=stuck, daemon=True).start()
    held.wait(5)
    began = time.monotonic()
    try:
        reply = await rig.http.get(f"{BASE}/state", headers=rig.key("painter"))
    finally:
        release.set()
    assert time.monotonic() - began < 10
    assert (reply.status_code, reply.json()["code"]) == (503, "broker_not_ready")


# -- half switched (second review) ----------------------------------------------------------------


@pytest.mark.parametrize("through", ["the runtime", "the route"])
async def test_a_switch_whose_caller_goes_away_is_made_whole_and_can_be_undone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, through: str
) -> None:
    async with machine(tmp_path, mode="observe") as rig:
        runtime = rig.runtime
        real, in_thread = runtime._step_up_locked, asyncio.Event()
        loop = asyncio.get_running_loop()

        def slow(hands: Any) -> bool:
            loop.call_soon_threadsafe(in_thread.set)
            time.sleep(0.2)
            return real(hands)

        monkeypatch.setattr(runtime, "_step_up_locked", slow)
        work = patch_mode(rig, "enforce") if through == "the route" else runtime.switch("enforce")
        task = asyncio.ensure_future(work)
        await asyncio.wait_for(in_thread.wait(), 5)
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        for _ in range(100):
            if rig.manager.broker_gate is not None:
                break
            await asyncio.sleep(0.02)
        assert (runtime.mode, (await rig.state())["mode"]) == ("enforce", "enforce")
        assert rig.manager.broker_gate is not None and rig.manager.planner.keeps is not None
        hands = runtime.service._hands
        assert (await patch_mode(rig, "observe")).status_code == 200
        assert runtime.service._hands is not hands and hands._over
        assert (runtime.mode, (await rig.state())["mode"]) == ("observe", "observe")
        assert not runtime.deciding and rig.manager.broker_gate is None


async def test_a_switch_that_fails_after_the_takeover_leaves_nothing_behind(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async with machine(tmp_path, mode="observe") as rig:

        def broken() -> None:
            raise RuntimeError("a bug")

        monkeypatch.setattr(rig.runtime, "_open_the_gate", broken)
        assert (await patch_mode(rig, "enforce")).status_code == 503
        assert not rig.runtime.deciding and (await rig.state())["mode"] == "observe"
        assert type(rig.runtime.service._hands).__name__ == "_Watcher"


async def test_nothing_that_was_ordered_is_done_after_the_off_switch(rig: Machine) -> None:
    lease = await rig.hold("painter", [0], model_ids=["m/agent"], **VACATE)
    rig.supervisor.put("m/agent", [0])
    rig.supervisor.put("m/small", [1])
    await rig.settle()
    hands = rig.runtime._hands
    assert hands is not None
    for effect in (
        EndLease(lease, (0,), True, "preempted"),
        ShrinkLease(lease, ()),
        AskToVacate(lease, (0,), "video", 1, 180.0),
        UnloadResident("m/small", (1,), True, "higher_priority", 1),
    ):
        hands.act(effect)  # on its way to the loop when the switch is thrown
    rig.runtime._classic_again()
    await asyncio.sleep(0.2)
    await hands.idle()
    assert rig.book.get(lease) is not None and rig.supervisor.stopped == []
    assert rig.vacates == []


# -- the broker's own restore (second review) ------------------------------------------------------


async def test_a_restore_is_loaded_in_nobodys_name(
    rig: Machine, monkeypatch: pytest.MonkeyPatch
) -> None:
    hands = rig.runtime._hands
    assert hands is not None
    hands._shapes["m/small"] = ({}, 2)
    seen: list[Any] = []

    async def load(_model_id: str, **how: Any) -> None:
        seen.append((how.get("source"), CURRENT_CALL.get()))
        raise RuntimeError("far enough")

    monkeypatch.setattr(rig.manager, "load", load)
    token = CURRENT_CALL.set(CallNote(Caller("key:somebody", "inference", "chat")))
    try:
        await anyio.to_thread.run_sync(hands.act, RestoreResident("m/small", (0,)))
    finally:
        CURRENT_CALL.reset(token)
    await asyncio.sleep(0.05)
    await hands.idle()
    assert seen == [("broker-restore", None)]
    assert list(rig.runtime._not_back) == ["m/small"], "and its card is free again"


async def test_no_room_is_made_for_a_load_that_nobody_asked_for(rig: Machine) -> None:
    asked: list[Any] = []

    async def ask_room(*args: Any, **_more: Any) -> None:
        asked.append(args)

    gate = rig.runtime.gate
    gate._ask_room = ask_room
    error = InsufficientVramError("no room", details={"required_bytes": 10 * 1024**3})
    token = CURRENT_CALL.set(CallNote(Caller("key:somebody", "inference", "chat")))
    try:
        for source in ("broker-restore", "autoload", "api"):
            with gate.placing("m/small", 1, source):
                await gate.make_room("m/small", 1, error, devices=None)
    finally:
        CURRENT_CALL.reset(token)
    assert len(asked) == 1


# -- consent by default (second review) ------------------------------------------------------------


async def test_a_program_that_no_row_describes_keeps_its_model(rig: Machine) -> None:
    rig.supervisor.put("m/bench", [0], loaded_by_client="study-x")
    rig.supervisor.put("m/agent", [1], loaded_by_client="100.64.0.7")
    await rig.settle()
    gate = rig.runtime.gate
    assert gate.keeps("m/bench", 1), "a label nobody described"
    assert not gate.keeps("m/agent", 1), "an address says nothing about a program"
    await rig.ticket("video", [0], priority=1)
    await rig.pass_(2000, step=50)
    assert ("m/bench", None) not in rig.supervisor.stopped
    token = CURRENT_CALL.set(CallNote(Caller("key:general", "inference", "study-x")))
    try:
        assert not gate.keeps("m/bench", 3), "its own program may"
    finally:
        CURRENT_CALL.reset(token)


async def test_a_benchmarks_running_request_protects_the_model_it_is_on(rig: Machine) -> None:
    rig.supervisor.put("m/agent", [0], loaded_by_client="painter")
    request = rig.supervisor.mark_request_start("m/agent", client="bench")
    rig.supervisor.instances["m/agent"].in_flight[-1].priority = 3
    await rig.settle()
    await rig.ticket("video", [0], priority=1)
    await rig.pass_(200, step=20)
    assert rig.supervisor.stopped == []
    rig.supervisor.mark_request_end("m/agent", request_id=request)
    await rig.pass_(60)
    assert [name for name, _ in rig.supervisor.stopped] == ["m/agent"]


# -- the owner hears of it (second review) ---------------------------------------------------------


async def test_the_owner_is_told_when_a_person_waits_behind_a_benchmark(rig: Machine) -> None:
    told: dict[str, Any] = {}
    rig.runtime._state.notices = SimpleNamespace(
        report=lambda found: told.update({found.key: found}), clear=lambda key: told.pop(key, None)
    )
    rig.supervisor.put("m/bench", [0], loaded_by_client="bench", ttl_s=2400)
    await rig.settle()
    ticket = await rig.ticket("video", [0], priority=1)
    await rig.pass_(500, step=50)
    assert told == {}
    await rig.pass_(300, step=50)
    (notice,) = told.values()
    for word in ("video", "m/bench", "loaded by bench", "2400 s"):
        assert word in notice.message
    seen = await rig.see("video", ticket)
    (why,) = seen["metadata"]["blocked_by"]
    assert why["code"] == "resident_protected" and why["until_in_s"] > 0
    assert "m/bench" not in str(seen), "whoever waits is not told what others run"
    rig.supervisor.instances.pop("m/bench")
    await rig.pass_(400, step=50)
    assert told == {}


# -- one number for host memory (second review) ----------------------------------------------------


async def test_the_broker_keeps_free_what_the_load_check_keeps_free(rig: Machine) -> None:
    limits = rig.runtime.policy.limits
    assert limits.host_reserve_gib == rig.app.state.config.planner.min_commit_free_gb == 4.0
    rig.app.state.config.planner.min_commit_free_gb = 12.0
    await rig.round()
    limits = rig.runtime.policy.limits
    assert (limits.host_reserve_gib, limits.host_short_gib) == (12.0, 4.0)


# -- a lease table that stays unreadable (second review) -------------------------------------------


async def test_a_lease_table_that_stays_unreadable_does_not_keep_the_server_down(
    rig: Machine, monkeypatch: pytest.MonkeyPatch
) -> None:
    held = await rig.hold("painter", [0], model_ids=["m/agent"])
    await rig.stop()
    rig.build()
    state = rig.app.state
    state.leases._leases.clear()
    real, broken = DatabaseLeaseStore.load, True

    def load(store: DatabaseLeaseStore) -> Any:
        if broken:
            raise OSError("the database is locked")
        return real(store)

    monkeypatch.setattr(DatabaseLeaseStore, "load", load)
    for name in ("LEASES_RETRY_S", "LEASES_RETRY_LATER_S", "LEASES_GIVE_UP_S"):
        monkeypatch.setattr(app_module, name, 0.05)
    told: dict[str, Any] = {}
    state.notices = rig.runtime._state.notices = SimpleNamespace(
        report=lambda found: told.update({found.key: found}), clear=lambda key: told.pop(key, None)
    )
    state.registry.scan = lambda: SimpleNamespace(
        added=[], removed=[], unchanged=0, errors=[], duration_s=0.0
    )
    state.boot = BootStatus()
    state.boot.leases_pending = True
    state.manager.boot_gate = state.boot.done
    state.leases.readable = False
    await asyncio.wait_for(_boot(state, start_background=False), 20)
    try:
        assert state.boot.ready and told["leases:unreadable"].severity == "error"
        for call in ("get", "post"):
            reply = await rig.http.request(
                call, "/api/leases", json={"holder": "x", "devices": [0]}, headers=rig.key("video")
            )
            assert reply.status_code == 503, "still unknown, not empty"
        await state.manager._await_boot()  # and models load
        status = (await rig.http.get("/api/status", headers=rig.key("admin", "admin"))).json()
        assert status["leases_unreadable"] is True
        rig.start()
        assert (rig.runtime.mode, rig.runtime.held_back) == ("observe", "leases_unreadable")
        assert (await patch_mode(rig, "enforce")).status_code == 503
        broken = False
        await asyncio.wait_for(state.leases_later, 10)
        listed = await rig.http.get("/api/leases", headers=rig.key("painter"))
        assert [row["id"] for row in listed.json()["leases"]] == [held]
        assert told == {}
    finally:
        state.leases_later.cancel()

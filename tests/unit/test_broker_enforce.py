# SPDX-License-Identifier: MIT-0
"""The enforcing broker on a whole (pretend) server: what each side sees, step by step (D112)."""

from __future__ import annotations

import asyncio
import sqlite3
import threading
import time
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import pytest

from studioforge.core import broker_runtime
from studioforge.core.broker_runtime import DB_FILE, MAX_FAILURES
from tests.fixtures.enforce_rig import BASE, Machine, machine, policy


@pytest.fixture
async def rig(tmp_path: Path) -> AsyncIterator[Machine]:
    async with machine(tmp_path) as made:
        yield made


async def test_a_ticket_waits_and_gets_the_card_when_it_is_free(rig: Machine) -> None:
    held = await rig.hold("painter", [0])
    ticket = await rig.ticket("video", [0])
    assert (await rig.see("video", ticket))["metadata"]["phase"] == "queued"
    await rig.release("painter", held)
    await rig.pass_(70)  # an old client may come back for its next step first
    seen = await rig.see("video", ticket)
    assert seen["metadata"]["phase"] == "granted", seen
    lease_id = seen["response"]["lease"]["id"]
    assert rig.book.get(lease_id).devices == [0], "it is in the lease book, like every lease"
    assert (await rig.renew("video", lease_id)).json()["phase"] == "active"


async def test_a_classic_better_class_moves_a_busy_background_model(rig: Machine) -> None:
    rig.supervisor.put("m/bench", [0], priority=3)
    rig.supervisor.mark_request_start("m/bench", client="painter")
    await rig.settle()
    first = await rig.ask("video", [0], priority=1)
    assert (first.status_code, first.json()["error"]["code"]) == (503, "model_busy")
    await rig.quiet()
    held_off = await rig.http.post(
        "/v1/chat/completions",
        json={"model": "m/bench", "messages": [{"role": "user", "content": "x"}]},
        headers=rig.key("painter"),
    )
    assert (held_off.status_code, held_off.json()["error"]["code"]) == (503, "priority_hold")
    await rig.pass_(20)
    assert "m/bench" in rig.supervisor.instances, "inside its grace"
    await rig.ask("video", [0], priority=1)
    await rig.pass_(30)
    await rig.settle()
    assert rig.supervisor.stopped == [("m/bench", 3)]
    assert (await rig.ask("painter", [0])).json()["error"]["studioforge"]["code"] == "queued_ahead"
    held = await rig.ask("video", [0], priority=1)
    assert held.status_code == 200, held.text
    await rig.release("video", held.json()["id"])
    await rig.pass_(300)
    await rig.settle()
    assert "m/bench" in rig.supervisor.instances, "it came back as it was"


VACATE = {"vacate_url": "http://127.0.0.1:9/vacate"}


def code_of(reply: Any) -> tuple[int, str | None, str | None]:
    error = reply.json()["error"]
    return reply.status_code, error["code"], (error.get("studioforge") or {}).get("code")


async def chat(rig: Machine, who: str, model: str) -> Any:
    """One chat request as far as the broker is concerned: admission only (no engine here)."""
    return await rig.http.post(
        "/v1/chat/completions",
        json={"model": model, "messages": [{"role": "user", "content": "x"}], "stream": False},
        headers=rig.key(who),
    )


def answering(rig: Machine, model: str, priority: int | None) -> str:
    """A request in flight of this class. Returns its id."""
    request_id = rig.supervisor.mark_request_start(model) or ""
    rig.supervisor.instances[model].in_flight[-1].priority = priority
    return request_id


# -- who is never moved ------------------------------------------------------------------------


async def test_an_answer_for_a_person_is_never_cut(rig: Machine) -> None:
    """A background model that a person's program uses counts as that person's."""
    rig.supervisor.put("m/bench", [0], priority=3)
    request = answering(rig, "m/bench", 1)
    await rig.settle()
    ticket = await rig.ticket("video", [0], priority=1)
    await rig.pass_(400)
    assert (await rig.see("video", ticket))["metadata"]["phase"] == "queued"
    assert rig.supervisor.stopped == []
    rig.supervisor.mark_request_end("m/bench", request_id=request)
    await rig.settle()
    assert (await rig.see("video", ticket))["metadata"]["phase"] == "granted"


async def test_a_person_who_starts_to_use_a_draining_model_saves_it(rig: Machine) -> None:
    rig.supervisor.put("m/bench", [0], priority=3)
    answering(rig, "m/bench", 3)
    await rig.settle()
    await rig.ticket("video", [0], priority=1)
    assert rig.runtime.gate.outlook().draining == {"m/bench": 1}
    answering(rig, "m/bench", 1)
    await rig.settle()
    assert rig.runtime.gate.outlook().draining == {}
    await rig.pass_(100)
    assert rig.supervisor.stopped == []


async def test_a_deadline_that_meets_a_new_answer_for_a_person_does_not_cut_it(
    rig: Machine,
) -> None:
    """Between the last measurement and the unload: the hands look once more."""
    rig.supervisor.put("m/bench", [0], priority=3)
    answering(rig, "m/bench", 3)
    await rig.settle()
    await rig.ticket("video", [0], priority=1)
    await rig.pass_(40)
    real = rig.runtime._reader.read

    def and_then_a_person_calls(*args: Any) -> Any:
        found = real(*args)
        answering(rig, "m/bench", 1)
        rig.runtime._reader.read = real  # type: ignore[method-assign]
        return found

    rig.runtime._reader.read = and_then_a_person_calls  # type: ignore[method-assign]
    await rig.pass_(10, step=10)
    await rig.settle()
    assert rig.supervisor.stopped == []


@pytest.mark.parametrize("force", [False, True])
async def test_a_chat_models_half_hour_is_respected_and_then_ends(
    rig: Machine, force: bool
) -> None:
    rig.supervisor.put("m/chat", [0], priority=1, loaded_by_client="chat")
    await rig.settle()
    asked = await rig.ask("video", [0], priority=1, force=force)
    assert code_of(asked) == (409, "lease_conflict", "resident_outranks")
    ticket = await rig.ticket("video", [0], priority=1)
    for _ in range(3):
        await rig.pass_(570, step=30)
        assert "m/chat" in rig.supervisor.instances
        assert (await rig.see("video", ticket))["metadata"]["phase"] == "queued"
    await rig.pass_(200, step=50)
    assert "m/chat" not in rig.supervisor.instances
    assert (await rig.see("video", ticket))["metadata"]["phase"] == "granted"


async def test_a_pinned_model_stays_whoever_asks(rig: Machine) -> None:
    rig.supervisor.put("m/pinned", [0], ttl_s=0)
    await rig.settle()
    ticket = await rig.ticket("video", [0], priority=1)
    await rig.pass_(600, step=50)
    seen = await rig.see("video", ticket)
    assert {b["code"] for b in seen["metadata"]["blocked_by"]} == {"resident_pinned"}
    assert "m/pinned" in rig.supervisor.instances


async def test_a_benchmark_that_did_not_opt_in_keeps_its_lease(rig: Machine) -> None:
    held = await rig.hold("bench", [0], model_ids=["m/bench"], **VACATE)
    rig.supervisor.put("m/bench", [0])
    await rig.settle()
    ticket = await rig.ticket("video", [0], priority=1)
    await rig.pass_(600, step=20)
    assert rig.book.get(held) is not None and rig.supervisor.stopped == []
    assert (await rig.see("video", ticket))["metadata"]["phase"] == "queued"
    assert rig.vacates, "but it was asked"


# -- who is moved, and how ---------------------------------------------------------------------


async def test_a_holder_that_ignores_the_request_loses_the_lease_after_the_whole_window(
    rig: Machine,
) -> None:
    held = await rig.hold("translator", [0], model_ids=["m/agent"], **VACATE)
    rig.supervisor.put("m/agent", [0])
    await rig.settle()
    first = await rig.ask("video", [0], priority=1)
    assert first.json()["error"]["code"] == "lease_vacating", "the answer it always was"
    for _ in range(8):
        await rig.pass_(20)
        again = await rig.ask("video", [0], priority=1)
        assert again.status_code == 409
        assert rig.book.get(held) is not None, "inside the window"
    assert len(rig.vacates) == 1, "asked once, by whoever came first"
    await rig.pass_(40)
    await rig.settle()
    assert rig.book.get(held) is None and "m/agent" not in rig.supervisor.instances
    taken = await rig.ask("video", [0], priority=1)
    assert taken.status_code == 200, taken.text
    late = await chat(rig, "translator", "m/agent")
    assert (late.status_code, late.json()["error"]["code"]) == (503, "priority_hold")
    assert late.headers["retry-after"], "a code that its client has always known"
    await rig.release("video", taken.json()["id"])
    await rig.settle()
    back = await chat(rig, "translator", "m/agent")
    assert back.status_code == 200, "the reason has gone: it may come back"


async def test_a_lease_that_opted_in_gets_notice_grace_and_a_place_in_the_queue(
    rig: Machine,
) -> None:
    held = await rig.hold(
        "painter",
        [0],
        client_capabilities=["preempt_notice"],
        termination_grace_period_seconds=30,
        job_id="j1",
    )
    ticket = await rig.ticket("video", [0], priority=1)
    notice = (await rig.renew("painter", held)).json()["preemption"]
    assert notice["at_deadline"] == "forced" and notice["deadline_in_s"] == pytest.approx(30, abs=1)
    await rig.pass_(25)
    assert rig.book.get(held) is not None
    await rig.pass_(10)
    await rig.settle()
    ended = await rig.renew("painter", held)
    assert (ended.status_code, ended.json()["error"]["code"]) == (503, "preempted")
    successor = ended.json()["error"]["studioforge"]["successor_request"]
    lease = (await rig.see("video", ticket))["response"]["lease"]["id"]
    await rig.renew("video", lease)
    await rig.release("video", lease)
    await rig.settle()
    assert (await rig.see("painter", successor))["metadata"]["phase"] == "granted"


async def test_the_models_of_a_cut_lease_wait_for_an_answer_to_a_person(rig: Machine) -> None:
    held = await rig.hold(
        "painter", [0], model_ids=["m/agent"], client_capabilities=["preempt_notice"]
    )
    rig.supervisor.put("m/agent", [0])
    await rig.settle()
    ticket = await rig.ticket("video", [0], priority=1)
    request = answering(rig, "m/agent", 1)
    await rig.pass_(100)
    assert rig.book.get(held) is None, "the lease ended in time"
    assert "m/agent" in rig.supervisor.instances
    assert (await rig.see("video", ticket))["metadata"]["phase"] == "preparing"
    rig.supervisor.mark_request_end("m/agent", request_id=request)
    await asyncio.sleep(0.6)
    await rig.settle()
    assert rig.supervisor.stopped == [("m/agent", None)]
    assert (await rig.see("video", ticket))["metadata"]["phase"] == "granted"


async def test_a_model_that_waited_for_an_answer_stays_when_the_broker_is_switched_off(
    rig: Machine,
) -> None:
    held = await rig.hold(
        "painter", [0], prefer=True, model_ids=["m/agent"], client_capabilities=["preempt_notice"]
    )
    rig.supervisor.put("m/agent", [0])
    request = answering(rig, "m/agent", 1)
    await rig.settle(1)
    assert (await rig.release("painter", held)).status_code == 200
    await asyncio.sleep(0.05)
    assert rig.book.get(held) is None and "m/agent" in rig.supervisor.instances
    await rig.switch("observe")
    rig.supervisor.mark_request_end("m/agent", request_id=request)
    await asyncio.sleep(0.7)
    assert rig.supervisor.stopped == []


async def test_a_model_of_a_better_class_waits_for_room_and_is_loaded(rig: Machine) -> None:
    for card, model in enumerate(["m/bench", "m/agent", "m/small", "m/pinned"]):
        rig.supervisor.put(model, [card], priority=3)
        rig.programs[50 + card] = (card, 12.0 if card < 2 else 14.0, 1.0)
        answering(rig, model, 3)
    rig.supervisor.instances["m/pinned"].ttl_s = 0
    await rig.settle()
    waiting = asyncio.create_task(chat(rig, "chat", "m/chat"))
    await asyncio.sleep(0.05)
    assert not waiting.done(), "it waits instead of failing"
    for _ in range(20):
        if waiting.done():
            break
        await rig.pass_(5)
        await asyncio.sleep(0.2)
    assert waiting.result().status_code == 200, waiting.result().text
    assert rig.supervisor.stopped == [("m/bench", 3)], "the one whose card has room without it"
    assert not [r for r in rig.runtime.service.broker.requests.values() if r.waiting]


# -- an opt-in tenant (a benchmark), whose client knows nothing of preemption ------------------


async def test_a_busy_benchmark_model_without_a_lease_moves_for_class_1_only(
    rig: Machine,
) -> None:
    rig.supervisor.put("m/bench", [0], priority=3, loaded_by_client="bench")
    answering(rig, "m/bench", 3)
    await rig.settle()
    ticket = await rig.ticket("video", [0], priority=2)
    await rig.pass_(200, step=20)
    assert rig.supervisor.stopped == [], "background as it is, automated work does not move it"
    await rig.http.delete(f"{BASE}/requests/{ticket}", headers=rig.key("video"))
    await rig.ticket("video", [0], priority=1)
    told = await chat(rig, "bench", "m/bench")
    assert (told.status_code, told.json()["error"]["code"]) == (503, "priority_hold")
    await rig.pass_(60)
    assert rig.supervisor.stopped == [("m/bench", 3)]


async def test_a_benchmark_model_between_two_requests_is_not_idle_prey(rig: Machine) -> None:
    rig.supervisor.put("m/bench", [0], priority=3, loaded_by_client="bench")
    await rig.settle()
    await rig.ticket("video", [0], priority=2)
    await rig.pass_(20)
    assert rig.supervisor.stopped == []


async def test_no_code_that_an_old_client_does_not_know_ever_reaches_a_benchmark(
    rig: Machine,
) -> None:
    held = await rig.hold("bench", [0], model_ids=["m/bench"], **VACATE)
    rig.supervisor.put("m/bench", [0], loaded_by_client="bench")
    await rig.settle()
    await rig.ticket("video", [0], priority=1)
    for _ in range(12):
        await rig.pass_(30)
        assert (await rig.renew("bench", held)).json().get("phase") is None
        assert (await chat(rig, "bench", "m/bench")).status_code == 200
    assert (await rig.release("bench", held)).status_code == 200


# -- the class of a caller that states none ----------------------------------------------------


@pytest.mark.parametrize("wanted", [False, True])
async def test_a_lease_without_a_class_gets_its_tenants_when_the_owner_wants_it(
    tmp_path: Path, wanted: bool
) -> None:
    document = policy(vt1_defaults=wanted)
    async with machine(tmp_path, document=document) as rig:
        named = await rig.ask("video", [0], model_ids=["m/agent"])
        assert named.json()["priority"] == (2 if wanted else 3)
        stated = await rig.ask("video", [1], priority=3)
        assert stated.json()["priority"] == 3, "what is stated counts"
        nobody = await rig.ask("somebody", [2])
        assert nobody.json()["priority"] == 3
        assert rig.manager._resolve_tier("m/agent", None) == (2 if wanted else 3)
        assert rig.manager._resolve_tier("m/agent", 3) == 3
        assert rig.manager._resolve_tier("m/small", None) == 3, "not under that lease"


# -- host memory -------------------------------------------------------------------------------


async def test_memory_is_freed_on_another_card_for_a_tenant_that_needs_it(tmp_path: Path) -> None:
    """A background model's prompt cache holds the memory that a better program must have."""
    document = policy()
    next(t for t in document["tenants"] if t["name"] == "video")["host_memory_gib"] = 80
    async with machine(tmp_path, document=document) as rig:
        rig.supervisor.put("m/bench", [2], priority=3)
        rig.commit["m/bench"] = 180.0
        answering(rig, "m/bench", 3)
        await rig.settle()
        first = await rig.ask("video", [0], priority=1)
        assert code_of(first) == (409, "lease_vacating", "host_memory")
        assert int(first.headers["retry-after"]) == 10
        await rig.pass_(30)
        await rig.ask("video", [0], priority=1)
        await rig.pass_(20)
        await rig.settle()
        assert rig.supervisor.stopped == [("m/bench", 3)]
        assert (await rig.ask("video", [0], priority=1)).status_code == 200


async def test_when_nobody_can_give_the_memory_an_old_client_is_not_kept_waiting(
    tmp_path: Path,
) -> None:
    document = policy()
    next(t for t in document["tenants"] if t["name"] == "video")["host_memory_gib"] = 80
    async with machine(tmp_path, document=document) as rig:
        rig.programs[77] = (3, 1.0, 190.0)
        await rig.settle()
        assert (await rig.ask("video", [0], priority=1)).status_code == 200


# -- old and new callers side by side ----------------------------------------------------------


async def test_an_idempotency_key_counts_for_an_old_client_too(rig: Machine) -> None:
    headers = {**rig.key("painter"), "Idempotency-Key": "k1"}
    body = {"devices": [0], "holder": "painter"}
    first = await rig.http.post("/api/leases", json=body, headers=headers)
    await rig.quiet()
    again = await rig.http.post("/api/leases", json=body, headers=headers)
    assert (first.status_code, again.status_code) == (200, 200)
    assert again.json()["id"] == first.json()["id"]
    other = await rig.http.post("/api/leases", json={**body, "devices": [1]}, headers=headers)
    assert (other.status_code, other.json()["error"]["code"]) == (422, "idempotency_mismatch")
    await rig.release("painter", first.json()["id"])
    ended = await rig.http.post("/api/leases", json=body, headers=headers)
    assert (ended.status_code, ended.json()["error"]["code"]) == (409, "idempotency_ended")


async def test_a_leased_card_is_refused_in_the_lease_books_words_whoever_waits_for_it(
    rig: Machine,
) -> None:
    held = await rig.hold("painter", [0])
    before = await rig.ask("translator", [0])
    await rig.ticket("video", [0])
    await rig.settle()
    after = await rig.ask("translator", [0])
    assert after.json() == before.json()
    assert [x["id"] for x in after.json()["error"]["studioforge"]["leases"]] == [held]


async def test_among_old_clients_a_card_given_back_is_anybodys_as_ever(rig: Machine) -> None:
    await rig.release("painter", await rig.hold("painter", [0]))
    assert (await rig.ask("translator", [0])).status_code == 200


async def test_a_reserved_card_is_kept_from_old_clients_and_from_loads(rig: Machine) -> None:
    body = {"kind": "reserve_devices", "devices": [0, 1, 2, 3], "tenant": "owner", "for_s": 600}
    admin = rig.key("admin", "admin")
    made = await rig.http.post(f"{BASE}/overrides", json=body, headers=admin)
    assert made.status_code == 201 and made.json()["enforced"] is True
    assert code_of(await rig.ask("painter", [0])) == (409, "lease_conflict", "reserved")
    assert code_of(await rig.ask("painter")) == (409, "lease_conflict", "reserved")
    refused = await chat(rig, "painter", "m/small")
    assert (refused.status_code, refused.json()["error"]["code"]) == (503, "priority_hold")
    await rig.http.delete(f"{BASE}/overrides/{made.json()['id']}", headers=admin)
    assert (await rig.ask("painter", [0])).status_code == 200


async def test_no_key_and_a_key_in_the_url_are_told_apart(rig: Machine) -> None:
    rig.key("painter")
    remote = {"X-Forwarded-For": "100.64.0.9"}
    rig.app.state.config.server.api_key = "k" * 40
    missing = await rig.http.get(f"{BASE}/state", headers=remote)
    assert (missing.status_code, missing.json()["error"]["code"]) == (401, "missing_api_key")
    wrong = await rig.http.get(f"{BASE}/state", headers={"Authorization": "Bearer nonsense"})
    assert (wrong.status_code, wrong.json()["error"]["code"]) == (401, "invalid_api_key")
    in_url = await rig.http.get(f"{BASE}/state?api_key=abc")
    assert (in_url.status_code, in_url.json()["code"]) == (400, "credential_in_query")


# -- switching ---------------------------------------------------------------------------------


async def test_switching_off_gives_everything_back_at_once(rig: Machine) -> None:
    lease = await rig.hold("painter", [1], client_capabilities=["preempt_notice"])
    rig.supervisor.put("m/bench", [0], priority=3)
    answering(rig, "m/bench", 3)
    await rig.settle()
    tickets = [
        await rig.ticket("video", [0], priority=1, job_id="a"),
        await rig.ticket("video", [1], priority=1, job_id="b"),
    ]
    assert rig.runtime.gate.outlook().draining and rig.runtime.gate.outlook().closing
    reply = await rig.switch("observe")
    assert reply["restart_required"] == []
    for ticket in tickets:
        seen = await rig.see("video", ticket)
        assert (seen["done"], seen["error"]["code"]) == (True, "broker_disabled")
    assert rig.manager.broker_gate is None and rig.supervisor.stopped == []
    assert rig.book.get(lease) is not None, "a lease goes on"
    renewed = await rig.http.patch(
        f"/api/leases/{lease}", json={"renew_time": "now"}, headers=rig.key("painter")
    )
    assert renewed.status_code == 200 and "phase" not in renewed.json(), "today's answer"
    await rig.pass_(200)
    assert "m/bench" in rig.supervisor.instances and rig.book.get(lease) is not None
    asked = await rig.ask("video", [0], prefer=True)
    assert asked.json()["error"]["code"] == "broker_disabled"
    state = await rig.state()
    assert (state["mode"], state["leases"][0]["protocol"]) == ("observe", "vt.1")
    assert all(x["preemption"] is None for x in state["leases"])


async def test_switching_on_again_starts_with_a_quiet_time(tmp_path: Path) -> None:
    document = policy(settling_s=60)
    async with machine(tmp_path, mode="observe", document=document) as rig:
        held = await rig.hold("translator", [0], model_ids=["m/agent"], **VACATE)
        assert (await rig.switch("enforce"))["restart_required"] == []
        features = (
            await rig.http.get("/api/capabilities", headers=rig.key("admin", "admin"))
        ).json()["implemented"]["features"]
        assert {"broker_v1", "lease_queue", "lease_preempt"} <= set(features)
        await rig.ticket("video", [0], priority=1)
        await rig.pass_(40)
        assert rig.vacates == []
        await rig.pass_(40)
        assert len(rig.vacates) == 1 and rig.book.get(held) is not None


async def test_the_kill_switch_works_while_the_brokers_lock_is_stuck(rig: Machine) -> None:
    held, release = threading.Event(), threading.Event()

    def stuck() -> None:
        with rig.runtime.service.changed:
            held.set()
            release.wait(30)

    threading.Thread(target=stuck, daemon=True).start()
    held.wait(5)
    try:
        began = time.monotonic()
        assert (await rig.ask("painter", [0])).status_code == 200, "today's code decides alone"
        assert time.monotonic() - began < broker_runtime.ASK_WAIT_S * 1.5 + 1
        off = asyncio.create_task(rig.switch("observe"))
        for _ in range(100):
            await asyncio.sleep(0.02)
            if rig.manager.broker_gate is None:
                break
        assert rig.manager.broker_gate is None and not off.done(), "whatever the lock does"
        await off
        assert (await rig.ask("painter", [1])).status_code == 200
        assert rig.runtime.stopped_because == "hangs"
    finally:
        release.set()


async def test_a_broker_that_cannot_measure_steps_aside_and_says_so(rig: Machine) -> None:
    held = await rig.hold("painter", [0], client_capabilities=["preempt_notice"])
    ticket = await rig.ticket("video", [0], priority=1)

    def broken(*_: Any) -> Any:
        raise RuntimeError("a bug")

    rig.runtime._reader.read = broken  # type: ignore[method-assign]
    for _ in range(MAX_FAILURES):
        await rig.round()
    assert rig.manager.broker_gate is None
    assert (rig.runtime.mode, rig.runtime.held_back) == ("observe", "rounds_failed")
    assert rig.runtime.service.broker.requests[ticket].error == "broker_disabled"
    assert rig.book.get(held) is not None
    assert (await rig.ask("painter", [1])).status_code == 200


async def test_an_old_picture_stands_in_nobodys_way(rig: Machine) -> None:
    rig.supervisor.put("m/bench", [0], priority=3)
    answering(rig, "m/bench", 3)
    await rig.settle()
    await rig.ticket("video", [0], priority=1)
    assert (await chat(rig, "painter", "m/bench")).status_code == 503
    rig.clock.pass_(61)  # and no round comes
    assert rig.runtime.gate.outlook() is None
    assert (await chat(rig, "painter", "m/bench")).status_code == 200


# -- restarts ----------------------------------------------------------------------------------


async def test_after_an_orderly_restart_it_goes_on_deciding(rig: Machine) -> None:
    held = await rig.hold("painter", [0], client_capabilities=["preempt_notice"], job_id="x")
    ticket = await rig.ticket("translator", [0])
    await rig.restart()
    assert (rig.runtime.mode, rig.runtime.held_back) == ("enforce", None)
    assert (await rig.renew("painter", held)).json()["phase"] == "active"
    assert (await rig.see("translator", ticket))["metadata"]["phase"] == "queued"
    await rig.release("painter", held)
    await rig.settle()
    assert (await rig.see("translator", ticket))["metadata"]["phase"] == "granted"


async def test_after_a_crash_it_only_watches_until_it_is_switched_on(rig: Machine) -> None:
    held = await rig.hold("painter", [0], client_capabilities=["preempt_notice"])
    ticket = await rig.ticket("video", [0], priority=1)
    await rig.restart(crash=True)
    assert (rig.runtime.mode, rig.runtime.held_back) == ("observe", "unclean_stop")
    assert rig.manager.broker_gate is None
    seen = await rig.see("video", ticket)
    assert seen["error"]["code"] == "broker_disabled"
    assert rig.book.get(held) is not None, "the lease book is right"
    assert (await rig.ask("video", [1])).status_code == 200
    await rig.restart()
    assert rig.runtime.held_back == "unclean_stop", "a restart is no reason to try again"
    await rig.switch("enforce")
    assert (rig.runtime.mode, rig.runtime.held_back) == ("enforce", None)
    await rig.restart()
    assert rig.runtime.mode == "enforce"


@pytest.mark.parametrize("damage", ["garbage", "cut short", "a broken row"])
async def test_a_damaged_database_means_watching_and_a_server_that_works(
    rig: Machine, damage: str
) -> None:
    held = await rig.hold("painter", [0], client_capabilities=["preempt_notice"])
    await rig.stop()
    file = rig.folder / "data" / DB_FILE
    if damage == "garbage":
        file.write_bytes(b"no database at all " * 100)
    elif damage == "cut short":
        file.write_bytes(file.read_bytes()[:5000])
    else:
        db = sqlite3.connect(file)
        db.execute("UPDATE broker_items SET body = '{\"id\": 1}' WHERE kind = 'lease'")
        db.commit()
        db.close()
    rig.build()
    rig.start()
    await rig.settle()
    assert (rig.runtime.mode, rig.runtime.held_back) == ("observe", "damaged_database")
    assert list(file.parent.glob(f"{DB_FILE}.damaged-*")), "set aside, not deleted"
    assert rig.book.get(held) is not None
    assert (await rig.ask("video", [0], priority=1)).status_code == 409
    assert (await rig.ask("video", [1])).status_code == 200


async def test_a_renewal_that_met_a_restarting_server_is_not_too_late(rig: Machine) -> None:
    """The server is one point of failure for every lease: its restart must not end one."""
    held = await rig.hold("painter", [0], idle_ttl_s=60)
    gone = await rig.hold("translator", [1], idle_ttl_s=60)
    await rig.stop()
    rig.clock.pass_(80)
    rig.build()
    rig.start()
    await rig.settle()
    assert rig.book.get(held) is not None
    assert (await rig.renew("painter", held)).status_code == 200
    rig.clock.pass_(46)
    rig.manager._expire_leases()
    assert rig.book.get(held) is not None and rig.book.get(gone) is None, "a moment, no more"


# -- races -------------------------------------------------------------------------------------


async def test_many_who_race_for_one_card_get_one_lease(rig: Machine) -> None:
    for turn in range(6):
        asked = [rig.ask("painter", [0]), rig.ask("translator", [0], prefer=True, job_id=str(turn))]
        asked += [rig.ask("video", [0], prefer=True, job_id=f"v{turn}{n}") for n in range(3)]
        asked += [rig.round(), rig.ask("translator", [0])]  # type: ignore[list-item]
        replies = [r for r in await asyncio.gather(*asked) if r is not None]
        granted = [r.json()["id"] for r in replies if r.status_code == 200]
        assert len(granted) <= 1 and len(rig.book.conflicts([0])) == 1, [
            r.status_code for r in replies
        ]
        await rig.settle()
        for request in rig.runtime.service.broker.queue():
            await rig.http.delete(
                f"{BASE}/requests/{request.id}", headers=rig.key("admin", "admin")
            )
        for lease in list(rig.book.all()):
            await rig.http.delete(f"/api/leases/{lease.id}", headers=rig.key("admin", "admin"))
        await rig.pass_(70, step=35)


async def test_a_holder_that_leaves_in_the_moment_of_its_deadline_ends_once(rig: Machine) -> None:
    for turn in range(5):
        held = await rig.hold(
            "painter", [0], client_capabilities=["preempt_notice"], job_id=f"p{turn}"
        )
        ticket = await rig.ticket("video", [0], priority=1, job_id=f"v{turn}")
        await rig.renew("painter", held)
        await rig.pass_(44, step=11)
        rig.clock.pass_(2)
        left, _ = await asyncio.gather(rig.release("painter", held), rig.round())
        assert left.status_code in (200, 404), left.text
        await rig.settle()
        ends = [d for d in await rig.decisions() if d.get("lease_id") == held]
        assert [d["kind"] for d in ends].count("end") == 1
        lease = rig.runtime.service.broker.leases[held]
        assert lease.phase == "preempted" and lease.successor_request
        await rig.http.delete(
            f"{BASE}/requests/{lease.successor_request}", headers=rig.key("painter")
        )
        taken = (await rig.see("video", ticket))["response"]["lease"]["id"]
        await rig.release("video", taken)
        await rig.settle()


# -- why ---------------------------------------------------------------------------------------


async def test_the_record_tells_the_whole_story(rig: Machine) -> None:
    rig.supervisor.put("m/bench", [0], priority=3, loaded_by_client="painter")
    answering(rig, "m/bench", 3)
    await rig.settle()
    ticket = await rig.ticket("video", [0], priority=1)
    await rig.pass_(60)
    await rig.settle()
    rows = [d for d in reversed(await rig.decisions()) if d.get("request_id") == ticket]
    kinds = [d["kind"] for d in rows]
    for one, then in zip(["queue", "drain", "unload"], ["drain", "unload", "grant"], strict=True):
        assert kinds.index(one) < kinds.index(then), kinds
    drain = next(d for d in rows if d["kind"] == "drain")
    assert drain["rule"] == "higher_priority"
    (moved,) = drain["displaced"]
    assert (moved["tenant"], moved["priority"], moved["devices"]) == ("painter", 3, [0])
    text = str(await rig.decisions())
    assert "m/bench" not in text, "whose model, not which"
    theirs = await rig.http.get(f"{BASE}/decisions", headers=rig.key("painter"))
    assert "'video'" not in str(theirs.json()["decisions"])


async def test_the_rehearsal_is_what_then_happens(tmp_path: Path) -> None:
    async with machine(tmp_path, mode="observe") as rig:
        rig.supervisor.put("m/bench", [0], priority=3)
        answering(rig, "m/bench", 3)
        rig.supervisor.put("m/chat", [1], priority=1, loaded_by_client="chat")
        await rig.pass_(1900, step=100)
        before = await rig.http.get(f"{BASE}/rehearsal", headers=rig.key("admin", "admin"))
        told = {(d["kind"], d["rule"]) for d in before.json()["would_decide"]}
        assert ("unload", "timer") in told and rig.supervisor.stopped == []
        rig.runtime.note_acquire(
            {"devices": [0], "priority": 1, "holder": "video"},
            rig_caller("video"),
            "model_busy",
            503,
            15.0,
        )
        rig.runtime.compare_noted()
        assert rig.runtime._seen["acquire:would_make_room"] == 1
        await rig.switch("enforce")
        await rig.settle()
        await rig.ask("video", [0], priority=1)
        await rig.settle()
        done = {(d["kind"], d["rule"]) for d in await rig.decisions()}
        assert told | {("drain", "higher_priority")} <= done


def rig_caller(name: str) -> Any:
    from studioforge.broker.model import Caller

    return Caller("local", label=name)


# -- a server that starts, and one that is short of memory -------------------------------------


async def test_while_it_starts_nobody_is_told_that_there_are_no_leases(rig: Machine) -> None:
    from studioforge.api.app import BootStatus

    held = await rig.hold("painter", [0])
    boot = rig.app.state.boot = BootStatus()
    boot.scanned.set()
    boot.leases_pending = True
    for method, path in (
        ("GET", "/api/leases"),
        ("PATCH", f"/api/leases/{held}"),
        ("POST", "/api/leases"),
        ("GET", "/api/status"),
        ("GET", f"{BASE}/state"),
    ):
        reply = await rig.http.request(method, path, json={}, headers=rig.key("painter"))
        assert (reply.status_code, reply.json()["error"]["code"]) == (503, "server_starting")
        assert reply.headers["retry-after"] == "2"
    boot.finish()
    leases = (await rig.http.get("/api/leases", headers=rig.key("painter"))).json()["leases"]
    assert [x["id"] for x in leases] == [held]


def test_a_load_that_would_use_up_the_systems_memory_is_refused_before_anything_is_evicted(
    tmp_path: Path,
) -> None:
    from studioforge.core.manager import ModelManager
    from studioforge.errors import InsufficientMemoryError
    from studioforge.types import LoadPlan
    from tests.unit.test_gateway_lifecycle import loaded, make_manager, make_record

    big, old = make_record("m/big"), make_record("m/old")
    manager, supervisor = make_manager([big, old])
    supervisor.instances["m/old"] = loaded("m/old", None)
    supervisor.instances["m/old"].plan.per_gpu_bytes = {0: 10 * 1024**3}
    plan = LoadPlan(model_id="m/big", devices=[0], per_gpu_bytes={0: 28 * 1024**3})

    def refused(free: float | None, *, evicts: list[str], reserve: float = 4.0) -> Any:
        manager.commit_free_gib = lambda: free
        manager.config.planner.min_commit_free_gb = reserve
        plan.evict_model_ids = evicts
        try:
            ModelManager._refuse_without_memory(manager, big, plan, reload_of=None)
        except InsufficientMemoryError as error:
            return error
        return None

    error = refused(30.0, evicts=[])
    assert (error.status_code, error.code) == (507, "insufficient_memory")
    assert error.details["required_commit_gib"] == 29 and error.details["retry_after_s"] == 30
    assert refused(33.1, evicts=[]) is None
    assert refused(24.0, evicts=["m/old"]) is None, "what makes room gives its own back"
    assert refused(1.0, evicts=[], reserve=0.0) is None, "0 switches it off"
    assert refused(None, evicts=[]) is None, "a system without such a limit"


async def test_a_load_for_a_person_that_lacks_memory_moves_background_work(rig: Machine) -> None:
    from studioforge.errors import InsufficientMemoryError

    rig.supervisor.put("m/bench", [2], priority=3)
    rig.commit["m/bench"] = 210.0
    answering(rig, "m/bench", 3)
    await rig.settle()
    real = rig.manager._load_once

    async def short_of_memory(record: Any, **how: Any) -> Any:
        if rig.commit_charge()[1] < 40:
            raise InsufficientMemoryError(
                "short", details={"required_bytes": 10 * 1024**3, "required_commit_gib": 40.0}
            )
        return await real(record, **how)

    rig.manager._load_once = short_of_memory
    waiting = asyncio.create_task(chat(rig, "chat", "m/chat"))
    for _ in range(20):
        await asyncio.sleep(0.2)
        if waiting.done():
            break
        await rig.pass_(5)
    assert waiting.result().status_code == 200, waiting.result().text
    assert rig.supervisor.stopped == [("m/bench", 3)]

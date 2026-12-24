# SPDX-License-Identifier: MIT-0
"""What may be moved, by whom and when; and the ways a move ends (docs/BROKER.md 6, 16 to 18).

Most of these failed on the build that the independent review of 2026-12-24 looked at; the others
hold still what must not change with the fixes.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import pytest

from studioforge.broker import classic, core
from studioforge.broker.model import (
    Caller,
    DrainResident,
    Resident,
    RestoreResident,
    UndrainResident,
    UnloadResident,
)
from studioforge.broker.scheduler import View, protection
from studioforge.core.broker_gate import CURRENT_CALL, BrokerGate, CallNote
from tests.unit.broker.test_core_rig import OWNER, Rig, as_tenant
from tests.unit.broker.test_core_stand_ins import more_tenants, old, place

LONG_AGO = -10_000.0


def moved(rig: Rig) -> list[str]:
    return [e.resident_id for e in rig.effects if isinstance(e, DrainResident | UnloadResident)]


def gate_of(rig: Rig) -> BrokerGate:
    async def nothing(*_a: Any, **_k: Any) -> None:
        return None

    gate = BrokerGate(
        rig.policy,
        ask_room=nothing,
        room_ready=nothing,
        end_room=nothing,
        clock=lambda: rig.t,
    )
    gate.publish(rig.broker.outlook())
    return gate


class calling:  # noqa: N801 - reads as a phrase: ``with calling("translator")``
    def __init__(self, label: str | None) -> None:
        self._note = CallNote(as_tenant(label)) if label else None

    def __enter__(self) -> None:
        self._token = CURRENT_CALL.set(self._note)

    def __exit__(self, *_: object) -> None:
        CURRENT_CALL.reset(self._token)


# -- a benchmark's model is never moved without consent (B1) ---------------------------------------


@pytest.mark.parametrize("busy", [True, False])
@pytest.mark.parametrize("how", ["stand-in", "ticket", "class 3", "memory", "chat uses it", "time"])
def test_a_benchmark_model_without_a_lease_is_moved_for_nobody(how: str, busy: bool) -> None:
    rig = Rig(2)
    rig.load("bm", 0, tenant="bench", busy=busy, ready_at=LONG_AGO, last_used_at=LONG_AGO)
    if how == "stand-in":
        assert place(rig, "chat-app", 0) is None, "no place is made for a caller it cannot serve"
    elif how == "ticket":
        rig.wait("chat-app", 0)
    elif how == "class 3":
        rig.wait("translator", 0)
    elif how == "memory":
        rig.use("bm", commit_gib=60.0)
        rig.commit_free = 5.0
    elif how == "chat uses it":
        rig.use("bm", tenant="translator", loaded_for="bench")
        rig.wait("chat-app", 0)
    rig.run(4000, every=50)
    assert moved(rig) == []


def test_the_owners_reservation_alone_moves_a_benchmark_model() -> None:
    rig = Rig(1)
    rig.load("bm", 0, tenant="bench", busy=True)
    keep = {"devices": (0,), "tenant": "owner"}
    made = rig.broker.add_override(OWNER, "reserve_devices", preempt=False, **keep)
    rig.run(100)
    assert moved(rig) == [], "without preempt it only keeps others off"
    rig.broker.clear_override(OWNER, made.id)
    rig.broker.add_override(OWNER, "reserve_devices", preempt=True, **keep)
    rig.run(60)
    assert moved(rig) == ["bm", "bm"], "drained, then unloaded"


def test_benchmarks_replace_each_others_idle_models_as_ever_and_no_busy_ones() -> None:
    rig = Rig(1)
    rig.load("bm", 0, tenant="bench", busy=True, ready_at=LONG_AGO, last_used_at=LONG_AGO)
    rig.wait("bench", 0, priority=2)
    rig.run(300)
    assert moved(rig) == []
    rig.use("bm", busy=False)
    rig.run(5)
    assert moved(rig) == ["bm"]


def test_whoever_evicts_by_itself_gets_the_same_answer() -> None:
    """The planner's evictions and the lease book's, ``force`` or not, ask the gate."""
    rig = Rig(2)
    rig.load("bm", 0, tenant="bench")
    rig.load("other", 1, tenant="translator")
    gate = gate_of(rig)
    for who in ("chat-app", "translator", None):
        with calling(who):
            assert gate.keeps("bm", 1) and not gate.keeps("other", 1)
            with gate.placing("x", 1, "gui"):
                assert gate.keeps("bm", 1), "also from the panel: unload it there by name instead"
    with calling("bench"):
        assert not gate.keeps("bm", 3)


def test_every_cause_asks_the_one_function() -> None:
    """The table of docs/BROKER.md section 6, for a model that is idle and past its time."""
    rig = Rig(1)
    rig.load("m", 0, tenant="translator", ready_at=LONG_AGO, last_used_at=LONG_AGO)
    rig.run(5)
    view: View = rig.broker._view(rig.now)
    model = view.models["m"]
    chat = replace(model, own_time_until=rig.now + 60, keeps_its_time=True, yields_at=rig.now + 60)
    rows = {
        "plain": (model, [True, True, True]),
        "busy": (replace(model, busy=True), [False, False, True]),
        "pinned": (replace(model, pinned=True, yields_at=None), [False, False, True]),
        "a chat's half hour": (chat, [False, False, True]),
        "no consent": (replace(model, moves_for=frozenset({"bench"})), [False, False, True]),
    }
    for name, (found, want) in rows.items():
        may = [protection(view, found, c) is None for c in ("memory", "timer", "reservation")]
        assert may == want, name


# -- a sick probe (M1) -----------------------------------------------------------------------------


def test_while_the_cards_cannot_be_read_nobody_is_held_off() -> None:
    rig = Rig(1)
    rig.load("m", 0, tenant="translator", busy=True)
    ticket = place(rig, "chat-app", 0, keep_s=60)
    assert ticket is not None and "m" in rig.broker.outlook().draining
    rig.load("chat", 0, tenant="chat-app", priority=1)
    rig.probe_ok = False
    rig.run(5)
    gate = gate_of(rig)
    with calling("translator"):
        gate.admit("m", None, 3)
        assert gate.outlook() is None
        assert gate.keeps("chat", 1), "what protects goes on protecting"
    rig.run(100)
    assert not ticket.waiting
    assert [e.resident_id for e in rig.done(UndrainResident)] == ["m"]
    assert rig.done(UnloadResident) == []


def test_a_picture_is_as_old_as_its_measurement() -> None:
    """Calls go on making pictures while nobody measures any more."""
    rig = Rig(1)
    rig.load("m", 0, tenant="translator", busy=True)
    place(rig, "chat-app", 0)
    rig.t += 61
    rig.broker.tick()
    gate = gate_of(rig)
    assert gate.outlook() is None and not gate.keeps("m", 3)


# -- restores (M2) ---------------------------------------------------------------------------------


def test_displaced_models_come_back_one_by_one_as_long_as_there_is_memory() -> None:
    rig = more_tenants(2, restore_cooldown_s=0)
    for n in (0, 1):
        rig.load(f"m{n}", n, tenant="translator", busy=True, commit_gib=30.0, ready_at=LONG_AGO)
        assert place(rig, "chat-app", n, keep_s=60) is not None
    rig.run(50)
    assert sorted(e.resident_id for e in rig.done(UnloadResident)) == ["m0", "m1"]
    rig.commit_free = 51.0  # room for one above the reserve of 16
    back: list[str] = []
    for _ in range(200):
        rig.step()
        assert not {r.id for r in rig.residents.values() if r.loading} or len(back) == 1
        for effect in rig.done(RestoreResident):
            if effect.resident_id in back:
                continue
            back.append(effect.resident_id)
            d = effect.devices
            rig.residents[effect.resident_id] = Resident(
                effect.resident_id, d, {d[0]: 10.0}, busy=True, loading=True, commit_gib=30.0
            )
        for model in [r for r in rig.residents.values() if r.loading and rig.t > 200]:
            rig.residents[model.id] = replace(model, loading=False, busy=False)
            rig.commit_free = 21.0
    assert len(back) == 1 and rig.broker.memory.level != "critical"


# -- switching (M3) --------------------------------------------------------------------------------


@pytest.mark.parametrize("busy", [True, False])
def test_after_switching_on_no_model_is_touched_for_the_quiet_time(busy: bool) -> None:
    rig = Rig(1, settling_s=120)
    rig.carry_out = False  # so far it only watches
    rig.load("m", 0, tenant="translator", busy=busy)
    rig.broker.add_override(
        OWNER, "reserve_devices", devices=(0,), tenant="chat-app", preempt=True, for_s=3600
    )
    rig.run(40)
    rig.broker.step_up()
    rig.drain()
    rig.effects.clear()
    rig.carry_out = True
    rig.run(110)
    assert moved(rig) == []
    rig.run(70)
    assert "m" in moved(rig)


# -- a kept place (M4) -----------------------------------------------------------------------------


def test_a_place_that_is_ready_is_not_kept_for_a_caller_that_goes_on_failing() -> None:
    rig = Rig(1)
    rig.load("m", 0, tenant="translator", busy=True)
    ticket = place(rig, "chat-app", 0, keep_s=60)
    assert ticket is not None
    rig.run(50)
    asked = classic.Asked(as_tenant("chat-app"), old(0))
    held = moves = back = 0
    for _ in range(240):  # two hours, a refusal every 30 s
        classic.refused(rig.broker, asked, 409, 30.0)
        rig.drain()
        rig.run(30)
        held += bool(rig.broker.vt1_bars(as_tenant("translator"), old(0)))
        restores = len(rig.done(RestoreResident))
        if restores > back and "m" not in rig.residents:
            rig.load("m", 0, tenant="translator", busy=True)
        back = restores
        moves = sum(e.resident_id == "m" for e in rig.done(UnloadResident))
    assert held * 30 <= 2 * 3600 * 0.25, "most of the time the card is the others'"
    assert moves <= 1 + 7200 / core.STAND_IN_REST_S, "and its model is not moved to and fro"
    assert any(d.rule == "stand_in_unused" for d in rig.decided)


def test_no_place_lasts_longer_than_its_limit() -> None:
    rig = Rig(1)
    rig.load("m", 0, tenant="translator", busy=True)
    asked = classic.Asked(as_tenant("chat-app"), old(0))
    rig.probe_ok = True
    first = classic.refused(rig.broker, asked, 409, 30.0)
    assert first is not None
    rig.use("m", priority=1)  # nobody can be moved any more, and the caller goes on asking
    for _ in range(40):
        classic.refused(rig.broker, asked, 409, 30.0)
        rig.run(30)
    assert not first.waiting


# -- who is told that a lease was cut (M7) ---------------------------------------------------------


def test_only_calls_that_could_be_of_a_cut_holder_ask_the_broker() -> None:
    rig = Rig(2)
    cut = rig.hold("translator", 0, notice=True, grace_s=5, holder="translator")
    asker = rig.wait("chat-app", 0)
    rig.run(200)
    assert cut.phase == "preempted" and asker.phase == "granted"
    gate = gate_of(rig)
    assert gate.needs_check(as_tenant("translator"), None)
    assert gate.needs_check(Caller("key:x"), cut.id)
    assert not gate.needs_check(as_tenant("chat-app"), None)
    assert not gate.needs_check(Caller("key:x"), None)

# SPDX-License-Identifier: MIT-0
"""``vt.1`` programs beside tickets (docs/BROKER.md sections 2, 5 and 7)."""

from __future__ import annotations

import json
from typing import Any

import pytest

from studioforge.broker.core import Broker
from studioforge.broker.model import (
    Claim,
    Lease,
    Process,
    RestoreResident,
    Spec,
    UnloadResident,
)
from tests.unit.broker.test_core_rig import NOON, OWNER, Rig, as_tenant

OLD: dict[str, Any] = {"queue": False, "vt2": False}


def bars(rig: Rig, tenant: str, **more: Any) -> dict[int, str]:
    spec = Spec(vt2=False, **more)
    return {d: case for d, (case, _) in rig.broker.vt1_bars(as_tenant(tenant), spec).items()}


def case(rig: Rig, tenant: str, *devices: int, **more: Any) -> str:
    """The case of ``lease_conflict`` that an old client is told."""
    error = rig.refused(rig.ask, tenant, *devices, **OLD, **more)
    assert error.code == "lease_conflict"
    return error.details["studioforge_code"]


# -- a place in the queue ------------------------------------------------------------------


def test_an_old_client_does_not_take_a_card_past_a_ticket_that_ranks_before_it():
    rig = Rig(2)
    first = rig.hold("chat-app", 0)
    rig.hold("chat-app", 1, job_id="x")
    big = rig.wait("translator", cards=2)
    rig.release(first)
    rig.step()
    assert big.set_aside == (0,)
    assert case(rig, "bench", 0) == "set_aside"
    assert bars(rig, "bench") == {0: "set_aside", 1: "set_aside"}
    assert bars(rig, "video-pipeline", priority=2) == {}, "a better class ranks before it"
    assert rig.hold("video-pipeline", 0, priority=2, **OLD).devices == (0,)


def test_a_card_that_is_on_its_way_to_a_ticket_is_queued_ahead():
    rig = Rig(1)
    held = rig.hold("chat-app")
    rig.wait("video-pipeline")
    rig.release(held)
    assert bars(rig, "translator") == {0: "queued_ahead"}
    assert case(rig, "translator", 0) == "queued_ahead"


# -- coming back for the next step ---------------------------------------------------------


def step_over(rig: Rig, tenant: str, holder: str, *devices: int) -> Lease:
    lease = rig.hold(tenant, *devices, holder=holder, **OLD)
    rig.run(30)
    rig.release(lease)
    return lease


def test_a_program_that_gives_its_lease_back_between_two_steps_finds_the_card_again():
    rig = Rig(1)
    lease = rig.hold("translator", 0, holder="slot-1", **OLD)
    ticket = rig.wait("video-pipeline")
    rig.release(lease)
    (block,) = ticket.blocked_by
    assert block["code"] == "reacquire_hold" and block["until_in_s"] == pytest.approx(60)
    # For others it is spoken for already, should the old holder not come back.
    assert bars(rig, "bench", holder="other") == {0: "set_aside"}
    assert bars(rig, "translator", holder="slot-2") == {}, "the same family"
    again = rig.hold("translator", 0, holder="slot-2", **OLD)
    rig.release(again)
    rig.run(65)
    assert ticket.phase == "granted", "it did not come back"


def test_a_benchmark_has_five_minutes_and_a_policy_row_can_say_otherwise():
    rig = Rig(1)
    rig.policy.patch_tenant("translator", {"reacquire_hold_s": 0})
    step_over(rig, "translator", "slot", 0)
    assert bars(rig, "bench") == {}
    step_over(rig, "bench", "lane", 0)
    rig.run(290)
    assert bars(rig, "translator") == {0: "reacquire_hold"}
    rig.run(15)
    assert bars(rig, "translator") == {}


def test_class_1_does_not_wait_for_somebody_who_may_come_back():
    rig = Rig(1)
    step_over(rig, "translator", "slot", 0)
    ticket = rig.ask("chat-app")
    rig.step()
    assert isinstance(ticket, Lease) or ticket.phase == "granted"


def test_no_card_is_kept_for_a_holder_that_left_because_it_was_asked_to():
    rig = Rig(1)
    lease = rig.hold("translator", 0, vacate_url="http://127.0.0.1/x", **OLD)
    ticket = rig.wait("video-pipeline")
    assert lease.preemption is not None
    rig.release(lease)
    rig.step()
    assert ticket.phase == "granted"


def test_a_lease_that_only_ran_out_keeps_nothing():
    rig = Rig(1)
    lease = rig.hold("translator", 0, ttl_s=30, **OLD)
    rig.silent.add(lease.id)
    rig.run(35)
    assert bars(rig, "bench") == {}


def test_a_lease_of_the_book_that_goes_keeps_its_cards_too_and_over_a_restart():
    from tests.unit.broker.test_core_safety import foreign

    rig = Rig(2)
    lease = foreign(rig, "translator", 0)
    rig.broker.foreign_lease_gone(lease.id)
    assert bars(rig, "bench") == {0: "reacquire_hold"}
    data = json.loads(json.dumps(rig.broker.snapshot()))
    rig.broker = Broker.restore(data, rig.policy, rig.clock, new_id=rig.new_id)
    rig.measure()
    assert bars(rig, "bench") == {0: "reacquire_hold"}


def test_a_request_for_several_cards_still_collects_the_others_during_a_hold():
    """Else small jobs would take them in that minute, and the big one would begin again."""
    rig = Rig(2)
    lease = rig.hold("translator", 0, **OLD)
    rig.hold("chat-app", 1)
    big = rig.wait("video-pipeline", cards=2)
    rig.release(rig.standing()[1] if rig.standing()[1].tenant == "chat-app" else lease)
    rig.release(lease)
    rig.step()
    assert big.set_aside == (1,)


def test_a_kept_card_that_was_just_given_out_is_not_given_out_twice():
    """Found by the random test, seed 133: its old holder got it back, a request that collects
    cards counted on it all the same, and a third one borrowed it from that one."""
    rig = Rig(2)
    lease = rig.hold("translator", 1, **OLD)
    other = rig.hold("chat-app", 0, expected_duration_s=600)
    rig.release(lease)
    # All in one round, as after a reading that was broken for a moment.
    rig.probe_ok = False
    rig.step()
    back = rig.wait("translator", 1)
    big = rig.wait("video-pipeline", cards=2)
    short = rig.wait("bench", 1, expected_duration_s=1)
    rig.probe_ok = True
    rig.step()
    assert rig.lease_of(back).devices == (1,)
    assert big.waiting and short.waiting and other.standing
    held = [d for x in rig.standing() for d in x.devices]
    assert len(held) == len(set(held))


# -- what else bars a card -----------------------------------------------------------------


def test_what_the_owner_set_bars_a_card_and_says_until_when():
    rig = Rig(3)
    add = rig.broker.add_override
    add(OWNER, "reserve_devices", devices=(0,), tenant="owner", for_s=600)
    add(OWNER, "pause_tenant", target={"tenant": "translator"}, devices=(1,), for_s=60)
    found = rig.broker.vt1_bars(as_tenant("translator"), Spec(vt2=False))
    assert found == {
        0: ("reserved", pytest.approx(rig.now + 600)),
        1: ("tenant_paused", pytest.approx(rig.now + 60)),
    }
    assert (case(rig, "translator", 0), case(rig, "translator", 1)) == (
        "reserved",
        "tenant_paused",
    )
    add(OWNER, "pause_tenant", target={"tenant": "bench"})
    assert set(bars(rig, "bench").values()) == {"reserved", "tenant_paused"}
    assert set(bars(rig, "bench")) == {0, 1, 2}


def test_an_occupied_card_is_barred_only_when_the_owner_wants_that():
    for refuse, expected in ((False, {}), (True, {0: "occupied"})):
        rig = Rig(1, vt1_refuse_occupied=refuse)
        rig.processes = [Process(0, 77, 1.0, 20.0)]
        rig.run(20)
        assert bars(rig, "translator") == expected


def test_an_old_client_does_not_take_an_occupied_card_that_a_better_ticket_waits_for():
    """Found by the simulator: class 3 sat down, uncuttable, on the card class 1 waited for."""
    rig = Rig(2)
    rig.processes = [Process(d, 77 + d, 1.0, 20.0) for d in (0, 1)]
    rig.run(20)
    ticket = rig.wait("chat-app")
    assert rig.codes(ticket) == {"occupied"}
    assert bars(rig, "translator") == {0: "queued_ahead"}, "it waits for one card, not for all"
    assert case(rig, "translator", 0) == "queued_ahead"
    assert rig.hold("translator", 1, **OLD).devices == (1,)
    rig.processes = rig.processes[1:]
    rig.run(10)
    assert rig.lease_of(ticket).devices == (0,)


def test_leases_and_models_are_the_lease_books_business():
    rig = Rig(2)
    rig.hold("chat-app", 0)
    rig.load("m", 1, busy=True)
    assert bars(rig, "translator") == {}


def test_asking_what_is_barred_changes_nothing():
    rig = Rig(2)
    rig.hold("translator", 0, notice=True)
    rig.wait("video-pipeline", cards=2)
    before = json.dumps(rig.broker.snapshot())
    bars(rig, "chat-app", priority=1)
    rig.drain()
    assert json.dumps(rig.broker.snapshot()) == before and rig.broker.take_effects() == []


def test_without_a_usable_reading_nothing_is_barred_and_nothing_granted():
    rig = Rig(1)
    rig.broker.add_override(OWNER, "reserve_devices", devices=(0,), tenant="owner")
    rig.probe_ok = False
    rig.step()
    assert bars(rig, "bench") == {}
    assert rig.refused(rig.ask, "bench", 0, **OLD).code == "broker_not_ready"


# -- changing over one program at a time ---------------------------------------------------


def test_old_leases_never_count_as_holding_while_another_program_queues():
    rig = Rig(2)
    rig.hold("bench", 0, **OLD)
    rig.hold("chat-app", 1)
    assert rig.wait("bench", 1, job_id="judge").waiting


def test_a_lease_without_a_job_id_is_another_job_than_a_request_with_one():
    rig = Rig(2)
    rig.hold("translator", 0)
    rig.hold("chat-app", 1)
    assert rig.wait("translator", 1, job_id="a").waiting
    assert rig.refused(rig.ask, "translator", 1).code == "would_hold_and_wait"


# -- a holder's own models -----------------------------------------------------------------


@pytest.mark.parametrize("vt2", [True, False])
def test_a_model_the_request_names_is_not_in_its_way_and_is_left_alone(vt2):
    rig = Rig(1)
    rig.load("example/judge", 0, tenant="bench", busy=True, gib=20.0)
    mine = {"model_ids": ("example/judge",), "min_free_gib": 30.0}
    lease = rig.hold("bench", 0, vt2=vt2, queue=vt2, **mine)
    rig.run(300)
    assert lease.standing and "example/judge" in rig.residents
    assert not rig.done(UnloadResident)


def test_a_model_that_a_grant_takes_over_is_not_evicted_in_the_same_round():
    """Found by the random test, seed 15: memory was short, so the model was unloaded, and its
    card was granted to the holder that had named it."""
    rig = Rig(1)
    rig.load("example/judge", 0, tenant="bench", commit_gib=20.0)
    rig.run(65)
    rig.commit_free = 12.0
    rig.broker.observe(rig.reading())
    lease = rig.hold("bench", 0, model_ids=("example/judge",), host_memory_gib=0)
    rig.run(60)
    assert lease.standing and not rig.done(UnloadResident)


def test_a_model_that_is_already_leaving_is_nobodys_own():
    rig = Rig(1)
    rig.carry_out = False
    rig.load("m", 0)
    rig.wait("chat-app", max_wait_s=30)
    rig.run(35)
    rig.broker.tick()
    ticket = rig.ask("translator", 0, model_ids=("m",))
    assert not isinstance(ticket, Lease)


def test_a_model_of_the_same_tenant_that_is_not_named_is_like_any_other():
    rig = Rig(1)
    rig.load("example/other", 0, tenant="bench", busy=True)
    rig.run(65)
    ticket = rig.wait("bench", 0, model_ids=("example/judge",))
    assert rig.codes(ticket) == {"resident_busy"}


def test_naming_a_model_of_a_better_class_does_not_make_it_ones_own():
    """Else anybody could sit down on the card of a chat that is running."""
    rig = Rig(1)
    rig.load("example/chat", 0, tenant="chat-app", priority=1, busy=True)
    rig.run(65)
    ticket = rig.wait("translator", 0, model_ids=("example/chat",))
    assert ticket.waiting and rig.codes(ticket) == {"resident_busy"}


# -- force ----------------------------------------------------------------------------------

FORCE = {**OLD, "force": True}


def test_force_moves_an_idle_pinned_model_which_comes_back_when_the_lease_has_ended():
    rig = Rig(1)
    rig.load("p", 0, tenant="video-pipeline", pinned=True)
    rig.run(300)
    assert case(rig, "bench", 0) == "resident_pinned"
    assert "p" in rig.residents
    rig.refused(rig.ask, "bench", 0, **FORCE)
    assert [(e.resident_id, e.forced) for e in rig.done(UnloadResident)] == [("p", False)]
    (note,) = rig.audit
    assert (note.action, note.new["reason_code"]) == ("broker.forced_unload", "force")
    rig.step()
    lease = rig.hold("bench", 0, **FORCE)
    rig.run(600)
    assert not rig.done(RestoreResident)
    rig.release(lease)
    rig.run(400)
    assert rig.done(RestoreResident) == [RestoreResident("p", (0,))]


def test_force_moves_an_idle_model_of_a_better_class():
    rig = Rig(1)
    rig.load("m", 0, tenant="video-pipeline", priority=2)
    rig.refused(rig.ask, "bench", 0, **FORCE)
    assert rig.done(UnloadResident)


@pytest.mark.parametrize("pinned", [False, True])
def test_force_leaves_a_chat_model_its_thirty_minutes(pinned):
    """The owner's decision: before its idle time is up only a strictly better class moves it."""
    rig = Rig(1)
    rig.load("chat", 0, tenant="chat-app", priority=1, pinned=pinned)
    rig.run(1500)
    rig.refused(rig.ask, "bench", 0, **FORCE)
    assert "chat" in rig.residents
    rig.run(360)
    if pinned:
        rig.refused(rig.ask, "bench", 0, **FORCE)
    rig.step()
    assert "chat" not in rig.residents


@pytest.mark.parametrize("in_use", ["busy", "present"])
def test_force_never_touches_a_model_in_use(in_use):
    """A person at the page counts as use, also between two answers."""
    rig = Rig(1)
    rig.load("chat", 0, tenant="chat-app", priority=1, busy=in_use == "busy")
    if in_use == "present":
        rig.broker.presence(as_tenant("chat-app"), True)
    for _ in range(5):
        rig.refused(rig.ask, "bench", 0, **FORCE)
        rig.run(30)
    assert "chat" in rig.residents and not rig.done(UnloadResident)


def test_force_never_takes_a_leased_card():
    rig = Rig(1)
    lease = rig.hold("translator", notice=True)
    rig.run(200)
    assert case(rig, "video-pipeline", 0, force=True, priority=1) == "lease_conflict"
    assert lease.preemption is None


def test_force_beats_neither_the_owner_nor_anybody_who_ranks_before_it():
    """And then it moves no model either: that would be for nothing."""
    rig = Rig(4)
    for d in range(4):
        rig.load(f"p{d}", d, pinned=True)
    rig.run(65)
    add = rig.broker.add_override
    add(OWNER, "reserve_devices", devices=(0,), tenant="owner")
    add(OWNER, "pause_tenant", target={"tenant": "bench"}, devices=(1,))
    rig.wait("chat-app", 2)
    assert case(rig, "bench", 0, force=True) == "reserved"
    assert case(rig, "bench", 1, force=True) == "tenant_paused"
    assert case(rig, "bench", 2, force=True) == "queued_ahead"
    assert not rig.done(UnloadResident)
    rig.refused(rig.ask, "bench", 3, **FORCE)
    assert [e.resident_id for e in rig.done(UnloadResident)] == ["p3"]


def test_force_means_nothing_on_a_call_of_the_new_kind():
    rig = Rig(1)
    rig.load("p", 0, pinned=True)
    rig.run(65)
    ticket = rig.wait("chat-app", force=True)
    rig.run(300)
    assert rig.codes(ticket) == {"resident_pinned"} and "p" in rig.residents


def test_no_model_ever_bars_a_card():
    """Pinned or not, forced or not: that is for the lease book to say."""
    rig = Rig(3)
    rig.load("p", 0, pinned=True)
    rig.load("busy", 1, tenant="chat-app", priority=1, busy=True)
    rig.load("idle", 2)
    for force in (False, True):
        assert bars(rig, "bench", force=force) == {}


def test_claims_of_an_old_client_are_still_strict():
    rig = Rig(2)
    claims = (Claim(devices=(0, 1)),)
    assert rig.hold("translator", claims=claims, **OLD).devices == (0, 1)
    assert rig.wall0 == NOON

# SPDX-License-Identifier: MIT-0
"""Places for ``vt.1`` callers, switching, and the twin (docs/BROKER.md sections 16 to 19).

A ``vt.1`` caller is refused by the server and asks again later. In between the broker keeps a
stand-in ticket for it. :func:`comes_back` is that second try: today's code, finding nothing barred,
writes the lease into its book and tells the broker.
"""

from __future__ import annotations

import json
from typing import Any

import pytest

from studioforge.broker import classic
from studioforge.broker.core import Broker, stand_in_key
from studioforge.broker.model import (
    AskToVacate,
    BrokerRefusal,
    Caller,
    Claim,
    DrainResident,
    EndLease,
    GrantLease,
    Lease,
    Request,
    RestoreResident,
    Spec,
    UndrainResident,
    UnloadResident,
)
from studioforge.broker.policy import SCHEMA, PolicyBook
from tests.unit.broker.test_core_rig import OWNER, TENANTS, Rig, as_tenant

URL = "http://127.0.0.1/x"
#: A holder that did not opt in but can be moved all the same ("unload").
NOTIFIED: dict[str, Any] = {"vacate_url": URL, "model_ids": ("m",), "queue": False, "vt2": False}
#: A tenant that can never be better than background work, one whose programs need much host
#: memory in class 1, one that needs even more, and one in class 2.
MORE = [
    {"name": "batch", "default_priority": 3, "priority_ceiling": 3},
    {"name": "loader", "default_priority": 1, "priority_ceiling": 1, "host_memory_gib": 40},
    {"name": "heavy", "default_priority": 1, "priority_ceiling": 1, "host_memory_gib": 60},
    {"name": "requester", "default_priority": 2, "priority_ceiling": 2, "host_memory_gib": 40},
]


def more_tenants(cards: int, **settings: Any) -> Rig:
    settings.setdefault("notice_delivery_s", 0)
    book = {"schema": SCHEMA, "tenants": [*TENANTS, *MORE], "settings": settings}
    return Rig(cards, policy=PolicyBook(book))


def old(*devices: int, **more: Any) -> Spec:
    return Spec(claims=(Claim(devices=devices),), vt2=False, **more)


def place(rig: Rig, tenant: str, *devices: int, keep_s: float = 240, **more: Any) -> Request | None:
    """The stand-in that a refused caller gets; ``None``: nobody is moved for it."""
    got = rig.broker.stand_in(as_tenant(tenant), old(*devices, **more), keep_s=keep_s)
    rig.drain()
    return got


def turned_away(rig: Rig, tenant: str, *devices: int, **more: Any) -> None:
    error = rig.refused(rig.ask, tenant, *devices, queue=False, vt2=False, **more)
    assert error.code == "lease_conflict"


def bars(rig: Rig, tenant: str, *devices: int, **more: Any) -> dict[int, str]:
    found = rig.broker.vt1_bars(as_tenant(tenant), old(*devices, **more))
    return {d: case for d, (case, _) in found.items() if d in devices}


def comes_back(rig: Rig, tenant: str, *devices: int, **more: Any) -> Lease:
    """It asks again; nothing is barred, so today's code writes its lease into the book."""
    assert bars(rig, tenant, *devices, **more) == {}
    spec = old(*devices, **more)
    lease = Lease(
        id=rig.new_id("book-"),
        spec=spec,
        actor=f"key:{tenant}",
        tenant=tenant,
        priority_requested=spec.priority or 3,
        priority=spec.priority or 3,
        clamped_by=None,
        placement={"main": devices},
        created_at=rig.now,
        renewed_at=rig.now,
        requested_at=rig.now,
        owner_label=tenant,
    )
    rig.broker.observe_foreign_lease(lease)
    rig.drain()
    return rig.broker.leases[lease.id]


def moved(rig: Rig) -> list[Any]:
    """Every effect that takes something from somebody."""
    kinds = (DrainResident, UnloadResident, EndLease, AskToVacate)
    return [e for e in rig.effects if isinstance(e, kinds)]


def unloaded(rig: Rig) -> list[str]:
    return [e.resident_id for e in rig.done(UnloadResident)]


# -- a refused caller of a better class ------------------------------------------------------


def test_a_refused_class_1_caller_gets_a_busy_background_model_drained_and_then_its_card():
    rig = Rig(1)
    rig.load("m", 0, tenant="translator", busy=True)
    turned_away(rig, "chat-app", 0)
    assert moved(rig) == [], "the refusal alone moves nobody who is busy"
    ticket = place(rig, "chat-app", 0)
    assert ticket is not None and ticket.priority == 1
    assert [(e.resident_id, e.deadline_s) for e in rig.done(DrainResident)] == [("m", 45.0)]
    rig.run(40)
    assert unloaded(rig) == [], "inside the grace"
    rig.run(10)
    assert [(e.resident_id, e.forced) for e in rig.done(UnloadResident)] == [("m", True)]
    rig.step()
    assert rig.broker.is_ready(ticket.id) is True
    assert bars(rig, "translator", 0) == {0: "queued_ahead"}
    turned_away(rig, "translator", 0)
    later = rig.wait("video-pipeline", 0, priority=2)
    rig.step()
    assert later.waiting and "ahead_in_queue" in rig.codes(later)
    lease = comes_back(rig, "chat-app", 0)
    assert (ticket.phase, ticket.lease_id) == ("granted", lease.id)
    assert rig.done(GrantLease) == [], "the broker never wrote a lease for it"


def test_the_place_is_never_granted_by_itself_and_lapses_when_the_caller_stays_away():
    rig = Rig(1)
    rig.load("m", 0, tenant="translator", busy=True)
    ticket = place(rig, "chat-app", 0, keep_s=100)
    rig.run(95)
    assert ticket.ready and ticket.phase == "preparing"
    assert rig.done(GrantLease) == [] and rig.standing() == []
    rig.run(10)
    assert (ticket.phase, ticket.error) == ("expired", "request_expired")
    assert rig.hold("translator", 0).devices == (0,), "the cards are anybody's"


def test_a_place_that_lapses_during_the_grace_takes_the_drain_back():
    rig = Rig(1)
    rig.load("m", 0, tenant="translator", busy=True)
    ticket = place(rig, "chat-app", 0, keep_s=30)
    rig.run(35)
    assert ticket.phase == "expired"
    assert [e.resident_id for e in rig.done(UndrainResident)] == ["m"]
    rig.run(120)
    assert unloaded(rig) == [] and "m" in rig.residents


def test_asking_again_keeps_the_same_place_and_its_turn():
    rig = Rig(1)
    rig.hold("translator", notice=True, grace_s=180)
    first = place(rig, "chat-app", 0, keep_s=60)
    assert first is not None
    rig.run(10)
    later = rig.wait("video-pipeline", 0, priority=1)
    for _ in range(3):
        rig.run(40)
        again = place(rig, "chat-app", 0, keep_s=60)
        assert again is not None
        assert (again.id, again.created_at) == (first.id, first.created_at)
    assert first.waiting, "longer than one keepalive by now"
    assert [r.id for r in rig.broker.queue()] == [first.id, later.id]


def test_a_tenant_has_at_most_four_places():
    rig = Rig(6)
    for d in range(6):
        rig.load(f"m{d}", d, tenant="translator", busy=True)
    places = [place(rig, "chat-app", d, holder=f"h{d}") for d in range(5)]
    assert [p is not None for p in places] == [True, True, True, True, False]
    assert place(rig, "video-pipeline", 4, priority=1) is not None, "another tenant has its own"
    rig.broker.end_stand_ins(as_tenant("chat-app"), stand_in_key(old(0, holder="h0")))
    rig.drain()
    assert place(rig, "chat-app", 5, holder="h4") is not None


def test_a_drained_model_comes_back_once_the_card_is_free_and_the_cooldown_over():
    rig = Rig(1)
    rig.load("m", 0, tenant="translator", busy=True)
    place(rig, "chat-app", 0)
    rig.run(55)
    lease = comes_back(rig, "chat-app", 0)
    rig.run(250)
    assert rig.done(RestoreResident) == [], "its card is leased"
    rig.release(lease)
    rig.run(55)
    assert rig.done(RestoreResident) == [], "the card is kept for who may want it again"
    rig.run(15)
    assert [(e.resident_id, e.devices) for e in rig.done(RestoreResident)] == [("m", (0,))]


def test_a_drained_model_does_not_come_back_before_the_cooldown_is_over():
    rig = Rig(1)
    rig.load("m", 0, tenant="translator", busy=True)
    place(rig, "chat-app", 0, keep_s=60)  # it never asks again
    rig.run(200)
    assert unloaded(rig) == ["m"] and rig.done(RestoreResident) == []
    rig.run(40)
    assert [e.resident_id for e in rig.done(RestoreResident)] == ["m"]


# -- who is not moved ------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("asker", "model_class"),
    [("chat-app", 1), ("video-pipeline", 2), ("video-pipeline", 1), ("translator", 3)],
)
def test_nobody_is_moved_for_an_equal_or_worse_class(asker, model_class):
    rig = Rig(1)
    rig.load("m", 0, tenant="voice-server", priority=model_class, busy=True)
    assert place(rig, asker, 0) is None
    rig.run(300)
    assert moved(rig) == [] and rig.broker.queue() == []


def test_nobody_is_moved_for_a_tenant_whose_ceiling_is_background_whatever_it_asked():
    rig = more_tenants(1)
    rig.load("m", 0, tenant="translator", busy=True)
    assert place(rig, "batch", 0, priority=1) is None
    rig.run(120)
    assert moved(rig) == []
    assert place(rig, "translator", 0, priority=1) is not None, "a tenant that may is served"


@pytest.mark.parametrize("label", ["never-heard-of-it", None])
def test_nobody_is_moved_for_a_program_that_nobody_mapped(label):
    rig = Rig(1)
    rig.load("m", 0, tenant="translator", busy=True)
    caller = Caller("key:who", "inference", label)
    assert rig.broker.stand_in(caller, old(0, priority=1), keep_s=240) is None
    rig.run(120)
    assert moved(rig) == []


@pytest.mark.parametrize("busy", [True, False])
def test_nobody_moves_a_pinned_model(busy):
    rig = Rig(1)
    rig.load("m", 0, tenant="translator", busy=busy, pinned=True)
    assert place(rig, "chat-app", 0) is None
    rig.run(300)
    assert moved(rig) == []


@pytest.mark.parametrize("busy", [True, False])
def test_a_chat_model_within_its_idle_time_stays_for_an_equal_class(busy):
    rig = Rig(1)
    rig.load("m", 0, tenant="chat-app", priority=1, busy=busy)
    rig.run(600)
    assert place(rig, "video-pipeline", 0, priority=1) is None
    rig.run(600)
    assert moved(rig) == []


@pytest.mark.parametrize("vt2", [True, False])
def test_a_benchmark_whose_client_did_not_opt_in_is_never_cut(vt2):
    rig = Rig(1)
    lease = rig.hold("bench", 0, vacate_url=URL, model_ids=("m",), vt2=vt2, queue=False)
    assert place(rig, "chat-app", 0) is None
    turned_away(rig, "chat-app", 0, priority=1)
    rig.run(900)
    assert lease.standing and rig.done(EndLease) == [] and rig.done(UnloadResident) == []
    assert lease.preemption is None or not lease.preemption.forced


def test_a_notified_holder_is_asked_and_ended_only_after_the_full_window():
    rig = Rig(1)
    lease = rig.hold("translator", 0, **NOTIFIED)
    rig.load("m", 0, tenant="translator", lease_id=lease.id)
    ticket = place(rig, "chat-app", 0)
    assert ticket is not None
    assert [(e.lease_id, e.deadline_s) for e in rig.done(AskToVacate)] == [(lease.id, 180.0)]
    assert lease.preemption is not None and lease.preemption.forced
    rig.run(175)
    assert lease.standing and rig.done(EndLease) == [] and "m" in rig.residents
    rig.run(10)
    assert lease.phase == "preempted"
    assert [(e.lease_id, e.unload) for e in rig.done(EndLease)] == [(lease.id, True)]
    rig.step()
    assert rig.broker.is_ready(ticket.id) is True


def test_the_setting_vt1_preempts_switches_places_off():
    rig = Rig(2, vt1_preempts=False)
    rig.load("m", 0, tenant="translator", busy=True)
    lease = rig.hold("translator", 1, **NOTIFIED)
    assert place(rig, "chat-app", 0) is None
    assert place(rig, "chat-app", 1) is None
    rig.run(300)
    assert moved(rig) == [] and lease.standing


# -- host memory -----------------------------------------------------------------------------


def short_of_memory(cards: int = 4, free: float = 30.0) -> Rig:
    """Plenty of cards; the commit charge is what is missing."""
    rig = more_tenants(cards)
    rig.commit_free = free
    rig.measure()
    return rig


def model(rig: Rig, name: str, device: int, commit_gib: float, **more: Any) -> None:
    more.setdefault("ready_at", rig.now - 100.0)  # past its minimum stay
    rig.load(name, device, tenant="translator", commit_gib=commit_gib, **more)


def test_memory_is_made_by_the_smallest_idle_model_with_enough_on_another_card():
    rig = short_of_memory()
    model(rig, "big", 1, 60)
    model(rig, "enough", 2, 45)
    model(rig, "busy", 3, 50, busy=True)
    ticket = place(rig, "loader", 0)
    assert ticket is not None and "host_memory" in rig.codes(ticket)
    assert unloaded(rig) == ["enough"]
    assert rig.done(DrainResident) == []
    rig.commit_free = 75.0
    rig.run(20)
    assert unloaded(rig) == ["enough"], "nothing more goes"
    assert rig.broker.is_ready(ticket.id) is True


def test_an_old_client_is_told_to_ask_again_while_memory_is_being_freed():
    rig = short_of_memory()
    model(rig, "enough", 2, 45)
    asked = classic.read({"devices": [0]}, as_tenant("loader"), "loader")
    judged = classic.judge(rig.broker, asked)
    rig.drain()
    assert (judged.case, judged.making_room) == ("host_memory", True)
    assert unloaded(rig) == ["enough"]


def test_idle_models_that_only_together_have_enough_go_largest_first_and_one_per_reading():
    rig = short_of_memory()
    model(rig, "small", 1, 15)
    model(rig, "large", 2, 25)
    ticket = place(rig, "heavy", 0)
    assert ticket is not None
    assert unloaded(rig) == ["large"]
    rig.broker.tick()
    rig.drain()
    assert unloaded(rig) == ["large"], "nobody knows yet what the first one gave"
    rig.commit_free = 55.0
    rig.step()
    assert unloaded(rig) == ["large", "small"]
    rig.commit_free = 70.0
    rig.step()
    assert rig.broker.is_ready(ticket.id) is True


def test_for_class_1_a_busy_model_with_enough_is_drained():
    rig = short_of_memory()
    model(rig, "busy", 2, 45, busy=True)
    ticket = place(rig, "loader", 0)
    assert ticket is not None
    assert [e.resident_id for e in rig.done(DrainResident)] == ["busy"]
    rig.run(40)
    assert unloaded(rig) == []
    rig.run(10)
    assert unloaded(rig) == ["busy"]


def test_for_class_1_a_lease_with_enough_is_given_notice_after_the_models():
    rig = short_of_memory(free=200.0)
    lease = rig.hold("translator", 1, notice=True, host_memory_gib=45)
    rig.commit_free = 70.0
    rig.measure()
    ticket = place(rig, "loader", 0)
    assert ticket is not None
    notice = lease.preemption
    assert notice is not None and notice.forced
    assert (notice.resource, notice.for_request) == ("host_memory", ticket.id)
    rig.run(40)
    assert lease.standing
    rig.run(10)
    assert lease.phase == "preempted"
    rig.step()
    assert rig.broker.is_ready(ticket.id) is True


def test_nobody_is_moved_for_memory_when_it_would_still_not_be_enough():
    rig = more_tenants(5)
    lease = rig.hold("translator", 4, notice=True, host_memory_gib=10)
    rig.commit_free = 30.0
    rig.measure()
    model(rig, "one", 1, 10)
    model(rig, "two", 2, 12)
    model(rig, "busy", 3, 20, busy=True)
    assert place(rig, "heavy", 0) is None
    rig.run(120)
    assert moved(rig) == [] and lease.preemption is None


def test_nobody_is_moved_for_memory_who_is_not_of_a_worse_class():
    rig = short_of_memory()
    rig.load("chat", 1, tenant="chat-app", priority=1, commit_gib=60, busy=True)
    assert place(rig, "loader", 0) is None
    assert moved(rig) == []


def test_class_2_makes_memory_of_idle_models_only():
    rig = more_tenants(4)
    lease = rig.hold("translator", 1, notice=True, host_memory_gib=45)
    rig.commit_free = 70.0
    rig.measure()
    model(rig, "busy", 2, 60, busy=True)
    assert place(rig, "requester", 0) is None
    assert moved(rig) == [] and lease.preemption is None
    model(rig, "idle", 3, 60)
    assert place(rig, "requester", 0) is not None
    assert unloaded(rig) == ["idle"]
    assert rig.done(DrainResident) == [] and lease.preemption is None


# -- after a cut, for a holder that never heard of tickets -----------------------------------


def cut_for_a_chat(rig: Rig) -> Lease:
    """The holder of card 0 is cut; returns the lease of the chat that got it."""
    victim = rig.hold("translator", 0, **NOTIFIED)
    ticket = rig.wait("chat-app")
    rig.run(185)
    assert victim.phase == "preempted" and victim.successor_request is None
    return rig.lease_of(ticket)


def refused_for_now(rig: Rig) -> bool:
    """A load by the old holder that names no lease, as a ``vt.1`` program's calls are."""
    try:
        rig.broker.check_call(as_tenant("translator"), loads=True)
    except BrokerRefusal as error:
        assert error.code == "priority_hold", "a code that an old client knows"
        return True
    return False


def test_its_plain_calls_are_refused_only_while_the_cards_are_taken():
    rig = Rig(1)
    chat = cut_for_a_chat(rig)
    assert refused_for_now(rig)
    rig.release(chat)
    rig.step()
    assert not refused_for_now(rig)


def test_its_plain_calls_are_refused_no_longer_than_cut_yield_s():
    rig = Rig(1, cut_yield_s=200)
    cut_for_a_chat(rig)  # it ended at 180
    rig.run(190)
    assert refused_for_now(rig)
    rig.run(10)
    assert not refused_for_now(rig)


# -- fairness --------------------------------------------------------------------------------


def test_one_key_may_queue_only_queue_per_key_requests_whatever_tenants_it_acts_as():
    rig = Rig(1, queue_per_key=3)
    rig.hold("chat-app")

    def ask(key: str, tenant: str) -> Any:
        caller = Caller(f"key:{key}", "inference", tenant)
        return rig.broker.submit(caller, Spec(), queue=True)

    for tenant in ("translator", "video-pipeline", "voice-server"):
        assert isinstance(ask("one", tenant), Request)
    error = rig.refused(ask, "one", "bench")
    assert error.code == "queue_limit" and error.retry_after_s
    assert isinstance(ask("two", "bench"), Request)


# -- switching -------------------------------------------------------------------------------


def busy_machine() -> tuple[Rig, Lease, Lease, list[Request]]:
    """A notice, two drains, a grant not yet claimed, tickets and a place."""
    rig = Rig(4)
    noticed = rig.hold("translator", 0, notice=True)
    rig.load("m", 1, tenant="translator", busy=True)
    first = rig.hold("video-pipeline", 2)
    claimant = rig.wait("translator", 2, job_id="a")
    rig.release(first)
    rig.step()
    pending = rig.lease_of(claimant)
    rig.silent.add(pending.id)
    rig.load("n", 3, tenant="translator", busy=True)
    tickets = [rig.wait("chat-app", 0), rig.wait("chat-app", 1)]
    tickets.append(rig.wait("bench", 0, job_id="b"))
    stand_in = place(rig, "video-pipeline", 3, priority=1)
    assert stand_in is not None
    assert noticed.preemption is not None and pending.phase == "pending_claim"
    assert {e.resident_id for e in rig.done(DrainResident)} == {"m", "n"}
    return rig, noticed, pending, [*tickets, stand_in]


def test_stepping_down_ends_the_tickets_and_takes_every_notice_and_drain_back():
    rig, noticed, pending, tickets = busy_machine()
    before = {x.id for x in rig.standing()}
    rig.broker.step_down()
    fresh = rig.drain()
    for ticket in tickets:
        assert (ticket.phase, ticket.error) == ("failed", "broker_disabled")
    assert {x.id for x in rig.standing()} == before
    assert all(x.foreign and x.preemption is None for x in rig.standing())
    assert (noticed.phase, pending.phase) == ("active", "active")
    assert sorted(e.resident_id for e in fresh if isinstance(e, UndrainResident)) == ["m", "n"]
    assert all(isinstance(e, UndrainResident) for e in fresh), "nothing ends, nothing is unloaded"
    assert set(rig.residents) == {"m", "n"}


def test_stepping_down_twice_is_the_same_as_once():
    rig = busy_machine()[0]
    rig.broker.step_down()
    rig.drain()
    after = json.dumps(rig.broker.snapshot(), sort_keys=True)
    rig.events.clear()
    rig.broker.step_down()
    assert rig.drain() == [] and rig.events == []
    assert json.dumps(rig.broker.snapshot(), sort_keys=True) == after


def test_stepping_up_starts_a_settling_period_in_which_nobody_is_told_to_go():
    rig = Rig(2)
    lease = rig.hold("translator", 0, notice=True)
    rig.run(200)
    rig.broker.step_down()
    rig.broker.step_up()
    rig.drain()
    assert rig.broker.ready() == (False, "settling")
    assert rig.hold("video-pipeline", 1).devices == (1,), "free cards are given out as ever"
    ticket = rig.wait("chat-app", 0)
    rig.run(110)
    assert lease.preemption is None and "settling" in rig.codes(ticket)
    rig.run(15)
    assert lease.preemption is not None


# -- the twin and the restart ----------------------------------------------------------------


def test_a_twin_shares_nothing_that_can_change():
    rig, noticed, pending, tickets = busy_machine()
    rig.broker.take_decisions()
    before = json.dumps(rig.broker.snapshot(), sort_keys=True)
    words = {t.id: (t.phase, list(t.blocked_by)) for t in tickets}
    twin = rig.broker.twin()
    ids = rig.ids

    twin.tick()
    made = twin.submit(as_tenant("voice-server"), Spec(), queue=True)
    assert rig.ids > ids and made.id not in rig.broker.requests, "the Rig's own new_id"
    twin.renew(Caller(pending.actor), pending.id)
    twin.release(Caller(noticed.actor), noticed.id)
    twin.cancel(Caller("key:admin", "admin"), tickets[0].id)
    twin.presence(as_tenant("image-frontend"), True)
    twin.add_override(OWNER, "reserve_devices", devices=[2], tenant="owner", for_s=60)
    twin.observe(rig.reading())
    twin.step_down()

    assert json.dumps(rig.broker.snapshot(), sort_keys=True) == before
    assert {t.id: (t.phase, list(t.blocked_by)) for t in tickets} == words
    assert rig.broker.take_effects() == [] and rig.broker.take_events() == []
    assert rig.broker.take_audit() == [] and rig.broker.take_decisions() == []


def test_a_twin_that_sees_a_gap_in_time_leaves_the_clock_of_the_original():
    rig = Rig(1)
    twin = rig.broker.twin()
    rig.t += 1000
    twin.tick()
    assert twin.now() < rig.broker.now() == pytest.approx(rig.t)


def test_places_outlive_a_restart():
    rig = Rig(1)
    rig.load("m", 0, tenant="translator", busy=True)
    ticket = place(rig, "chat-app", 0, holder="slot-1")
    assert ticket is not None
    data = json.loads(json.dumps(rig.broker.snapshot()))
    rig.broker = Broker.restore(data, rig.policy, rig.clock, new_id=rig.new_id)
    rig.measure()
    back = rig.broker.requests[ticket.id]
    assert (back.stand_in, back.tenant, back.priority, back.waiting) == (
        ticket.stand_in,
        "chat-app",
        1,
        True,
    )
    for _ in range(4):
        rig.run(50)
        again = place(rig, "chat-app", 0, holder="slot-1")
        assert again is not None and again.id == ticket.id
    assert unloaded(rig) == ["m"] and rig.broker.is_ready(ticket.id) is True

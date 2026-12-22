# SPDX-License-Identifier: MIT-0
"""In doubt, no grant (docs/BROKER.md sections 7 and 14)."""

from __future__ import annotations

from dataclasses import replace

import pytest

from studioforge.broker.core import Broker
from studioforge.broker.model import Card, Process, UnloadResident
from tests.unit.broker.test_core_rig import OWNER, Rig, as_tenant


def stranger(device: int = 0, gib: float = 20.0, pid: int = 77, **more) -> Process:
    return Process(device, pid, 1.0, gib, **more)


# -- what the reading says -----------------------------------------------------------------


def test_nothing_is_granted_before_the_first_reading():
    rig = Rig()
    rig.broker = Broker(rig.policy, rig.clock(0.0), new_id=rig.new_id)
    assert rig.broker.ready() == (False, "starting")
    ticket = rig.wait("chat-app")
    assert rig.codes(ticket) == {"probe_unhealthy"}
    rig.step()
    assert ticket.phase == "granted"


def test_one_card_without_memory_means_the_reading_is_broken_and_nothing_is_granted():
    rig = Rig()
    rig.cards[3] = Card(3, "big-32g", 0.0, 0.0)
    rig.step()
    assert rig.broker.ready() == (False, "probe_unhealthy")
    ticket = rig.wait("chat-app", 0)
    assert rig.codes(ticket) == {"probe_unhealthy"}
    error = rig.refused(rig.ask, "chat-app", 1, queue=False)
    assert error.code == "broker_not_ready"


def test_a_card_that_cannot_be_read_is_not_granted_and_the_others_are():
    rig = Rig(2)
    rig.cards[0] = replace(rig.cards[0], free_gib=None)
    rig.step()
    assert rig.wait("chat-app", 0).waiting
    assert rig.hold("chat-app", job_id="x").devices == (1,)


def test_no_notice_runs_out_while_the_reading_is_broken_and_none_is_lost():
    rig = Rig(1)
    victim = rig.hold("translator", notice=True, grace_s=30)
    ticket = rig.wait("chat-app")
    rig.probe_ok = False
    rig.run(120)
    assert victim.phase == "preempting" and ticket.waiting
    rig.probe_ok = True
    rig.run(10)
    assert victim.phase == "preempted"


def test_a_broken_reading_does_not_keep_a_notice_whose_request_has_gone():
    rig = Rig(1)
    victim = rig.hold("translator", notice=True)
    ticket = rig.wait("chat-app")
    rig.probe_ok = False
    rig.step()
    rig.broker.cancel(as_tenant("chat-app"), ticket.id)
    assert victim.phase == "active"


def test_an_old_reading_is_no_reading():
    rig = Rig(1)
    rig.t += 59
    rig.broker.tick()
    rig.t += 59
    rig.broker.tick()
    assert rig.broker.ready() == (False, "probe_unhealthy")


# -- what is really on the card ------------------------------------------------------------


def test_a_card_in_use_by_a_program_outside_the_broker_is_not_granted():
    rig = Rig(1)
    rig.processes = [stranger()]
    rig.step()
    ticket = rig.wait("chat-app")
    assert rig.codes(ticket) == {"memory_not_free"}, "seen once"
    rig.run(10)
    assert rig.codes(ticket) == {"occupied"}, "and seen again"
    assert rig.told("device.occupied")
    rig.processes = []
    rig.run(5)
    assert ticket.phase == "granted"


@pytest.mark.parametrize("refuse", [True, False])
def test_a_vt1_caller_gets_an_occupied_card_only_where_the_owner_wants_the_old_ways(refuse):
    rig = Rig(1, vt1_refuse_occupied=refuse)
    rig.processes = [stranger()]
    rig.run(20)
    ask = {"queue": False, "priority": 1}
    if refuse:
        error = rig.refused(rig.ask, "chat-app", 0, vt2=False, **ask)
        assert error.details["studioforge_code"] == "occupied"
    else:
        rig.refused(rig.ask, "chat-app", 0, **ask)
        assert rig.hold("chat-app", 0, vt2=False, **ask).devices == (0,)


def test_a_program_that_names_itself_may_get_the_card_it_is_already_on():
    rig = Rig(1)
    rig.processes = [stranger()]
    rig.run(20)
    assert rig.hold("chat-app", pids=(77,), min_free_gib=30).devices == (0,)


def test_the_next_holder_waits_until_the_old_ones_memory_is_gone():
    rig = Rig(1)
    rig.processes = [stranger()]
    victim = rig.hold("translator", pids=(77,), notice=True, grace_s=10)
    ticket = rig.wait("chat-app")
    rig.run(60)
    assert victim.phase == "preempted" and ticket.waiting
    late = rig.wait("translator", job_id="new")
    assert rig.codes(late) == {"tenant_not_released"}
    rig.processes = []
    rig.step()
    assert ticket.phase == "granted"


def test_memory_a_model_process_still_holds_after_the_model_is_gone_is_not_free():
    rig = Rig(1)
    rig.processes = [stranger(kind="server")]
    rig.step()
    ticket = rig.wait("chat-app")
    assert ticket.waiting and rig.codes(ticket) == {"memory_not_free"}


def test_a_card_with_too_little_free_memory_is_not_granted():
    rig = Rig(1)
    rig.processes = [stranger(gib=0.4, name="desktop")]
    rig.step()
    assert rig.codes(rig.wait("chat-app", min_free_gib=31.9)) == {"memory_not_free"}


def test_nobody_is_cut_for_memory_the_empty_card_never_had():
    rig = Rig(1)
    rig.processes = [stranger(gib=0.4, kind="desktop")]
    rig.step()
    victim = rig.hold("translator", notice=True)
    ticket = rig.wait("chat-app", min_free_gib=31.9)
    assert victim.preemption is None and ticket.phase == "queued"


def test_a_process_the_lease_did_not_name_marks_the_lease():
    rig = Rig(1)
    lease = rig.hold("translator", pids=(5,))
    rig.processes = [stranger(pid=5), stranger(pid=6, gib=3)]
    rig.run(10)
    assert lease.usage_mismatch and len(rig.told("lease.usage_mismatch")) == 1


# -- holders that die ----------------------------------------------------------------------


def test_a_lease_whose_program_died_ends_within_seconds():
    rig = Rig(1)
    rig.processes = [stranger()]
    lease = rig.hold("translator", pids=(77,))
    rig.silent.add(lease.id)
    rig.step()
    rig.processes = []
    rig.run(5)
    assert lease.standing, "seen once"
    rig.run(5)
    assert (lease.phase, lease.end_reason) == ("expired", "holder_gone")
    assert lease.successor_request is None


@pytest.mark.parametrize("sign", ["renews", "commit"])
def test_a_program_that_only_freed_its_card_for_a_while_is_not_dead(sign):
    rig = Rig(1)
    rig.processes = [stranger()]
    lease = rig.hold("translator", pids=(77,))
    if sign == "commit":
        rig.silent.add(lease.id)
        rig.commit = {77: 4.0}
    rig.step()
    rig.processes = []
    rig.run(60)
    assert lease.standing


# -- host memory ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("free", "gets_it"), [(30, {1, 2, 3}), (20, {1, 2}), (12, {1}), (6, set())]
)
def test_short_host_memory_stops_the_worst_classes_first(free, gets_it):
    rig = Rig(3)
    rig.commit_free = free
    rig.step()
    asks = {1: "chat-app", 2: "video-pipeline", 3: "translator"}
    got = {c for c, t in asks.items() if rig.ask(t, c - 1).__class__.__name__ == "Lease"}
    assert got == gets_it


def test_what_a_grant_declared_counts_in_the_same_round():
    rig = Rig(2)
    rig.commit_free = 60.0
    rig.step()
    rig.hold("video-pipeline", 0, host_memory_gib=40.0)
    ticket = rig.wait("voice-server", 1, priority=2, host_memory_gib=10.0)
    assert rig.codes(ticket) == {"host_memory"}


def test_idle_models_go_when_memory_is_short_but_not_a_chat_model_before_its_time():
    rig = Rig(3)
    rig.load("chat", 0, tenant="chat-app", priority=1, commit_gib=30.0)
    rig.load("busy", 1, busy=True, commit_gib=20.0)
    rig.load("idle", 2, commit_gib=5.0)
    rig.run(65)
    rig.commit_free = 12.0
    rig.run(60)
    assert [(e.resident_id, e.reason) for e in rig.done(UnloadResident)] == [
        ("idle", "host_memory")
    ]


def test_at_critical_one_holder_at_a_time_must_end_its_process():
    rig = Rig(4)
    rig.commit = {1: 10.0, 2: 30.0, 3: 90.0, 4: 90.0}
    small = rig.hold("translator", 0, notice=True, pids=(1,))
    large = rig.hold("bench", 1, notice=True, pids=(2,), grace_s=10)
    person = rig.hold("chat-app", 2, notice=True, pids=(3,))
    closed = rig.hold("voice-server", 3, pids=(4,))
    rig.commit_free = 5.0
    rig.step()
    assert large.preemption.resource == "host_memory" and large.preemption.forced
    assert [x.preemption for x in (small, person, closed)] == [None, None, None]
    rig.run(10)
    assert large.phase == "preempted"


def test_a_memory_notice_is_called_off_when_there_is_room_again():
    rig = Rig(1)
    rig.commit = {1: 10.0}
    lease = rig.hold("translator", notice=True, pids=(1,))
    rig.commit_free = 5.0
    rig.step()
    assert lease.preemption is not None
    rig.commit_free = 12.0
    rig.step()
    assert lease.phase == "active", "short is not critical"


def test_the_next_memory_victim_waits_for_a_reading_made_after_the_first_one_left():
    """Found by the simulator: the old reading, still critical, condemned a second holder."""
    rig = Rig(2)
    rig.commit = {1: 40.0, 2: 10.0}
    first = rig.hold("bench", 0, notice=True, pids=(1,))
    second = rig.hold("translator", 1, notice=True, pids=(2,))
    rig.commit_free = 6.0
    rig.step()
    rig.release(first)
    rig.broker.tick()
    assert second.preemption is None, "nobody has measured what the first one gave back"
    rig.commit = {2: 10.0}
    rig.commit_free = 46.0
    rig.step()
    assert second.preemption is None


def test_the_next_memory_victim_is_told_when_a_new_reading_still_says_critical():
    rig = Rig(2)
    rig.commit = {1: 40.0, 2: 10.0}
    first = rig.hold("bench", 0, notice=True, pids=(1,))
    second = rig.hold("translator", 1, notice=True, pids=(2,))
    rig.commit_free = 6.0
    rig.step()
    rig.release(first)
    rig.step()
    assert second.preemption is not None and second.preemption.resource == "host_memory"


def test_a_job_cut_for_memory_comes_back_only_when_what_it_used_fits():
    """It declared nothing, or too little: what counts is what was measured."""
    rig = Rig(1)
    rig.commit = {1: 40.0}
    lease = rig.hold("bench", notice=True, pids=(1,), host_memory_gib=5.0)
    rig.commit_free = 6.0
    rig.step()
    rig.commit = {1: 2.0}  # it frees most of it before it leaves
    rig.step()
    rig.release(lease)
    rig.commit, rig.commit_free = {}, 46.0
    rig.run(30)
    again = rig.successor(lease)
    assert again.memory_floor_gib == 40.0
    assert again.waiting and rig.codes(again) == {"host_memory"}, "46 - 16 in reserve is 30"
    rig.commit_free = 60.0
    rig.step()
    assert rig.lease_of(again).memory_floor_gib == 40.0
    assert rig.broker.memory.unused_gib == 40.0, "and nobody else is promised that room"


# -- class 1 and host memory ----------------------------------------------------------------


def short_of_memory(**holder) -> tuple[Rig, dict]:
    """Card 1 is free, but only 20 GiB of host memory are left."""
    rig = Rig(3)
    rig.commit = {1: 30.0, 2: 50.0}
    small = rig.hold("bench", 0, pids=(1,), **{"notice": True, **holder})
    better = rig.hold("video-pipeline", 2, notice=True, pids=(2,))
    rig.commit_free = 20.0
    rig.step()
    return rig, {"worst": small, "better": better}


def test_class_1_that_lacks_only_host_memory_moves_one_worse_holder():
    rig, held = short_of_memory()
    ticket = rig.wait("chat-app", 1, host_memory_gib=20.0)
    notice = held["worst"].preemption
    assert (notice.resource, notice.reason_code) == ("host_memory", "host_memory")
    assert (notice.by_priority, notice.for_request) == (1, ticket.id)
    assert held["better"].preemption is None, "one is enough, and the worst class goes first"
    assert ticket.phase == "preparing" and rig.codes(ticket) == {"host_memory"}
    assert rig.wait("translator", 1, job_id="x").waiting, "the card is kept meanwhile"
    rig.release(held["worst"])
    rig.commit, rig.commit_free = {2: 50.0}, 50.0
    rig.step()
    assert rig.lease_of(ticket).devices == (1,)
    assert rig.successor(held["worst"]).memory_floor_gib == 30.0


def test_the_memory_notice_for_class_1_goes_away_with_its_request():
    rig, held = short_of_memory()
    ticket = rig.wait("chat-app", 1, host_memory_gib=20.0)
    rig.broker.cancel(as_tenant("chat-app"), ticket.id)
    assert held["worst"].phase == "active"


def test_nobody_ends_a_program_for_class_1_when_that_would_not_be_enough():
    rig, held = short_of_memory()
    ticket = rig.wait("chat-app", 1, host_memory_gib=100.0)
    assert [x.preemption for x in held.values()] == [None, None]
    assert ticket.phase == "queued" and rig.codes(ticket) == {"host_memory"}


def test_the_better_class_goes_when_only_its_memory_is_enough():
    rig, held = short_of_memory()
    rig.wait("chat-app", 1, host_memory_gib=50.0)
    assert held["worst"].preemption is None and held["better"].preemption is not None


def test_memory_moves_no_holder_that_may_only_be_asked_and_none_inside_its_guard():
    rig, held = short_of_memory(notice=False)
    rig.renew(held["better"], no_preempt_for_s=600)
    ticket = rig.wait("chat-app", 1, host_memory_gib=20.0)
    rig.run(120)
    assert [x.preemption for x in held.values()] == [None, None] and ticket.waiting


def test_only_class_1_moves_a_holder_for_memory():
    rig, held = short_of_memory()
    ticket = rig.wait("voice-server", 1, priority=2, host_memory_gib=20.0)
    rig.run(150)
    assert ticket.waiting and held["worst"].preemption is None


def test_an_idle_model_goes_for_memory_before_a_running_job_does():
    rig, held = short_of_memory()
    rig.commit_free = 200.0
    rig.load("m", 1, priority=2, commit_gib=30.0)
    rig.run(150)
    rig.commit_free = 20.0
    rig.step()
    ticket = rig.wait("chat-app", 1, host_memory_gib=20.0)
    assert [e.resident_id for e in rig.done(UnloadResident)] == ["m"]
    assert held["worst"].preemption is None and ticket.phase == "preparing"


def test_a_card_and_the_memory_come_from_one_holder_when_it_has_both():
    rig = Rig(2)
    rig.commit = {1: 30.0, 2: 30.0}
    first = rig.hold("bench", 0, notice=True, pids=(1,))
    second = rig.hold("translator", 1, notice=True, pids=(2,))
    rig.commit_free = 20.0
    rig.step()
    rig.wait("chat-app", 1, host_memory_gib=20.0)
    assert second.preemption.resource == "host_memory" and first.preemption is None


def test_a_card_notice_that_turns_into_one_for_memory_starts_its_grace_again():
    """Giving back the card is less than ending the program."""
    rig = Rig(1)
    rig.commit = {1: 30.0}
    lease = rig.hold("translator", notice=True, pids=(1,), grace_s=60)
    rig.wait("chat-app", host_memory_gib=20.0)
    assert lease.preemption.resource == "gpu"
    rig.run(40)
    rig.commit_free = 20.0
    rig.step()
    assert lease.preemption.resource == "host_memory"
    assert lease.preemption.deadline_at == rig.now + 60


def test_an_impossible_request_queued_without_a_reading_says_so_and_takes_part_in_nothing():
    rig = Rig(2)
    rig.probe_ok = False
    rig.step()
    ticket = rig.wait("chat-app", cards=3)
    rig.probe_ok = True
    rig.step()
    assert rig.codes(ticket) == {"no_fit"} and ticket.set_aside == ()
    held = rig.hold("translator", 0, notice=True)
    rig.run(50)
    assert held.preemption is None and rig.codes(ticket) == {"no_fit"}
    rig.run(20)
    assert (ticket.phase, ticket.error) == ("failed", "unsatisfiable")


# -- vt.1 leases of the book ---------------------------------------------------------------


def foreign(rig: Rig, tenant: str, *devices: int, **more):
    other = Rig(4)
    other.ids = 500
    lease = other.hold(tenant, *devices, vt2=False, queue=False, **more)
    lease = replace(lease, id=f"book-{devices[0]}", created_at=rig.now, renewed_at=rig.now)
    rig.broker.observe_foreign_lease(lease)
    rig.drain()
    return rig.broker.leases[lease.id]


def test_a_lease_of_the_book_holds_its_cards_until_the_book_lets_it_go():
    rig = Rig(1)
    lease = foreign(rig, "translator", 0)
    ticket = rig.wait("chat-app")
    rig.run(600)
    assert lease.standing and ticket.waiting
    rig.broker.foreign_lease_gone(lease.id)
    rig.step()
    assert ticket.phase == "granted"


def test_seeing_a_lease_of_the_book_again_does_not_forget_its_notice():
    rig = Rig(1)
    lease = foreign(rig, "translator", 0, vacate_url="http://127.0.0.1/x", model_ids=("m",))
    rig.wait("chat-app")
    notice = lease.preemption
    assert notice is not None and notice.forced
    rig.broker.observe_foreign_lease(replace(lease, preemption=None, phase="active"))
    assert rig.broker.leases[lease.id].preemption is notice


def test_the_machine_sleeping_extends_every_running_time():
    rig = Rig(1)
    victim = rig.hold("translator", notice=True, grace_s=60)
    rig.wait("chat-app")
    rig.run(20)
    rig.t += 7200
    rig.broker.tick()
    assert victim.phase == "preempting"
    assert victim.preemption.deadline_at - rig.now == pytest.approx(35)


def test_a_reservation_is_wall_clock_and_does_not_wait_for_a_sleeping_machine():
    rig = Rig(1)
    rig.broker.add_override(
        OWNER, "reserve_devices", devices=(0,), until_wall=rig.wall0 + rig.t + 600
    )
    rig.t += 7200
    rig.broker.tick()
    assert not rig.broker.overrides

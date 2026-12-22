# SPDX-License-Identifier: MIT-0
"""Who may cut whom, when, and what comes after (docs/BROKER.md section 4)."""

from __future__ import annotations

import pytest

from studioforge.broker.model import (
    AskToVacate,
    BrokerRefusal,
    Caller,
    EndLease,
    Lease,
    Process,
)
from tests.unit.broker.test_core_rig import Rig, as_tenant

URL = "http://127.0.0.1/vacate"


def test_an_equal_or_worse_class_never_gets_a_notice_out():
    rig = Rig(1)
    victim = rig.hold("video-pipeline", notice=True)
    rig.run(600)
    same, worse = rig.wait("voice-server", priority=2), rig.wait("translator")
    rig.run(600)
    assert victim.phase == "active"
    assert same.waiting and worse.waiting


def test_a_free_card_is_used_before_anybody_is_cut():
    rig = Rig(2)
    victim = rig.hold("translator", 0, notice=True)
    assert rig.hold("chat-app").devices == (1,)
    assert victim.preemption is None


def test_a_victim_has_run_two_minutes_unless_class_1_asks():
    rig = Rig(2)
    first, second = rig.hold("translator", 0, notice=True), rig.hold("translator", 1, notice=True)
    requested = rig.wait("video-pipeline", 0)
    rig.wait("chat-app", 1)
    assert first.preemption is None and second.preemption is not None
    assert requested.blocked_by[0]["until_in_s"] == pytest.approx(120)
    rig.run(120)
    assert first.preemption is not None


def test_the_victim_is_the_worst_class_then_the_one_that_loses_least():
    rig = Rig(3)
    better = rig.hold("video-pipeline", 0, notice=True)
    stale, saved = rig.hold("translator", 1, notice=True), rig.hold("bench", 2, notice=True)
    rig.run(300)
    rig.renew(saved, checkpoint=True)
    rig.wait("chat-app")
    assert saved.preemption is not None
    assert better.preemption is None and stale.preemption is None


def test_one_big_victim_is_cut_rather_than_two_small_ones():
    rig = Rig(4)
    small = [rig.hold("translator", d, notice=True) for d in (0, 1)]
    big = rig.hold("voice-server", 2, 3, notice=True)
    rig.run(150)
    rig.wait("video-pipeline", cards=2)
    assert big.preemption is not None
    assert [x.preemption for x in small] == [None, None]


def test_nobody_is_cut_for_a_request_that_still_could_not_start():
    rig = Rig(2)
    victim = rig.hold("translator", 0, notice=True)
    rig.hold("bench", 1)
    rig.run(150)
    ticket = rig.wait("video-pipeline", cards=2)
    rig.run(60)
    assert ticket.phase == "queued" and victim.preemption is None


def test_the_grace_is_the_one_the_client_declared_within_the_limits():
    rig = Rig(3)
    leases = [rig.hold("translator", d, notice=True, grace_s=g) for d, g in enumerate((1, 60, 900))]
    for d in range(3):
        rig.wait("chat-app", d, job_id=str(d))
    graces = [x.preemption.deadline_at - x.preemption.started_at for x in leases]
    assert graces == [5, 60, 180]


def test_a_notice_nobody_needs_any_more_is_withdrawn():
    rig = Rig(1)
    victim = rig.hold("translator", notice=True)
    ticket = rig.wait("chat-app")
    assert victim.phase == "preempting"
    rig.broker.cancel(as_tenant("chat-app"), ticket.id)
    assert (victim.phase, victim.preemption) == ("active", None)
    rig.run(120)
    assert victim.standing


def test_a_notice_is_withdrawn_when_another_card_comes_free_first():
    rig = Rig(2)
    victim, other = rig.hold("translator", 0, notice=True), rig.hold("video-pipeline", 1)
    ticket = rig.wait("chat-app")
    rig.release(other)
    rig.step()
    assert rig.lease_of(ticket).devices == (1,)
    assert victim.preemption is None


def test_a_holder_that_becomes_as_good_as_the_asker_is_not_cut():
    rig = Rig(1)
    victim = rig.hold("translator", notice=True, grace_s=30)
    rig.run(150)
    rig.wait("video-pipeline")
    assert victim.preemption is not None
    rig.renew(victim, priority=2)
    assert victim.preemption is None
    rig.run(60)
    assert victim.phase == "active"


def test_a_better_request_takes_over_a_plan_and_the_first_keeps_its_place():
    rig = Rig(1)
    victim = rig.hold("translator", notice=True, grace_s=60)
    rig.run(150)
    first = rig.wait("video-pipeline")
    deadline = victim.preemption.deadline_at
    rig.run(20)
    better = rig.wait("chat-app")
    assert (first.phase, better.phase) == ("queued", "preparing")
    assert rig.codes(first) == {"ahead_in_queue"}
    assert victim.preemption.deadline_at == deadline, "the holder is not given notice twice"
    assert victim.preemption.by_priority == 1
    rig.broker.cancel(as_tenant("chat-app"), better.id)
    assert first.phase == "preparing"


def test_a_notice_passes_to_another_request_that_may_cut_too_and_keeps_its_deadline():
    """Seen in the random test, seed 270: the first asker left in the tick of the deadline."""
    rig = Rig(1)
    victim = rig.hold("translator", notice=True, grace_s=60)
    rig.run(150)
    first, second = rig.wait("chat-app"), rig.wait("video-pipeline")
    rig.run(58)
    rig.broker.cancel(as_tenant("chat-app"), first.id)
    assert victim.preemption.for_request == second.id
    rig.run(5)
    assert victim.phase == "preempted"
    assert rig.audit[-1].new["for_request"] == second.id


# -- leaving -------------------------------------------------------------------------------


def test_leaving_during_a_notice_queues_the_successor_with_the_original_time():
    rig = Rig(1)
    victim = rig.hold("translator", notice=True)
    rig.run(200)
    asker = rig.wait("chat-app")
    rig.release(victim)
    assert (victim.phase, victim.end_reason) == ("preempted", "preempted")
    successor = rig.successor(victim)
    assert successor.created_at == victim.requested_at < asker.created_at
    assert successor.predecessor_lease == victim.id
    rig.step()
    assert rig.lease_of(asker).standing and successor.waiting


def test_leaving_during_a_notice_can_say_that_the_job_is_done():
    rig = Rig(1)
    victim = rig.hold("translator", notice=True)
    rig.wait("chat-app")
    rig.release(victim, requeue=False)
    assert (victim.phase, victim.successor_request) == ("preempted", None)


def test_yielding_early_ends_as_yielded_and_queues_a_successor():
    rig = Rig(1)
    lease = rig.hold("translator")
    rig.release(lease, requeue=True)
    assert (lease.phase, lease.end_reason) == ("released", "yielded")
    assert rig.successor(lease).waiting


def test_a_plain_release_queues_nothing():
    rig = Rig(1)
    lease = rig.hold("translator", notice=True)
    rig.release(lease)
    assert (lease.end_reason, lease.successor_request) == ("released", None)


def test_a_renewal_after_the_cut_says_preempted_and_names_the_successor():
    rig = Rig(1)
    victim = rig.hold("translator", notice=True, grace_s=10)
    rig.wait("chat-app")
    rig.run(15)
    error = rig.refused(rig.renew, victim)
    assert (error.code, error.retry_after_s) == ("preempted", 5)
    assert error.details["successor_request"] == victim.successor_request
    assert rig.refused(rig.release, victim).code == "lease_not_found"
    (note,) = rig.audit
    assert (note.action, note.target) == ("broker.preempted", f"leases/{victim.id}")
    assert note.old == {"priority": 3, "devices": [0]}
    assert note.new["by_priority"] == 1 and note.new["forced"] is True
    assert rig.done(EndLease)[-1].unload


# -- leases that did not opt in ------------------------------------------------------------


@pytest.mark.parametrize("tenant", ["translator", "bench"])
def test_a_client_that_did_not_opt_in_is_never_cut(tenant):
    rig = Rig(1)
    lease = rig.hold(tenant)
    ticket = rig.wait("chat-app")
    rig.run(600)
    assert lease.phase == "active" and lease.preempt_mode == "ask"
    assert rig.codes(ticket) == {"held"}


def test_a_holder_with_a_vacate_url_is_asked_once_and_again_only_after_a_pause():
    rig = Rig(1)
    lease = rig.hold("translator", vacate_url=URL)
    rig.wait("chat-app")
    assert lease.preemption is not None and not lease.preemption.forced
    rig.run(175)
    assert lease.phase == "preempting" and len(rig.done(AskToVacate)) == 1
    rig.run(10)
    assert (lease.phase, lease.preemption) == ("active", None)
    rig.run(150)
    assert len(rig.done(AskToVacate)) == 1
    rig.run(30)
    assert len(rig.done(AskToVacate)) == 2
    assert rig.done(AskToVacate)[0].deadline_s == 180


def test_the_servers_own_models_are_unloaded_after_the_whole_vacate_window():
    rig = Rig(1)
    lease = rig.hold("voice-server", vacate_url=URL, model_ids=("example/voice",))
    rig.load("m", 0, lease_id=lease.id, busy=True)
    ticket = rig.wait("chat-app")
    assert lease.preempt_mode == "unload" and lease.preemption.forced
    assert len(rig.done(AskToVacate)) == 1
    rig.run(175)
    assert lease.standing
    rig.run(10)
    assert (lease.phase, lease.successor_request) == ("preempted", None)
    assert rig.lease_of(ticket).standing


def test_a_benchmark_tenant_is_asked_at_most_even_with_its_models_on_the_server():
    rig = Rig(1)
    lease = rig.hold("bench", vacate_url=URL, model_ids=("example/judge",))
    rig.wait("chat-app")
    rig.run(1000)
    assert lease.preempt_mode == "ask" and lease.standing


def test_a_better_asker_that_can_cut_leaves_those_alone_that_can_only_be_asked():
    rig = Rig(2)
    asked, cut = rig.hold("translator", 0, vacate_url=URL), rig.hold("translator", 1, notice=True)
    rig.wait("chat-app")
    assert cut.preemption is not None and asked.preemption is None


# -- the guard -----------------------------------------------------------------------------


def test_a_guard_holds_off_even_class_1_and_the_ticket_says_until_when():
    rig = Rig(1)
    lease = rig.hold("video-pipeline", notice=True)
    rig.renew(lease, no_preempt_for_s=600)
    ticket = rig.wait("chat-app")
    (block,) = ticket.blocked_by
    assert block["code"] == "guarded" and block["until_in_s"] == pytest.approx(600)
    assert block["until"] == pytest.approx(rig.wall0 + rig.t + 600)
    rig.run(595)
    assert lease.preemption is None
    rig.run(10)
    assert lease.preemption is not None


def test_a_checkpoint_ends_the_guard_and_the_same_reply_has_the_notice():
    rig = Rig(1)
    lease = rig.hold("video-pipeline", notice=True)
    rig.renew(lease, no_preempt_for_s=600)
    rig.wait("chat-app")
    reply = rig.renew(lease, checkpoint=True, no_preempt_for_s=600)
    assert reply.preemption is not None and reply.guard_until is None


def test_a_second_guard_needs_a_checkpoint_in_between():
    rig = Rig(1)
    lease = rig.hold("video-pipeline", notice=True)
    rig.renew(lease, no_preempt_for_s=60)
    rig.run(65)
    assert rig.refused(rig.renew, lease, no_preempt_for_s=60).code == "no_preempt_too_long"
    assert rig.renew(lease, checkpoint=True, no_preempt_for_s=60).guard_until is not None


def test_a_guard_lasts_75_minutes_for_class_2_and_20_for_class_3_and_class_1_has_none():
    rig = Rig(3)
    background, requested = rig.hold("translator", 0), rig.hold("video-pipeline", 1)
    person = rig.hold("chat-app", 2)
    assert rig.refused(rig.renew, person, no_preempt_for_s=9).code == "priority_not_allowed"
    assert rig.refused(rig.renew, requested, no_preempt_for_s=4501).code == "no_preempt_too_long"
    assert rig.refused(rig.renew, background, no_preempt_for_s=1201).code == "no_preempt_too_long"
    assert rig.renew(background, no_preempt_for_s=1200).guard_until is not None
    assert rig.renew(requested, no_preempt_for_s=4500).guard_until is not None


def test_the_guard_of_background_work_holds_against_class_2_and_not_against_class_1():
    rig = Rig(1)
    lease = rig.hold("translator", notice=True)
    rig.run(150)
    rig.renew(lease, no_preempt_for_s=600)
    requested = rig.wait("video-pipeline")
    assert rig.codes(requested) == {"guarded"} and lease.preemption is None
    rig.wait("chat-app")
    assert lease.preemption is not None and lease.preemption.forced


def test_a_guard_outlives_a_notice_that_passed_it_and_was_withdrawn():
    """Found by the random test, seeds 150 and 280: the owner's notice took the guard with it, so
    the next one to ask could cut a lease that was still guarded."""
    rig = Rig(1)
    lease = rig.hold("translator", notice=True)
    rig.run(150)
    rig.renew(lease, no_preempt_for_s=600)
    person = rig.wait("chat-app")
    assert lease.preemption is not None
    rig.broker.cancel(as_tenant("chat-app"), person.id)
    requested = rig.wait("video-pipeline")
    assert lease.preemption is None and rig.codes(requested) == {"guarded"}


def test_a_checkpoint_that_was_overtaken_is_ignored():
    """It left the client before the guard was set, and arrives after it."""
    rig = Rig(1)
    lease = rig.hold("video-pipeline", notice=True)
    rig.renew(lease, checkpoint=True, checkpoint_seq=7, no_preempt_for_s=600)
    rig.renew(lease, checkpoint=True, checkpoint_seq=7)
    rig.renew(lease, checkpoint=True, checkpoint_seq=6)
    assert lease.guard_until is not None
    rig.renew(lease, checkpoint=True, checkpoint_seq=8)
    assert lease.guard_until is None


def test_a_benchmark_runs_ten_minutes_before_class_2_may_cut_it():
    rig = Rig(1)
    lease = rig.hold("bench", notice=True)
    rig.wait("video-pipeline")
    rig.run(595)
    assert lease.preemption is None
    rig.run(10)
    assert lease.preemption is not None


# -- delivery ------------------------------------------------------------------------------


def test_the_grace_runs_from_the_reply_that_shows_the_notice():
    rig = Rig(1, notice_delivery_s=20)
    lease = rig.hold("translator", notice=True, grace_s=60)
    rig.silent.add(lease.id)
    rig.wait("chat-app")
    notice = lease.preemption
    assert notice.deadline_at == rig.now + 80 and notice.delivered_at is None
    rig.run(10)
    rig.renew(lease)
    assert notice.delivered_at == rig.now and notice.deadline_at == rig.now + 60
    rig.run(55)
    assert lease.standing
    rig.run(10)
    assert lease.phase == "preempted"


def test_a_notice_nobody_comes_to_see_waits_twenty_seconds_longer_and_no_more():
    rig = Rig(1, notice_delivery_s=20)
    lease = rig.hold("translator", notice=True, grace_s=30, ttl_s=None)
    rig.silent.add(lease.id)
    rig.wait("chat-app")
    rig.run(45)
    assert lease.standing
    rig.run(5)
    assert lease.phase == "preempted"


def test_seeing_the_notice_late_never_moves_the_deadline_past_what_was_announced():
    rig = Rig(1, notice_delivery_s=20)
    lease = rig.hold("translator", notice=True, grace_s=60)
    rig.silent.add(lease.id)
    rig.wait("chat-app")
    announced = lease.preemption.deadline_at
    rig.run(40)
    rig.renew(lease)
    assert lease.preemption.deadline_at == announced


def test_an_open_event_stream_delivers_a_notice_too():
    rig = Rig(1, notice_delivery_s=20)
    lease = rig.hold("translator", notice=True, grace_s=60)
    rig.wait("chat-app")
    before = lease.preemption.seq
    rig.broker.mark_delivered(lease.id)
    rig.drain()
    assert lease.preemption.deadline_at == rig.now + 60
    assert lease.preemption.seq == before + 1, "the deadline came nearer"
    assert [e.data["seq"] for e in rig.told("lease.preempt_notice")] == [before, before + 1]


def test_a_forced_notice_after_an_asked_one_has_a_new_id_and_a_higher_seq():
    rig = Rig(1)
    lease = rig.hold("translator", notice=True, vacate_url=URL)
    rig.run(150)
    rig.refused(rig.ask, "chat-app", 0, queue=False, vt2=False, priority=1)
    asked = lease.preemption
    assert not asked.forced
    rig.wait("chat-app")
    forced = lease.preemption
    assert forced.forced and forced.id != asked.id and forced.seq > asked.seq


def test_asking_for_fewer_cards_is_told_with_a_higher_seq_and_the_same_deadline():
    rig = Rig(2)
    lease = rig.hold("translator", 0, 1, notice=True, can_shrink=True)
    rig.wait("chat-app", 0, job_id="a")
    second = rig.wait("chat-app", 1, job_id="b")
    first = lease.preemption
    seq, deadline = first.seq, first.deadline_at
    rig.broker.cancel(as_tenant("chat-app"), second.id)
    assert lease.preemption.id == first.id and lease.preemption.devices == (0,)
    assert lease.preemption.seq == seq + 1 and lease.preemption.deadline_at == deadline


def test_models_are_unloaded_only_for_a_tenant_that_has_a_row():
    """``notified`` is what the owner wrote down, never what was guessed from a label."""
    rig = Rig(1)
    lease = rig.hold("stranger", vacate_url=URL, model_ids=("m",))
    assert lease.preempt_mode == "ask"
    rig.wait("chat-app")
    rig.run(200)
    assert lease.standing


# -- calls under a lease -------------------------------------------------------------------


def judge(rig: Rig, caller: Caller, **more) -> str | None:
    try:
        rig.broker.check_call(caller, **{"loads": True, **more})
    except BrokerRefusal as refusal:
        return refusal.code
    return None


def cut_one(rig: Rig, **more) -> Lease:
    lease = rig.hold("translator", notice=True, grace_s=5, **more)
    rig.wait("chat-app", job_id="cutter")
    rig.run(10)
    assert lease.phase == "preempted"
    return lease


def test_a_load_during_a_forced_notice_is_refused_and_a_running_model_goes_on():
    rig = Rig(1)
    lease = rig.hold("translator", notice=True)
    caller = as_tenant("translator")
    assert judge(rig, caller, lease_id=lease.id) is None
    rig.wait("chat-app")
    assert judge(rig, caller, lease_id=lease.id) == "preempting"
    assert judge(rig, caller, lease_id=lease.id, loads=False) is None


def test_the_plain_calls_of_a_holder_that_was_cut_are_refused_until_it_has_a_newer_lease():
    """Its model would come back outside any lease, on the card that was just given away."""
    rig = Rig(2)
    rig.hold("chat-app", 1, job_id="x")
    lease = cut_one(rig)
    caller = as_tenant("translator")
    assert judge(rig, caller, loads=False) == "preempted"
    assert judge(rig, caller, lease_id=lease.id) == "preempted"
    assert judge(rig, Caller(caller.actor)) is None, "no label: never a new code"
    assert judge(rig, as_tenant("bench")) is None
    for held in [x for x in rig.standing() if x.tenant == "chat-app"]:
        rig.release(held)
    rig.run(10)
    assert rig.successor(lease).phase == "granted"
    assert judge(rig, caller) is None


def test_the_plain_calls_go_on_when_the_successor_ticket_has_ended():
    rig = Rig(1)
    lease = cut_one(rig)
    rig.broker.cancel(as_tenant("translator"), lease.successor_request)
    assert judge(rig, as_tenant("translator")) is None


# -- behind the request it was cut for -----------------------------------------------------


def test_a_job_that_has_waited_very_long_still_stays_behind_the_request_it_was_cut_for():
    """Its waiting counts on over the cut, which would make it ``reserved`` at once."""
    rig = Rig(1, aged_after_s=100, reserved_after_s=300, cut_yield_s=600)
    blocker = rig.hold("chat-app")
    old = rig.wait("translator", notice=True, grace_s=5)
    rig.run(400)
    rig.release(blocker)
    rig.step()
    lease = rig.lease_of(old)
    rig.run(130)
    rig.processes = [Process(0, 77, 1.0, 20.0)]  # somebody sits down on the card meanwhile
    asker = rig.wait("video-pipeline")
    rig.run(20)
    assert lease.phase == "preempted"
    again = rig.successor(lease)
    assert rig.broker.aging(again.id) == "reserved"
    assert rig.broker.queue() == [asker, again]
    assert again.behind == asker.id
    rig.run(600)
    assert rig.broker.queue() == [again, asker], "for half an hour, not for ever"


def test_waiting_time_is_kept_over_cuts_and_time_held_does_not_count():
    rig = Rig(1)
    blocker = rig.hold("chat-app")
    first = rig.wait("translator", notice=True)
    rig.run(300)
    rig.release(blocker)
    rig.step()
    lease = rig.lease_of(first)
    rig.run(500)
    rig.wait("chat-app")
    rig.release(lease)
    again = rig.successor(lease)
    assert rig.broker.waited_total_s(again.id) == pytest.approx(305)
    rig.run(100)
    assert rig.broker.waited_total_s(again.id) == pytest.approx(405)


def test_a_guard_cannot_be_put_up_against_a_notice_that_runs():
    rig = Rig(1)
    lease = rig.hold("video-pipeline", notice=True, grace_s=30)
    rig.wait("chat-app")
    assert rig.renew(lease, no_preempt_for_s=600).guard_until is None
    rig.run(35)
    assert lease.phase == "preempted"


# -- the hourly limit ----------------------------------------------------------------------


def test_class_2_cuts_the_same_tenant_three_times_an_hour_and_class_1_as_often_as_needed():
    rig = Rig(5)
    held = [rig.hold("translator", d, notice=True, job_id=str(d)) for d in range(5)]
    rig.run(150)
    asks = [rig.wait("video-pipeline", d, job_id=str(d)) for d in range(4)]
    assert [x.preemption is not None for x in held] == [True, True, True, False, False]
    (block,) = asks[3].blocked_by
    assert block["code"] == "preempt_limit" and block["until_in_s"] == pytest.approx(3600)
    rig.wait("chat-app", 4)
    assert held[4].preemption is not None


def test_a_withdrawn_notice_does_not_count_as_a_cut():
    rig = Rig(1)
    held = rig.hold("translator", notice=True)
    rig.run(150)
    for _ in range(5):
        ticket = rig.wait("video-pipeline")
        assert held.preemption is not None
        rig.broker.cancel(as_tenant("video-pipeline"), ticket.id)


# -- giving back some ----------------------------------------------------------------------


def test_giving_back_is_for_leases_that_said_so_and_never_for_all_cards():
    rig = Rig(3)
    plain = rig.hold("translator", 0, 1)
    assert rig.refused(rig.renew, plain, release_devices=(0,)).param == "release_devices"
    able = rig.hold("bench", 2, can_shrink=True)
    assert rig.refused(rig.renew, able, release_devices=(2,)).param == "release_devices"


def test_more_cards_than_first_asked_for_get_the_full_grace_again():
    rig = Rig(3)
    victim = rig.hold("translator", 0, 1, 2, notice=True, can_shrink=True, grace_s=60)
    rig.wait("chat-app", 0, job_id="a")
    rig.run(40)
    rig.wait("chat-app", 1, job_id="b")
    assert victim.preemption.devices == (0, 1)
    assert victim.preemption.deadline_at == rig.now + 60

# SPDX-License-Identifier: MIT-0
"""Overrides, reservations, preemption by hand, policy and presence (sections 9 to 11)."""

from __future__ import annotations

import pytest

from studioforge.broker.model import Caller, Claim, RestoreResident, Spec, UnloadResident
from tests.unit.broker.test_core_rig import ADMIN, NOON, OWNER, Rig, as_tenant, policy

OTHER_ADMIN = Caller("key:admin2", "admin")
URL = "http://127.0.0.1/vacate"


def reserve(rig: Rig, *devices: int, by: Caller = OWNER, **more):
    try:
        return rig.broker.add_override(by, "reserve_devices", devices=devices, **more)
    finally:
        rig.drain()


# -- reservations --------------------------------------------------------------------------


@pytest.mark.parametrize("whose", ["owner", None])
def test_a_card_reserved_for_the_owner_goes_to_no_program_whatever_its_class(whose):
    rig = Rig(1)
    reserve(rig, 0, tenant=whose, until_wall=NOON + 600)
    ticket = rig.wait("chat-app")
    (block,) = ticket.blocked_by
    assert (block["code"], block["until"]) == ("reserved", pytest.approx(NOON + 600))
    rig.run(610)
    assert rig.lease_of(ticket).standing


def test_a_card_reserved_for_a_tenant_goes_to_that_tenant_only():
    rig = Rig(1)
    reserve(rig, 0, tenant="translator")
    assert rig.wait("chat-app").waiting
    assert rig.hold("translator").devices == (0,)


def test_a_vt1_caller_is_told_that_the_card_is_reserved():
    rig = Rig(1)
    reserve(rig, 0, tenant="owner")
    error = rig.refused(rig.ask, "chat-app", 0, queue=False, vt2=False, priority=1)
    assert (error.code, error.details["studioforge_code"]) == ("lease_conflict", "reserved")


def test_without_preempt_present_holders_stay_in_peace():
    rig = Rig(1)
    lease = rig.hold("translator", notice=True)
    reserve(rig, 0, tenant="owner")
    rig.run(300)
    assert lease.phase == "active"


def test_with_preempt_every_holder_that_can_be_cut_leaves_even_class_1_under_a_guard():
    rig = Rig(3)
    person = rig.hold("chat-app", 0, notice=True)
    guarded = rig.hold("video-pipeline", 1, notice=True)
    rig.renew(guarded, no_preempt_for_s=3600)
    stuck = rig.hold("translator", 2)
    reserve(rig, 0, 1, 2, tenant="owner", preempt=True)
    assert person.preemption.reason_code == guarded.preemption.reason_code == "reservation"
    assert person.preemption.by_priority is None
    rig.run(60)
    assert person.phase == guarded.phase == "preempted"
    assert stuck.phase == "active"


def test_clearing_a_reservation_calls_its_notices_off():
    rig = Rig(1)
    lease = rig.hold("translator", notice=True)
    mark = reserve(rig, 0, tenant="owner", preempt=True)
    assert lease.preemption is not None
    rig.broker.clear_override(OWNER, mark.id)
    assert lease.phase == "active"


def test_models_leave_a_reserved_card_and_come_back_only_after_it():
    rig = Rig(1)
    rig.load("p", 0, pinned=True, priority=1, tenant="chat-app")
    mark = reserve(rig, 0, tenant="owner", preempt=True)
    assert rig.done(UnloadResident)[0].reason == "reservation"
    rig.run(600)
    assert not rig.done(RestoreResident)
    rig.broker.clear_override(OWNER, mark.id)
    rig.drain()
    rig.step()
    assert rig.done(RestoreResident)


def test_two_reservations_never_cover_one_card_at_the_same_time():
    rig = Rig()
    reserve(rig, 0, 1, tenant="owner", until_wall=NOON + 600)
    error = rig.refused(reserve, rig, 1, tenant=None)
    assert error.code == "override_conflict"
    assert reserve(rig, 1, tenant=None, from_wall=NOON + 600).devices == (1,)


def test_a_reservation_that_is_over_is_in_nobodys_way():
    rig = Rig()
    reserve(rig, 0, tenant="owner", until_wall=NOON + 10)
    rig.t += 10
    assert reserve(rig, 0, tenant=None).devices == (0,)


def test_a_key_must_say_until_when():
    rig = Rig()
    error = rig.refused(reserve, rig, 0, by=ADMIN, tenant="owner")
    assert (error.code, error.param) == ("invalid_request_error", "until")


def test_a_key_clears_only_its_own_and_only_the_owner_what_was_set_at_the_panel():
    rig = Rig()
    by_key = reserve(rig, 0, by=ADMIN, tenant="owner", until_wall=NOON + 60)
    by_panel = reserve(rig, 1, tenant="owner")
    for caller, mark in ((OTHER_ADMIN, by_key), (ADMIN, by_panel)):
        error = rig.refused(rig.broker.clear_override, caller, mark.id)
        assert error.code == "not_your_override"
    rig.broker.clear_override(ADMIN, by_key.id)
    rig.broker.clear_override(OWNER, by_panel.id)
    error = rig.refused(rig.broker.clear_override, OWNER, by_panel.id)
    assert error.code == "override_not_found"


def test_overrides_need_the_scope_admin():
    rig = Rig()
    error = rig.refused(reserve, rig, 0, by=as_tenant("bench"), tenant="bench")
    assert error.code == "permission_denied"


# -- priority, outrank, pause --------------------------------------------------------------


def test_a_priority_override_replaces_the_class_and_ends_the_clamp():
    rig = Rig(1)
    rig.hold("chat-app")
    ticket = rig.wait("bench", priority=1)
    assert ticket.clamped_by == "tenant_ceiling"
    target = {"request_id": ticket.id}
    mark = rig.broker.add_override(OWNER, "priority", target=target, priority=1)
    assert (ticket.priority, ticket.clamped_by) == (1, None)
    rig.broker.clear_override(OWNER, mark.id)
    assert ticket.priority == 2


def test_lowering_a_tenant_does_not_put_it_at_the_head_of_the_queue():
    rig = Rig(1)
    rig.hold("chat-app")
    lowered, other = rig.wait("video-pipeline"), rig.wait("voice-server", priority=2)
    target = {"tenant": "video-pipeline"}
    rig.broker.add_override(OWNER, "priority", target=target, priority=3)
    assert rig.broker.queue() == [other, lowered]


def test_what_outranks_all_cuts_class_1_ignores_guards_and_is_cut_by_nobody():
    rig = Rig(1)
    lease = rig.hold("chat-app", notice=True, grace_s=10)
    rig.broker.add_override(OWNER, "outrank_all", target={"tenant": "bench"})
    ticket = rig.wait("bench", notice=True)
    assert lease.preemption.reason_code == "owner_override"
    rig.run(20)
    rig.wait("chat-app", job_id="z")
    rig.run(200)
    assert rig.lease_of(ticket).phase == "active"


def test_a_paused_tenant_waits_and_keeps_what_it_has():
    rig = Rig(2)
    lease = rig.hold("translator", 0, job_id="a")
    mark = rig.broker.add_override(OWNER, "pause_tenant", target={"tenant": "translator"})
    ticket = rig.wait("translator", job_id="b")
    rig.run(60)
    assert lease.phase == "active" and rig.codes(ticket) == {"tenant_paused"}
    rig.broker.clear_override(OWNER, mark.id)
    assert ticket.phase == "granted"


# -- by hand -------------------------------------------------------------------------------


def test_preemption_by_hand_gives_the_normal_notice_and_no_request_takes_it_back():
    rig = Rig(1)
    lease = rig.hold("translator", notice=True)
    rig.broker.preempt_by_hand(ADMIN, lease.id)
    assert lease.preemption.reason_code == "manual"
    rig.run(40)
    assert lease.phase == "preempting"
    rig.run(10)
    assert lease.phase == "preempted" and rig.successor(lease)


def test_preemption_by_hand_of_more_cards_than_the_running_notice_starts_the_grace_again():
    """Found by the random test, seed 14: the old deadline was kept for cards just added."""
    rig = Rig(2)
    lease = rig.hold("translator", 0, 1, notice=True, can_shrink=True)
    rig.wait("chat-app", 0)
    rig.run(30)
    rig.broker.preempt_by_hand(ADMIN, lease.id)
    assert lease.preemption.devices == (0, 1)
    assert lease.preemption.deadline_at == rig.now + 45


def test_only_the_owner_ends_a_lease_that_cannot_be_cut():
    rig = Rig(1)
    lease = rig.hold("bench")
    by_hand = rig.broker.preempt_by_hand
    assert rig.refused(by_hand, ADMIN, lease.id).code == "not_preemptible"
    error = rig.refused(by_hand, ADMIN, lease.id, force_uncuttable=True)
    assert error.code == "owner_session_required"
    assert rig.refused(by_hand, as_tenant("bench"), lease.id).code == "permission_denied"
    by_hand(OWNER, lease.id, force_uncuttable=True)
    rig.run(50)
    assert (lease.phase, lease.successor_request) == ("preempted", None)


# -- policy, keys, presence ----------------------------------------------------------------


def test_a_lower_ceiling_counts_at_once_for_what_stands_and_what_waits():
    rig = Rig(1)
    lease = rig.hold("video-pipeline", priority=1)
    ticket = rig.wait("voice-server", priority=1)
    for tenant in ("video-pipeline", "voice-server"):
        rig.policy.patch_tenant(tenant, {"priority_ceiling": 3})
    rig.broker.policy_changed(ADMIN, "tenants/video-pipeline", None, None)
    assert (lease.priority, ticket.priority) == (3, 3)


def test_a_revoked_key_loses_its_tickets_and_keeps_its_lease():
    rig = Rig(1)
    lease = rig.hold("translator", job_id="a")
    ticket = rig.wait("translator", job_id="b")
    other = rig.wait("bench")
    rig.broker.key_revoked("key:translator")
    assert (ticket.phase, ticket.error) == ("failed", "key_revoked")
    assert lease.standing and other.waiting


def test_a_person_who_leaves_lowers_the_class_only_after_five_minutes():
    rig = Rig(1)
    caller = as_tenant("image-frontend")
    assert rig.broker.present("image-frontend") is None
    rig.broker.presence(caller, True)
    lease = rig.hold("image-frontend", priority=1)
    rig.broker.presence(caller, False)
    rig.run(290)
    assert (lease.priority, rig.broker.present("image-frontend")) == (1, True)
    rig.run(15)
    assert (lease.priority, lease.clamped_by) == (3, "presence")
    rig.broker.presence(caller, True)
    assert (lease.priority, lease.clamped_by) == (1, None)


# -- pausing and lending -------------------------------------------------------------------


def pause(rig: Rig, *tenants: str, by: Caller = OWNER, **more):
    try:
        target = {"tenants": list(tenants)}
        return rig.broker.add_override(by, "pause_tenant", target=target, **more)
    finally:
        rig.drain()


def test_lending_keeps_the_lanes_off_two_cards_and_leaves_everybody_else_alone():
    """The owner's own work reaches the lent cards through ordinary tenants."""
    rig = Rig()
    mark = pause(rig, "bench", "voice-server", devices=(0, 1), for_s=600)
    assert mark.target_tenants == ("bench", "voice-server") and mark.until_wall == NOON + 600
    waiting = rig.wait("bench", 0)
    (block,) = waiting.blocked_by
    assert block["code"] == "tenant_paused" and block["until"] == pytest.approx(NOON + 600)
    assert rig.hold("bench", job_id="elsewhere").devices == (2,)
    assert rig.hold("chat-app", 1).devices == (1,)
    rig.run(605)
    assert waiting.phase == "granted"


def test_a_pause_with_preempt_moves_only_the_paused_tenants_own_leases_there():
    rig = Rig()
    mine = rig.hold("bench", 0, notice=True)
    elsewhere = rig.hold("bench", 2, notice=True, job_id="b")
    other = rig.hold("translator", 1, notice=True)
    stuck = rig.hold("bench", 3)
    mark = pause(rig, "bench", devices=(0, 1, 3), preempt=True)
    assert mine.preemption.reason_code == "owner_override" and mine.preemption.forced
    assert [x.preemption for x in (elsewhere, other, stuck)] == [None, None, None]
    rig.run(50)
    assert mine.phase == "preempted"
    assert rig.codes(rig.successor(mine)) != {"tenant_paused"} or rig.successor(mine).waiting
    rig.broker.clear_override(OWNER, mark.id)


def test_clearing_a_pause_calls_its_notices_off():
    rig = Rig(1)
    lease = rig.hold("bench", notice=True)
    mark = pause(rig, "bench", preempt=True)
    assert lease.preemption is not None
    rig.broker.clear_override(OWNER, mark.id)
    assert lease.phase == "active"


def with_keys() -> Rig:
    rows = [
        {"key_id": "lanes", "tenants": ["bench", "translator"], "default_tenant": "translator"},
        {"key_id": "other", "tenants": ["voice-server"], "default_tenant": "voice-server"},
    ]
    return Rig(policy=policy(keys=rows, settings={"notice_delivery_s": 0}))


def test_a_key_may_pause_the_tenants_of_its_own_row_and_nobody_else():
    rig = with_keys()
    lanes = Caller("key:lanes", "inference")
    assert pause(rig, "bench", by=lanes, for_s=60).origin == "key"
    for wrong in (("voice-server",), ("bench", "voice-server")):
        error = rig.refused(pause, rig, *wrong, by=lanes, for_s=60)
        assert error.code == "permission_denied"
    error = rig.refused(reserve, rig, 0, by=lanes, tenant="bench", for_s=60)
    assert error.code == "permission_denied"


def test_the_end_of_a_keys_override_is_checked_on_the_servers_clock():
    rig = Rig()
    for wrong in ({}, {"until_wall": NOON - 1}, {"for_s": 604800 + 60}):
        error = rig.refused(pause, rig, "bench", by=ADMIN, **wrong)
        assert (error.code, error.param) == ("invalid_request_error", "until"), wrong
    assert rig.refused(pause, rig, "bench", for_s=5, until_wall=NOON + 9).param == "for_s"
    assert pause(rig, "bench", by=ADMIN, for_s=604800).until_wall == NOON + 604800


def test_extending_a_reservation_leaves_no_moment_for_anybody_to_slip_in():
    rig = Rig(1)
    mark = reserve(rig, 0, by=ADMIN, tenant="owner", for_s=60)
    ticket = rig.wait("chat-app")
    rig.run(50)
    after = rig.broker.patch_override(ADMIN, mark.id, for_s=600)
    rig.drain()
    assert after.id == mark.id and after.until_wall == NOON + 650
    rig.run(500)
    assert ticket.waiting
    assert [a.action for a in rig.audit] == ["broker.override_set", "broker.override_changed"]
    rig.run(110)
    assert ticket.phase == "granted"


def test_a_change_obeys_the_rules_of_a_new_override():
    rig = Rig()
    mark = reserve(rig, 0, by=ADMIN, tenant="owner", for_s=60)
    reserve(rig, 1, tenant=None)
    change = rig.broker.patch_override
    assert rig.refused(change, OTHER_ADMIN, mark.id, for_s=5).code == "not_your_override"
    assert rig.refused(change, ADMIN, mark.id, devices=(0, 1)).code == "override_conflict"
    assert rig.refused(change, ADMIN, mark.id, until_wall=NOON - 5).param == "until"
    assert rig.refused(change, ADMIN, mark.id, until_wall=None).param == "until"
    assert rig.refused(change, ADMIN, mark.id, devices=()).param == "devices"
    assert rig.broker.overrides[mark.id].devices == (0,)
    assert change(ADMIN, mark.id, devices=(0, 2)).devices == (0, 2)


# -- whose lease is it ---------------------------------------------------------------------


def labelled(label: str | None, job: str | None = None, key: str = "shared") -> Caller:
    return Caller(f"key:{key}", "inference", label, job)


def take(rig: Rig, holder: str, label: str | None, *devices: int, **more):
    spec = Spec(claims=(Claim(devices=devices),), holder=holder, **more)
    lease = rig.broker.submit(labelled(label), spec, queue=True)
    rig.drain()
    return lease


def test_programs_that_share_a_key_do_not_touch_each_others_leases():
    """A stop script of one lane once could end another lane's run."""
    rig = Rig()
    lane1 = take(rig, "lane-1", "lanes", 0, job_id="j1")
    lane2 = take(rig, "lane-2", "lanes", 1, job_id="j2")
    may = rig.broker.may_act
    assert may(labelled("LANE-1"), lane1) and not may(labelled("lane-1"), lane2)
    assert may(labelled("lanes"), lane1) and may(labelled("lanes"), lane2)
    assert not may(labelled("translator"), lane1)
    assert may(labelled("translator", job="j1"), lane1), "the job proves the holder too"
    assert may(labelled(None), lane1), "no label: the key alone, as ever"
    assert not may(labelled("lane-1", key="stolen"), lane1)
    assert not may(labelled("lane-1", job="j1", key="stolen"), lane1)
    assert may(ADMIN, lane1) and may(OWNER, lane1)


def test_the_family_name_vouches_unless_another_program_is_called_exactly_that():
    rig = Rig()
    lane = take(rig, "engine-judge", "x", 0)
    assert rig.broker.may_act(labelled("engine"), lane)
    take(rig, "engine", "y", 1)
    assert not rig.broker.may_act(labelled("engine"), lane)


def test_a_delete_during_a_notice_queues_a_successor_only_when_the_holder_sends_it():
    rig = Rig(3)
    asks: list[bool | None] = [None, None, True]
    callers = [as_tenant("translator"), ADMIN, ADMIN]
    for d, (caller, requeue) in enumerate(zip(callers, asks, strict=True)):
        lease = rig.hold("translator", d, notice=True, job_id=str(d))
        rig.wait("chat-app", d, job_id=str(d))
        rig.broker.release(caller, lease.id, requeue=requeue)
        assert (lease.successor_request is not None) == (d != 1)


def test_a_delete_without_any_label_counts_as_the_holders_own():
    rig = Rig(1)
    lease = rig.hold("translator", notice=True)
    rig.wait("chat-app")
    rig.broker.release(Caller("key:translator", "inference"), lease.id)
    assert rig.successor(lease).waiting


def test_every_tenant_an_override_is_about_has_a_line_of_its_own_in_the_audit_log():
    rig = Rig()
    mark = pause(rig, "bench", "translator", for_s=60)
    rig.broker.patch_override(OWNER, mark.id, for_s=90)
    rig.broker.clear_override(OWNER, mark.id)
    rig.drain()
    lines = [(a.action.rpartition("_")[2], a.tenant) for a in rig.audit]
    assert lines == [
        (word, tenant)
        for word in ("set", "changed", "cleared")
        for tenant in ("bench", "translator")
    ]
    rig.audit.clear()
    for n, whose in enumerate(("bench", "owner", None)):
        reserve(rig, n, tenant=whose)
    assert [a.tenant for a in rig.audit] == ["bench", None, None]

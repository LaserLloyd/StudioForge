# SPDX-License-Identifier: MIT-0
"""Asking, waiting, claiming, ending (docs/BROKER.md sections 2 and 5)."""

from __future__ import annotations

import json
import random
import time

import pytest

from studioforge.broker.core import Broker
from studioforge.broker.model import Card, Claim, EndLease, GrantLease, Lease, Spec
from tests.unit.broker.test_core_rig import ADMIN, OWNER, Rig, as_tenant

SMALL = [Card(0, "small-16g", 16.0, 16.0), Card(1, "small-16g", 16.0, 16.0)]
MIXED = [*SMALL, Card(2, "big-32g", 32.0, 32.0), Card(3, "big-32g", 32.0, 32.0)]


# -- classes and order ---------------------------------------------------------------------


def test_too_good_a_priority_is_lowered_and_the_reply_says_by_what():
    rig = Rig()
    lease = rig.hold("bench", priority=1)
    assert (lease.priority_requested, lease.priority, lease.clamped_by) == (1, 2, "tenant_ceiling")


def test_the_queue_goes_by_class_then_by_time():
    rig = Rig(1)
    holder = rig.hold("chat-app")
    late = [rig.wait("translator"), rig.wait("video-pipeline"), rig.wait("bench")]
    late.append(rig.wait("voice-server", priority=2))
    assert [r.id for r in rig.broker.queue()] == [late[i].id for i in (1, 3, 0, 2)]
    rig.release(holder)
    rig.step()
    assert rig.lease_of(late[1]).devices == (0,)


def test_a_class_3_request_ranks_among_class_2_after_four_hours_by_its_original_time():
    rig = Rig(1, request_keepalive_s=1e9)
    rig.hold("chat-app")
    old = rig.wait("translator")
    rig.run(3600, every=50)
    young = rig.wait("video-pipeline")
    assert [r.id for r in rig.broker.queue()] == [young.id, old.id]
    rig.run(3 * 3600 + 60, every=50)
    assert rig.broker.aging(old.id) == "aged"
    assert [r.id for r in rig.broker.queue()] == [old.id, young.id]
    assert old.priority == 3, "aging never changes the class"


def test_changing_the_priority_of_a_ticket_is_clamped_like_the_first_time():
    rig = Rig(1)
    rig.hold("chat-app")
    ticket = rig.wait("bench")
    rig.broker.patch_request(as_tenant("bench"), ticket.id, 1)
    assert (ticket.priority, ticket.clamped_by) == (2, "tenant_ceiling")


# -- placement -----------------------------------------------------------------------------


def test_named_cards_are_strict():
    rig = Rig()
    rig.hold("translator", 1)
    waiting = rig.wait("video-pipeline", 1)
    assert waiting.phase == "queued", "three other cards are free, and that does not matter"
    assert rig.codes(waiting) == {"held"}


def test_several_cards_are_of_one_class():
    rig = Rig(MIXED)
    rig.hold("translator", 0)
    lease = rig.hold("video-pipeline", cards=2)
    assert lease.devices == (2, 3)


def test_a_small_job_leaves_the_big_cards_alone():
    rig = Rig(MIXED[::-1])
    assert rig.hold("translator", min_free_gib=8).devices == (0,)
    assert rig.hold("translator", min_free_gib=20).devices == (2,)


def test_preferred_cards_are_taken_first_and_avoided_ones_never():
    rig = Rig()
    wish = (Claim(prefer=(3, 1), avoid=(3,)),)
    assert rig.hold("translator", claims=wish).devices == (1,)


def test_required_claims_are_granted_together_or_not_at_all():
    rig = Rig()
    holder = rig.hold("chat-app", 2)
    pair = (Claim("render", devices=(0,)), Claim("encode", devices=(2,)))
    ticket = rig.wait("video-pipeline", claims=pair)
    assert ticket.lease_id is None and len(rig.standing()) == 1
    rig.release(holder)
    rig.step()
    assert rig.lease_of(ticket).placement == {"render": (0,), "encode": (2,)}
    assert len(rig.done(GrantLease)) == 2


def test_an_optional_claim_delays_nothing_and_is_filled_when_a_card_comes_free():
    rig = Rig(2)
    other = rig.hold("chat-app", 1)
    claims = (Claim("main", devices=(0,)), Claim("extra", optional=True))
    lease = rig.hold("video-pipeline", claims=claims)
    assert lease.placement == {"main": (0,)}
    rig.release(other)
    rig.step()
    assert lease.placement == {"main": (0,), "extra": (1,)}
    assert len(rig.told("lease.grown")) == 1


def test_an_optional_claim_is_not_filled_with_a_card_somebody_waits_for():
    rig = Rig(2)
    other = rig.hold("chat-app", 1)
    claims = (Claim("main", devices=(0,)), Claim("extra", optional=True))
    lease = rig.hold("video-pipeline", claims=claims)
    ticket = rig.wait("translator", 1)
    rig.release(other)
    rig.step()
    assert rig.lease_of(ticket).devices == (1,)
    assert "extra" not in lease.placement


def test_an_optional_card_that_was_given_back_is_not_forced_on_the_holder_again():
    rig = Rig(2)
    claims = (Claim("main", devices=(0,)), Claim("extra", optional=True))
    lease = rig.hold("video-pipeline", claims=claims, can_shrink=True)
    rig.renew(lease, release_devices=(1,))
    rig.run(30)
    assert lease.devices == (0,)


def test_what_this_machine_can_never_do_is_refused_at_once():
    rig = Rig(SMALL)
    for claim in (Claim(count=3), Claim(min_free_gib=20), Claim(devices=(7,))):
        spec = Spec(claims=(claim,))
        error = rig.refused(rig.broker.submit, as_tenant("translator"), spec, queue=True)
        assert error.code == "unsatisfiable"


@pytest.mark.parametrize(
    "claims",
    [
        (),
        (Claim("a"), Claim("a")),
        (Claim(optional=True),),
        (Claim(count=0),),
        (Claim(devices=()),),
        (Claim(devices=(1, 1)),),
        tuple(Claim(str(i)) for i in range(9)),
    ],
)
def test_malformed_claims_are_a_400_that_names_them(claims):
    rig = Rig()
    error = rig.refused(rig.broker.submit, as_tenant("bench"), Spec(claims=claims), queue=True)
    assert (error.code, error.param) == ("invalid_request_error", "claims")


# -- a big request is not starved ----------------------------------------------------------


def test_cards_are_set_aside_for_the_first_of_its_class_as_they_come_free():
    rig = Rig(2)
    first, second = rig.hold("chat-app", 0), rig.hold("chat-app", 1)
    big = rig.wait("translator", cards=2)
    rig.release(first)
    rig.step()
    assert big.set_aside == (0,)
    small = rig.wait("bench")
    assert small.phase == "queued" and "set_aside" in rig.codes(small)
    rig.release(second)
    rig.step()
    assert rig.lease_of(big).devices == (0, 1)


def test_a_short_job_may_use_a_set_aside_card_when_it_ends_in_time():
    rig = Rig(2)
    first = rig.hold("chat-app", 0)
    rig.hold("chat-app", 1, expected_duration_s=3600)
    big = rig.wait("translator", cards=2)
    rig.release(first)
    rig.step()
    assert rig.wait("bench", expected_duration_s=7200).phase == "queued"
    assert rig.hold("bench", expected_duration_s=600).devices == (0,)
    assert big.phase == "queued"


def test_a_class_1_request_takes_a_set_aside_card():
    rig = Rig(2)
    first = rig.hold("chat-app", 0)
    rig.hold("chat-app", 1)
    rig.wait("translator", cards=2)
    rig.release(first)
    rig.step()
    assert rig.hold("chat-app").devices == (0,)


def test_nothing_is_set_aside_for_a_request_that_waits_for_something_else_than_cards():
    rig = Rig(2)
    rig.broker.add_override(OWNER, "pause_tenant", target={"tenant": "translator"})
    paused = rig.wait("translator", cards=2)
    assert rig.codes(paused) == {"tenant_paused"}
    assert rig.hold("bench").devices == (0,)


# -- queueing or not -----------------------------------------------------------------------


def test_a_caller_that_does_not_queue_is_refused_with_the_reason():
    rig = Rig(1)
    held = rig.hold("chat-app")
    error = rig.refused(rig.ask, "translator", 0, queue=False, vt2=False)
    assert error.code == "lease_conflict"
    assert error.details["studioforge_code"] == "lease_conflict"
    assert error.details["leases"] == [held.id]
    assert not rig.broker.requests.keys() - {held.request_id}


def test_a_vt1_caller_keeps_the_priority_it_sent_and_has_no_claim_step():
    rig = Rig()
    lease = rig.ask("bench", 0, queue=False, vt2=False, priority=1)
    assert isinstance(lease, Lease)
    assert (lease.priority, lease.phase, lease.request_id) == (1, "active", None)


def test_a_vt1_caller_never_cuts_but_the_holder_is_asked_as_ever():
    rig = Rig(1)
    held = rig.hold("translator", notice=True, vacate_url="http://127.0.0.1/vacate")
    rig.run(200)
    error = rig.refused(rig.ask, "chat-app", 0, queue=False, vt2=False, priority=1)
    assert error.details["vacating"] == [held.id]
    assert held.preemption is not None and not held.preemption.forced
    rig.run(185)
    assert held.phase == "active", "the window is over and nothing was taken"


def test_a_holder_that_queues_for_more_is_refused():
    rig = Rig(2)
    rig.hold("video-pipeline", 0, job_id="a")
    rig.hold("chat-app", 1)
    for job in ("a", None):
        error = rig.refused(rig.ask, "video-pipeline", 1, job_id=job)
        assert error.code == "would_hold_and_wait"
    assert rig.wait("video-pipeline", 1, job_id="b").waiting


def test_a_holder_may_take_more_cards_that_are_free_now():
    rig = Rig(2)
    rig.hold("video-pipeline", 0)
    assert rig.hold("video-pipeline", 1).devices == (1,)


def test_a_refused_request_leaves_no_trace():
    """It may not cut or move anybody: nobody waits for the result."""
    rig = Rig(2)
    victim = rig.hold("translator", 0, notice=True)
    rig.hold("video-pipeline", 1)
    rig.run(150)
    rig.refused(rig.ask, "video-pipeline", 0)
    assert victim.preemption is None


def test_the_queue_is_limited_per_tenant():
    rig = Rig(1, queue_per_tenant=2)
    rig.hold("chat-app")
    rig.wait("translator"), rig.wait("translator")
    error = rig.refused(rig.ask, "translator")
    assert (error.code, error.retry_after_s) == ("queue_limit", 30)
    assert rig.wait("bench").waiting


# -- tickets live by being asked about -----------------------------------------------------


def test_a_ticket_nobody_asks_about_expires_after_fifteen_minutes():
    rig = Rig(1)
    rig.hold("chat-app")
    forgotten, polled = rig.wait("translator"), rig.wait("bench")
    called_back = rig.wait("voice-server", passthrough={"callback": {"url": "x"}})
    for _ in range(19):
        rig.run(50)
        rig.broker.get_request(polled.id, asked=True)
    assert (forgotten.phase, forgotten.error) == ("expired", "request_expired")
    assert polled.waiting and called_back.waiting


def test_a_ticket_expires_after_its_longest_wait():
    rig = Rig(1)
    rig.hold("chat-app")
    ticket = rig.wait("translator", max_wait_s=60)
    rig.run(60)
    assert ticket.phase == "expired"


def test_cancelling_is_final_and_harmless_twice():
    rig = Rig(1)
    rig.hold("chat-app")
    ticket = rig.wait("translator")
    for _ in range(2):
        rig.broker.cancel(as_tenant("translator"), ticket.id)
    assert (ticket.phase, ticket.error) == ("cancelled", "request_cancelled")


def test_nobody_touches_the_ticket_or_lease_of_another_key():
    rig = Rig(1)
    lease = rig.hold("chat-app")
    ticket = rig.wait("translator")
    other = as_tenant("bench")
    calls = [
        (rig.broker.cancel, ticket.id),
        (rig.broker.renew, lease.id),
        (rig.broker.release, lease.id),
    ]
    for call, id in calls:
        assert rig.refused(call, other, id).code == "not_your_lease"
    assert rig.broker.cancel(ADMIN, ticket.id).phase == "cancelled"


def test_a_vt1_lease_keeps_its_old_refusal():
    rig = Rig(1)
    lease = rig.hold("chat-app", queue=False, vt2=False)
    error = rig.refused(rig.broker.release, as_tenant("bench"), lease.id)
    assert error.code == "permission_denied"


# -- claiming and expiry -------------------------------------------------------------------


def test_an_unclaimed_grant_goes_back_once_and_then_waits_for_its_owner():
    """Its machine may be restarting: the place is kept, and nobody waits for it."""
    rig = Rig(1)
    first = rig.hold("chat-app")
    ticket = rig.wait("translator")
    rig.release(first)
    rig.silent = {f"ls_{n:04d}" for n in range(100)}
    rig.step()
    lease = rig.lease_of(ticket)
    rig.run(60)
    assert (lease.phase, lease.end_reason) == ("expired", "claim_missed")
    second = rig.successor(lease)
    assert second.created_at == ticket.created_at
    rig.step()
    again = rig.lease_of(second)
    rig.run(65)
    third = rig.successor(again)
    assert third.dormant and third.created_at == ticket.created_at
    assert rig.codes(third) == {"dormant"}
    other = rig.ask("bench")
    rig.broker.get_request(third.id)
    assert third.dormant, "somebody looking is not its owner asking"
    rig.broker.get_request(third.id, asked=True)
    assert not third.dormant and rig.broker.queue()[0] is third
    assert isinstance(other, Lease), "the card was not kept for a sleeper"


def test_a_client_that_asks_and_never_claims_does_not_keep_the_card_from_others():
    """Found by the simulator: every poll woke its ticket, and it was granted 45 times an hour."""
    rig = Rig(1)
    first = rig.hold("chat-app")
    ticket = rig.wait("translator")
    rig.release(first)
    rig.silent = {f"ls_{n:04d}" for n in range(1000)}
    grants = 0
    for _ in range(720):
        rig.step()
        ticket = rig.broker.requests.get(ticket.id)
        if ticket.phase == "granted" and not rig.lease_of(ticket).standing:
            grants += 1
            ticket = rig.successor(rig.lease_of(ticket))
        rig.broker.get_request(ticket.id, asked=True)
    assert grants <= 8


def test_a_lease_that_is_not_renewed_expires_without_a_successor():
    rig = Rig(1)
    lease = rig.hold("translator", ttl_s=90)
    rig.silent.add(lease.id)
    rig.run(85)
    assert lease.standing
    rig.run(5)
    assert (lease.phase, lease.end_reason) == ("expired", "ttl_expired")
    assert lease.successor_request is None
    assert rig.done(EndLease)[-1].lease_id == lease.id
    error = rig.refused(rig.renew, lease)
    assert (error.code, error.details["phase"]) == ("lease_not_found", "expired")


def test_ended_leases_can_be_read_for_a_day():
    rig = Rig()
    lease = rig.hold("translator")
    rig.release(lease)
    rig.run(86000, every=60)
    assert rig.broker.get_lease(lease.id).phase == "released"
    rig.run(600, every=60)
    assert rig.refused(rig.broker.get_lease, lease.id).code == "lease_not_found"


def test_a_grant_that_could_not_be_written_goes_back_to_its_old_place():
    rig = Rig(1)
    first = rig.hold("chat-app")
    ticket, later = rig.wait("translator"), rig.wait("bench")
    rig.release(first)
    rig.step()
    lease = rig.lease_of(ticket)
    rig.broker.grant_failed(lease.id, "conflict")
    assert (lease.standing, lease.end_reason) == (False, "grant_failed")
    assert ticket.waiting and rig.broker.queue()[0] is ticket
    assert later.waiting, "nobody has measured the card since"


def test_a_grant_that_keeps_failing_is_tried_less_and_less_often_and_blocks_nobody():
    rig = Rig(1)
    first = rig.hold("chat-app")
    ticket = rig.wait("video-pipeline")
    rig.release(first)
    waits = []
    for _ in range(6):
        rig.run(60)
        rig.broker.grant_failed(rig.lease_of(ticket).id, "conflict")
        (block,) = ticket.blocked_by
        assert block["code"] == "memory_not_free" and "until" in block
        waits.append(block["until_in_s"])
    assert waits == [5, 10, 20, 40, 60, 60]
    other = rig.wait("translator")
    rig.step()
    assert other.phase == "granted", "the card is not kept for one that may not try yet"


def test_a_failed_grant_leaves_no_lease_and_no_word_of_one():
    rig = Rig(1)
    first = rig.hold("chat-app")
    ticket = rig.wait("translator")
    rig.release(first)
    rig.broker.observe(rig.reading())
    rig.broker.tick()
    lease = rig.lease_of(ticket)
    rig.broker.grant_failed(lease.id, "conflict")
    assert lease.id not in rig.broker.leases and ticket.lease_id is None
    assert f"leases/{lease.id}" not in {e.subject for e in rig.broker.take_events()}


def test_requests_of_one_instant_stand_in_the_order_they_came_also_after_a_restart():
    """``time.monotonic`` moves in steps of 16 ms on Windows; a random id must not decide."""
    rig = Rig(1, queue_per_tenant=1000)
    rig.hold("chat-app")
    ids = random.Random(1)
    rig.broker._new_id = lambda prefix: f"{prefix}{ids.getrandbits(40):010x}"
    came = [rig.wait("translator", job_id=str(n)).id for n in range(50)]
    assert [r.id for r in rig.broker.queue()] == came
    data = json.loads(json.dumps(rig.broker.snapshot()))
    data["requests"].sort(key=lambda row: row["id"])  # as a store may hand them back
    rig.broker = Broker.restore(data, rig.policy, rig.clock, new_id=rig.new_id)
    came.append(rig.wait("translator", job_id="late").id)
    assert [r.id for r in rig.broker.queue()] == came


def test_a_successor_keeps_its_place_among_requests_of_the_same_instant():
    rig = Rig(1)
    victim = rig.hold("translator", notice=True, job_id="1")
    asker, same = rig.wait("chat-app"), rig.wait("translator", job_id="2")
    rig.release(victim)
    assert rig.broker.queue() == [asker, rig.successor(victim), same]


def test_of_two_leases_of_one_instant_the_later_one_is_the_younger():
    rig = Rig(2)
    first, second = rig.hold("translator", notice=True), rig.hold("bench", notice=True)
    rig.wait("chat-app")
    assert first.preemption is None and second.preemption is not None


def test_a_failed_exact_load_is_tried_once_more_and_then_not_again():
    rig = Rig()
    lease = rig.hold("bench")
    rig.broker.load_failed(lease.id)
    rig.run(10)
    again = rig.lease_of(rig.successor(lease))
    rig.broker.load_failed(again.id)
    last = rig.successor(again)
    assert (last.phase, last.error) == ("failed", "load_failed")
    assert rig.refused(rig.renew, again).code == "load_failed"


def test_a_load_this_machine_cannot_do_is_not_tried_again():
    rig = Rig()
    lease = rig.hold("bench")
    rig.broker.load_failed(lease.id, "exact_load_unavailable")
    last = rig.successor(lease)
    assert (last.phase, last.error) == ("failed", "exact_load_unavailable")


def test_a_ticket_may_ask_for_a_longer_life():
    rig = Rig(1)
    rig.hold("chat-app")
    ticket = rig.wait("translator", keepalive_s=7200)
    rig.run(7100, every=50)
    assert ticket.waiting
    rig.run(150, every=50)
    assert ticket.error == "request_expired"


def test_a_ticket_fails_when_the_machine_can_no_longer_meet_it_and_not_on_a_hiccup():
    rig = Rig(2)
    rig.hold("chat-app", 0)
    ticket = rig.wait("translator", cards=2)
    lost = rig.cards.pop(1)
    rig.run(30)
    assert ticket.waiting and rig.codes(ticket) == {"no_fit"}
    rig.cards[1] = lost
    rig.run(120)
    assert ticket.waiting
    del rig.cards[1]
    rig.run(70)
    assert (ticket.phase, ticket.error) == ("failed", "unsatisfiable")


def test_the_estimate_follows_from_what_holders_said():
    rig = Rig(1)
    holder = rig.hold("chat-app", expected_duration_s=600)
    ticket = rig.wait("translator")
    seconds, quality = rig.broker.estimate(ticket.id)
    assert (seconds, quality) == (pytest.approx(600), "medium")
    rig.renew(holder, expected_remaining_s=60)
    rig.step()
    assert rig.broker.estimate(ticket.id)[0] == pytest.approx(55)
    rig.renew(holder, expected_remaining_s=None)
    holder.spec = Spec()
    rig.step()
    assert rig.broker.estimate(ticket.id) == (None, None)


def test_a_round_with_a_full_queue_and_sixteen_cards_is_quick():
    """The whole tick, classes and view included; the bound is generous for a busy machine."""
    rig = Rig(16, queue_per_tenant=1000)
    for d in range(16):
        rig.hold("bench", d, notice=d % 2 == 0, job_id=f"h{d}")
    tenants = ("translator", "video-pipeline", "voice-server")
    for n in range(200):
        rig.wait(tenants[n % 3], cards=1 + n % 3, job_id=f"j{n}")
    times = []
    for _ in range(5):
        rig.t += 5
        rig.measure()
        started = time.perf_counter()
        rig.broker.tick()
        times.append(time.perf_counter() - started)
    assert min(times) < 0.15

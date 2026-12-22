# SPDX-License-Identifier: MIT-0
"""The server restarts in every phase of a request and a lease (docs/BROKER.md section 14)."""

from __future__ import annotations

import json
from dataclasses import asdict

import pytest

from studioforge.broker.core import Broker
from studioforge.broker.model import AskToVacate, UnloadResident
from tests.unit.broker.test_core_rig import OWNER, Rig, as_tenant


def restart(rig: Rig, down_s: float = 30.0) -> Broker:
    """Through real JSON, as the store does it."""
    old = rig.broker
    data = json.loads(json.dumps(old.snapshot()))
    rig.t += down_s
    rig.broker = Broker.restore(data, rig.policy, rig.clock, new_id=rig.new_id)
    return old


def lease(rig: Rig, before):
    return rig.broker.leases[before.id]


def request(rig: Rig, before):
    return rig.broker.requests[before.id]


def test_a_snapshot_loses_nothing():
    rig = Rig(3)
    rig.hold("translator", 0, notice=True, pids=(4,), passthrough={"instances": ["a"]})
    rig.wait("chat-app", 0)
    rig.broker.add_override(OWNER, "reserve_devices", devices=(2,), tenant="owner")
    rig.broker.presence(as_tenant("chat-app"), True)
    old = restart(rig)
    for before, after in (
        (old.requests, rig.broker.requests),
        (old.overrides, rig.broker.overrides),
    ):
        ignore = {"last_asked_at"}
        strip = [{k: v for k, v in asdict(x).items() if k not in ignore} for x in before.values()]
        assert strip == [
            {k: v for k, v in asdict(x).items() if k not in ignore} for x in after.values()
        ]
    assert rig.broker.present("chat-app") is True
    (after_lease,) = rig.broker.leases.values()
    (before_lease,) = old.leases.values()
    assert after_lease.spec == before_lease.spec


def test_the_epoch_rises_and_nothing_is_granted_before_the_first_reading():
    rig = Rig(1)
    restart(rig)
    assert (rig.broker.epoch, rig.broker.ready()) == (2, (False, "starting"))
    ticket = rig.wait("chat-app")
    rig.step()
    assert rig.broker.ready() == (False, "settling")
    assert ticket.phase == "granted", "a free card nobody claims may go"
    rig.run(120)
    assert rig.broker.ready() == (True, None)


def test_queued_requests_keep_their_order_and_get_a_fresh_keepalive():
    rig = Rig(1)
    holder = rig.hold("chat-app")
    first, second = rig.wait("translator"), rig.wait("bench")
    rig.run(850)
    restart(rig, down_s=3600)
    rig.run(100)
    assert [r.id for r in rig.broker.queue()] == [first.id, second.id]
    rig.release(lease(rig, holder))
    rig.step()
    assert request(rig, first).phase == "granted"


def test_a_plan_goes_on_and_its_notice_starts_again_with_the_full_grace():
    rig = Rig(1)
    victim = rig.hold("translator", notice=True, grace_s=60)
    asker = rig.wait("chat-app")
    rig.run(50)
    restart(rig)
    rig.run(55)
    assert request(rig, asker).phase == "preparing"
    assert lease(rig, victim).phase == "preempting"
    rig.run(10)
    assert lease(rig, victim).phase == "preempted"
    assert request(rig, asker).phase == "granted"


def test_a_notice_is_not_enforced_while_settling_on_a_holder_not_heard_of():
    rig = Rig(1)
    victim = rig.hold("translator", notice=True, grace_s=10, ttl_s=None)
    rig.wait("chat-app")
    rig.silent.add(victim.id)
    restart(rig)
    rig.run(100)
    assert lease(rig, victim).unconfirmed and lease(rig, victim).standing
    rig.run(30)
    assert lease(rig, victim).phase == "preempted"


def test_an_unclaimed_grant_gets_its_full_minute_again():
    rig = Rig(1)
    first = rig.hold("chat-app")
    ticket = rig.wait("translator")
    rig.release(first)
    rig.step()
    held = rig.lease_of(ticket)
    restart(rig, down_s=300)
    rig.silent.add(held.id)
    rig.run(55)
    assert lease(rig, held).phase == "pending_claim"
    assert rig.renew(lease(rig, held)).phase == "active"


def test_an_active_lease_keeps_its_cards_until_it_renews_or_its_ttl_runs_out_anew():
    rig = Rig(1)
    held = rig.hold("translator", ttl_s=90)
    rig.run(60)
    restart(rig, down_s=1000)
    rig.silent.add(held.id)
    ticket = rig.wait("bench")
    rig.run(85)
    assert lease(rig, held).standing and ticket.waiting
    rig.run(10)
    assert lease(rig, held).end_reason == "ttl_expired"


def test_nobody_gets_a_new_notice_while_settling():
    rig = Rig(2)
    held = rig.hold("translator", 0, notice=True)
    rig.load("m", 1, busy=True)
    rig.run(150)
    restart(rig)
    rig.step()
    tickets = [rig.wait("chat-app", 0, job_id="a"), rig.wait("chat-app", 1, job_id="b")]
    assert all(rig.codes(t) == {"settling"} for t in tickets)
    rig.run(100)
    assert lease(rig, held).preemption is None and not rig.done(UnloadResident)
    rig.run(20)
    assert lease(rig, held).preemption is not None


def test_the_vacate_request_is_sent_again_for_a_notice_that_starts_again():
    rig = Rig(1)
    rig.hold("translator", vacate_url="http://127.0.0.1/x", model_ids=("m",))
    rig.wait("chat-app")
    restart(rig)
    rig.drain()
    assert len(rig.done(AskToVacate)) == 2


def test_ended_leases_and_tickets_are_still_answered():
    rig = Rig(1)
    victim = rig.hold("translator", notice=True, grace_s=5)
    rig.wait("chat-app")
    rig.run(10)
    restart(rig)
    error = rig.refused(rig.renew, lease(rig, victim))
    assert error.code == "preempted"
    assert error.details["successor_request"] == victim.successor_request


def test_a_lease_of_the_book_that_does_not_come_back_is_forgotten():
    from tests.unit.broker.test_core_safety import foreign

    rig = Rig(2)
    lost, seen = foreign(rig, "translator", 0), foreign(rig, "bench", 1)
    restart(rig)
    rig.broker.observe_foreign_lease(seen)
    rig.run(110)
    assert lease(rig, lost).standing
    rig.run(20)
    assert not lease(rig, lost).standing and lease(rig, seen).standing


def test_a_snapshot_of_another_version_is_refused():
    rig = Rig()
    with pytest.raises(ValueError, match="version"):
        Broker.restore({"version": 99}, rig.policy, rig.clock)

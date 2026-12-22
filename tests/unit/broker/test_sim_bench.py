# SPDX-License-Identifier: MIT-0
"""What the benchmark lanes were promised, played through the simulator (scenarios 1-10).

Every run has the independent checker on: it judges each effect of each call by itself.
"""

from __future__ import annotations

import pytest

from studioforge.broker import scheduler
from studioforge.broker import simulator as s
from studioforge.broker.model import BrokerRefusal, Claim, GrantLease

H = 3600.0


def _refusal(got: object) -> str:
    assert isinstance(got, BrokerRefusal), got
    return got.code


def _hold_others(sim: s.Sim, *devices: int, priority: int = 2) -> list[s.Job]:
    """Keep these cards busy with work that nobody of this class or worse can cut."""
    return [
        sim.job("video-pipeline", devices=(d,), priority=priority, item_s=10 * H) for d in devices
    ]


def test_preempted_is_not_a_fault_and_leaves_a_successor_with_the_original_time():
    """The ended lease reads ``preempted``, names its successor, and the job keeps its place."""
    sim = s.Sim()
    lane = sim.job("bench", devices=(0,), item_s=60)
    sim.run(620)
    asker = sim.job("video-pipeline", devices=(0,), work_s=600)
    sim.run_until(lambda: asker.grants, 120)
    old = sim.lease(lane.grants[0].lease_id)
    successor = sim.broker.requests[old.successor_request]
    assert (old.phase, old.end_reason) == ("preempted", "preempted")
    assert successor.created_at == old.requested_at
    assert successor.predecessor_lease == old.id
    late = sim.call("renew", lane.caller, old.id)
    assert _refusal(late) == "preempted"
    assert late.details["successor_request"] == successor.id and late.retry_after_s
    assert lane.failures == 0 and len(lane.preempted) == 1
    sim.run(2 * H)
    assert sim.broker.get_lease(old.id).phase == "preempted", "readable long after"
    assert len(lane.grants) == 2 and lane.running
    assert asker.grants[0].waited_s <= 30


def test_a_cooperative_lane_stops_cleanly_inside_its_60_s_grace():
    """Forty seconds to save is inside the minute it declared: nothing is forced."""
    sim = s.Sim()
    lane = sim.job("bench", devices=(0,), grace_s=60, stop_s=40, item_s=60)
    sim.run(620)
    asker = sim.job("video-pipeline", devices=(0,), work_s=600)
    sim.run_until(lambda: asker.grants, 120)
    ((_, reason, left),) = lane.notices
    assert reason == "higher_priority" and 45 <= left <= 60
    assert not sim.forced() and lane.failures == 0 and not lane.refusals
    assert 40 <= asker.grants[0].waited_s <= 65
    assert lane.lost_s <= lane.item_s


def test_a_guard_holds_off_even_class_1_for_75_min_and_needs_a_checkpoint_to_renew():
    """Class 2: at most 75 min, class 3 at most 20; the next one only after a checkpoint."""
    sim = s.Sim()
    batch = sim.job("bench", devices=(1,), item_s=10 * H)
    assert _refusal(sim.call("renew", batch.caller, batch.lease_id, no_preempt_for_s=1201)) == (
        "no_preempt_too_long"
    )
    lane = sim.job("bench", devices=(0,), priority=2, item_s=10 * H)
    assert _refusal(sim.call("renew", lane.caller, lane.lease_id, no_preempt_for_s=4501)) == (
        "no_preempt_too_long"
    )
    sim.call("renew", lane.caller, lane.lease_id, no_preempt_for_s=4500)
    assert _refusal(sim.call("renew", lane.caller, lane.lease_id, no_preempt_for_s=4500)) == (
        "no_preempt_too_long"
    )
    sim.run(600)
    person = sim.job("voice-server", devices=(0,), priority=1, work_s=600)
    ticket = sim.broker.requests[person.request_id]
    assert ticket.blocked_by[0]["code"] == "guarded"
    sim.run(3800)
    assert not lane.notices and not person.grants, "still guarded"
    sim.run_until(lambda: person.grants, 400)
    assert 3900 <= person.grants[0].waited_s <= 3900 + 90


def test_a_checkpoint_during_a_guard_lets_the_waiting_preemption_through_at_once():
    """The notice is in the reply to the very renewal that says ``checkpoint``."""
    sim = s.Sim()
    lane = sim.job("bench", devices=(0,), priority=2, item_s=10 * H)
    sim.call("renew", lane.caller, lane.lease_id, no_preempt_for_s=4500)
    sim.run(300)
    person = sim.job("voice-server", devices=(0,), priority=1, work_s=600)
    reply = sim.call("renew", lane.caller, lane.lease_id, checkpoint=True)
    assert reply.preemption is not None and reply.preemption.by_priority == 1
    sim.run_until(lambda: person.grants, 120)


def test_nobody_else_loads_into_the_free_memory_of_a_leased_card():
    """22 GiB are free on the lane's card and nobody gets them, whatever way they ask."""
    sim = s.Sim()
    lane = sim.job("bench", devices=(0,), priority=2, gib=10)
    _hold_others(sim, 2, 3)
    queued = sim.job("translator", devices=(0,), min_free_gib=8)
    old = sim.job("video-pipeline", devices=(0,), vt2=False, min_free_gib=8)
    claims = (Claim("main", devices=(1,)), Claim("extra", devices=(0,), optional=True))
    grows = sim.job("video-pipeline", claims=claims, work_s=3600)
    sim.run(H)
    assert queued.state == "waiting" and not queued.grants
    assert old.refusals[-1][1] == "lease_conflict" and not old.grants
    assert grows.grants[0].devices == (1,)
    assert [g.tenant for _, g in sim.did(GrantLease) if 0 in g.devices] == [lane.tenant]


def test_the_checker_notices_a_broker_that_shares_a_leased_card(monkeypatch):
    """The guarantee above is not vacuous: blind the scheduler to holders and the check fails."""
    monkeypatch.setattr(scheduler, "_occupants", lambda *a, **k: ())
    sim = s.Sim()
    sim.job("bench", devices=(0,), program="none")
    with pytest.raises(AssertionError, match="two holders|measured"):
        sim.job("translator", devices=(0,))
        sim.run(60)


def test_four_cards_come_in_one_grant_while_short_jobs_backfill_the_cards_set_aside():
    """Cards are collected as they free up; a job that ends in time may borrow one, a long one
    may not, and the big request is never granted in pieces."""
    sim = s.Sim()
    small = [
        sim.job("video-pipeline", devices=(d,), work_s=600.0 * (d + 1), expected=True, item_s=300)
        for d in range(4)
    ]
    claims = (Claim("big", count=2, class_key=s.BIG), Claim("small", count=2, class_key=s.SMALL))
    sim.run(60)
    big = sim.job("image-frontend", claims=claims, priority=2, work_s=600)
    short = sim.job("doc-assistant", work_s=900, expected=True)
    long = sim.job("doc-assistant", work_s=2 * H, expected=True)
    sim.run_until(lambda: big.grants, H)
    assert [g.devices for _, g in sim.did(GrantLease) if g.tenant == "image-frontend"] == [
        (0, 1, 2, 3)
    ]
    assert short.grants and short.grants[0].at < big.grants[0].at, "backfilled"
    assert short.grants[0].devices == small[0].grants[0].devices
    assert not long.grants, "a long job must not sit on a card set aside"
    assert 2300 <= big.grants[0].waited_s <= 2400
    sim.run_until(lambda: long.grants, H)
    assert long.grants[0].at >= big.grants[0].at + 600


def test_exact_and_pinned_devices_are_always_honoured():
    """Forty requests that name their cards, in every mix and class: each gets those or none."""
    sim = s.Sim(seed=6)
    wanted = [(0,), (1,), (2,), (3,), (0, 1), (3, 1), (2, 3), (0, 1, 2, 3)]
    jobs = []
    for n in range(40):
        tenant = sim.rng.choice(["video-pipeline", "translator", "doc-assistant", "voice-server"])
        job = s.Job(
            tenant,
            devices=sim.rng.choice(wanted),
            priority=sim.rng.choice([1, 2, 3]),
            work_s=sim.rng.uniform(100, 600),
            poll_s=30,
        )
        jobs.append(sim.add(job, n * 120.0))
    sim.run(8 * H)
    assert all(j.finished == 1 for j in jobs)
    for job in jobs:
        for grant in job.grants:
            assert set(grant.devices) == set(job.claims[0].devices)


def test_the_checker_notices_a_broker_that_ignores_named_devices(monkeypatch):
    """Break the rule in the scheduler and the run above fails."""
    picks = scheduler._Search._picks

    def any_card(self, claim, cards):
        count = len(claim.devices) if claim.devices else claim.count
        yield from picks(self, Claim(claim.name, count=count), sorted(self.reach))

    monkeypatch.setattr(scheduler._Search, "_picks", any_card)
    monkeypatch.setattr(scheduler, "_could_take", lambda claim, card: True)
    sim = s.Sim()
    with pytest.raises(AssertionError, match="asked"):
        sim.job("video-pipeline", devices=(3,))


def _steady_class_2(sim: s.Sim) -> list[s.Job]:
    slow = {"item_s": 1800, "poll_s": 60.0, "ttl_s": 240.0}
    return [sim.job("video-pipeline", devices=(d,), **slow) for d in range(4)]


def test_class_3_behind_steady_class_2_work_is_served_within_12_h_plus_one_term():
    """Two days of class 2 holders that never let go by themselves: at 12 h the waiting class 3
    request is reserved and a holder past its term hands over. Class 2 may cut it again, but the
    twelve hours it has waited are not lost: it is served again at once."""
    sim = s.Sim()
    lanes = _steady_class_2(sim)
    patient = sim.job("translator", work_s=1800, repeat=True, poll_s=60, ttl_s=240)
    sim.run(48 * H)
    waits = [g.waited_s for g in patient.grants]
    long = [w for w in waits if w > 300]
    assert len(long) >= 3 and patient.finished >= 3, "served again and again"
    assert all(12 * H - 60 <= w <= 16 * H for w in long), waits
    handed_over = [n for lane in lanes for n in lane.notices]
    assert handed_over and {reason for _, reason, _ in handed_over} == {"term_ended"}
    assert not sim.forced() and not any(lane.failures for lane in lanes)


def test_without_aging_the_same_class_3_request_would_starve_for_two_days():
    """The bound above comes from the aging rules and from nothing else."""
    never = {"aged_after_s": 10**9, "reserved_after_s": 10**9}
    sim = s.Sim(s.policy_document(settings=never))
    _steady_class_2(sim)
    patient = sim.job("translator", work_s=1800, poll_s=60)
    sim.run(48 * H)
    assert not patient.grants and patient.state == "waiting"


def test_one_models_whole_run_holds_its_card_for_12_h_before_an_equal_class_may_ask():
    """Then the notice is ``term_ended``, asked and not forced, and the lane goes behind."""
    sim = s.Sim(start="07:00")
    lane = sim.job("bench", devices=(0,), item_s=600, poll_s=30, ttl_s=240)
    sim.run(60)
    other = sim.job("translator", devices=(0,), work_s=600, poll_s=30, ttl_s=240)
    sim.run_until(lambda: lane.notices, 13 * H, 30)
    at, reason, _ = lane.notices[0]
    assert reason == "term_ended" and 12 * H <= at <= 12 * H + 120
    sim.run_until(lambda: other.grants, 600)
    sim.run_until(lambda: len(lane.grants) == 2, H)
    assert lane.grants[1].at >= other.grants[0].at + 600
    assert not sim.forced()


def test_time_held_before_a_preemption_counts_towards_the_12_h():
    """Five hours, one hour away for a class 2 job, then seven more: that is the term."""
    sim = s.Sim(start="07:00")
    lane = sim.job("bench", devices=(0,), item_s=600, poll_s=30, ttl_s=240)
    sim.run(5 * H)
    sim.job("video-pipeline", devices=(0,), work_s=H, poll_s=30, ttl_s=240)
    sim.run(600)
    sim.job("translator", devices=(0,), work_s=600, poll_s=30, ttl_s=240)
    sim.run_until(lambda: len(lane.notices) == 2, 14 * H, 30)
    held = (lane.preempted[0][0] - lane.grants[0].at) + (lane.notices[1][0] - lane.grants[1].at)
    assert lane.notices[1][1] == "term_ended"
    assert 12 * H - 60 <= held <= 12 * H + 120


def test_a_lane_that_ignores_the_end_of_its_term_is_never_forced():
    """A term is a request to hand over; an equal class is never cut."""
    sim = s.Sim(start="07:00")
    lane = sim.job("bench", devices=(0,), ignore=True, poll_s=30, ttl_s=240)
    other = sim.job("translator", devices=(0,), poll_s=30)
    sim.run(20 * H)
    notice = sim.lease(lane.lease_id).preemption
    assert notice is not None and not notice.forced and notice.reason_code == "term_ended"
    assert lane.running and not other.grants and not sim.forced()


def _class_1_everywhere(sim: s.Sim) -> list[s.Job]:
    return [
        sim.job("voice-server", devices=(d,), priority=1, item_s=10 * H, poll_s=60, ttl_s=240)
        for d in range(4)
    ]


def test_aging_never_lifts_a_request_above_class_1():
    """After 13 h a reserved class 3 request still cuts no class 1, and a class 1 request that
    arrived long after it gets the next card first."""
    sim = s.Sim()
    holders = _class_1_everywhere(sim)
    patient = sim.job("translator", poll_s=60, ttl_s=240)
    sim.run(13 * H)
    assert sim.broker.aging(patient.request_id) == "reserved"
    assert not any(h.notices for h in holders)
    person = sim.job("voice-server", priority=1, poll_s=30)
    holders[0].quit()
    sim.run(120)
    assert person.grants and person.grants[0].devices == (0,)
    assert not patient.grants


def test_the_checker_notices_a_broker_that_ranks_an_old_class_3_above_class_1(monkeypatch):
    """Move the reserved tier above class 1 and the queue-rank check fails."""
    monkeypatch.setattr(scheduler, "TIER_RESERVED", 5)
    sim = s.Sim()
    holders = _class_1_everywhere(sim)
    sim.job("translator", poll_s=60)
    sim.run(13 * H)
    person = sim.job("voice-server", priority=1, poll_s=30)
    with pytest.raises(AssertionError, match="queue rank"):
        holders[0].quit()
        sim.run(120)
        assert person.grants


def test_an_idle_embedder_gives_way_to_class_3_after_30_s_and_comes_back():
    """Idle models are not holders: gone for the job (after its minimum stay), restored after."""
    sim = s.Sim()
    _hold_others(sim, 0, 1, 2)
    sim.load_model("example/embed-small", (3,), "embedder", 3, gib=4)
    sim.run(20)
    asker = sim.job("translator", work_s=600)
    sim.run_until(lambda: asker.grants, 120)
    assert 40 <= asker.grants[0].waited_s <= 60, "the 60 s minimum stay, then at once"
    assert not sim.forced()
    sim.run_until(lambda: "example/embed-small" in sim.world.models, H)
    assert sim.world.models["example/embed-small"].devices == (3,)
    assert sim.metrics.evictions == 1 and sim.metrics.restores == 1

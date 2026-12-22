# SPDX-License-Identifier: MIT-0
"""Restarts, bad clients, memory, clocks and dead holders (scenarios 24-26 and 28-32)."""

from __future__ import annotations

import pytest

from studioforge.broker import simulator as s
from studioforge.broker.model import BrokerRefusal, GrantLease, RestoreResident

H = 3600.0
LONG = {"poll_s": 30.0, "ttl_s": 240.0}


def _fill(sim: s.Sim, *devices: int, **more) -> list[s.Job]:
    return [sim.job("video-pipeline", devices=(d,), item_s=10 * H, **more) for d in devices]


def test_a_restart_in_the_middle_of_a_grant_loses_nothing():
    """Granted and not yet claimed when the server stops: it can be claimed afterwards."""
    sim = s.Sim()
    holder = sim.job("video-pipeline", devices=(0,), work_s=300)
    asker = sim.job("translator", devices=(0,), poll_s=60, work_s=600)
    sim.run_until(lambda: sim.broker.requests[asker.request_id].phase == "granted", 400, 1)
    lease_id = sim.broker.requests[asker.request_id].lease_id
    assert sim.lease(lease_id).phase == "pending_claim" and not asker.grants
    sim.restart(down_s=20)
    sim.run(120)
    assert holder.finished == 1 and sim.broker.epoch == 2
    assert asker.grants[0].lease_id == lease_id and sim.lease(lease_id).phase == "active"
    sim.run(H)
    assert asker.finished == 1 and not asker.failures


def test_a_restart_in_the_middle_of_a_notice_gives_the_full_grace_again():
    """No notice is cut short by a restart, and a cooperative lane still leaves cleanly."""
    sim = s.Sim()
    lane = sim.job("bench", devices=(0,), grace_s=90, stop_s=60)
    sim.run(620)
    asker = sim.job("video-pipeline", devices=(0,), work_s=600)
    sim.run(40)
    sim.restart(down_s=15)
    sim.run(16)
    notice = sim.lease(lane.grants[0].lease_id).preemption
    assert notice is not None and notice.deadline_at - sim.now() > 75
    sim.run_until(lambda: asker.grants, 180)
    assert not sim.forced() and len(lane.preempted) == 1 and not lane.failures


def test_a_restart_in_the_middle_of_a_wait_keeps_the_ticket_and_its_place():
    """Same ticket id, same original time, first in line as before."""
    sim = s.Sim()
    holder = sim.job("video-pipeline", devices=(0,), work_s=1200)
    first = sim.job("translator", devices=(0,), work_s=300)
    sim.run(60)
    second = sim.job("doc-assistant", devices=(0,), priority=3, work_s=300)
    ticket = first.request_id
    created = sim.broker.requests[ticket].created_at
    sim.restart(down_s=300)
    sim.run(330)
    assert first.request_id == ticket and sim.broker.requests[ticket].created_at == created
    assert [r.id for r in sim.broker.queue()] == [ticket, second.request_id]
    sim.run_until(lambda: second.grants, H)
    assert holder.finished == 1 and first.grants[0].at < second.grants[0].at


def test_an_ignored_notice_ends_with_the_servers_own_models_unloaded_at_the_deadline():
    """A lane on the server's models that never answers loses them when the grace is over."""
    sim = s.Sim()
    lane = sim.job("bench", devices=(0,), program="model", ignore=True)
    sim.run(620)
    asker = sim.job("video-pipeline", devices=(0,), work_s=600)
    sim.run_until(lambda: asker.grants, 120)
    assert 45 <= asker.grants[0].waited_s <= 65
    assert f"m-{lane.grants[0].lease_id}" not in sim.world.models
    assert [a.new["forced"] for _, a in sim.forced()] == [True]


def test_an_ignoring_program_keeps_its_card_occupied_and_its_tenant_gets_nothing_new():
    """It is not killed and the card is not given away: the asker is served from another card,
    and the tenant waits until the memory is let go."""
    sim = s.Sim()
    _fill(sim, 2, 3)
    other = sim.job("bench-judge", devices=(1,), item_s=10 * H)
    sim.run(600)
    lane = sim.job("bench", devices=(0,), ignore=True, hang_s=1800, item_s=10 * H)
    sim.run(620)
    asker = sim.job("video-pipeline", work_s=4 * H)
    assert sim.lease(lane.lease_id).preemption is not None, "the younger lane is chosen"
    sim.run(120)
    assert asker.grants and asker.grants[0].devices == (1,) and other.preempted
    assert sim.broker.occupancy.unreleased == {0: "bench"}
    assert sim.world.processes and not [
        g for t, g in sim.did(GrantLease) if t > 1220 and 0 in g.devices
    ]
    ticket = sim.broker.requests[lane.request_id]
    assert [b["code"] for b in ticket.blocked_by] == ["tenant_not_released"]
    small = sim.job("bench", priority=2, devices=(3,), work_s=60)
    assert sim.broker.requests[small.request_id].blocked_by[0]["code"] == "tenant_not_released"
    sim.run_until(lambda: len(lane.grants) == 2, 2000)
    assert lane.grants[1].devices == (0,) and not sim.broker.occupancy.unreleased


def test_two_tenants_holding_one_card_each_cannot_deadlock_over_the_other():
    """Queueing for more while holding is refused; after letting go both are served in turn."""
    sim = s.Sim(cards=s.default_cards()[:2])
    a = sim.job("video-pipeline", devices=(0,), priority=3, job_id=None)
    b = sim.job("translator", devices=(1,), job_id=None)
    for holder, other in ((a, 1), (b, 0)):
        more = sim.call(
            "submit", holder.caller, s.Job("x", devices=(other,), job_id=None).spec(), queue=True
        )
        assert isinstance(more, BrokerRefusal) and more.code == "would_hold_and_wait"
    a.quit()
    b.quit()
    both = [
        sim.job(name, devices=(0, 1), priority=3, work_s=600, job_id=None)
        for name in ("video-pipeline", "translator")
    ]
    sim.run(H)
    assert [j.finished for j in both] == [1, 1]
    assert both[1].grants[0].waited_s <= 700


def test_two_jobs_that_hold_and_want_crosswise_are_untied_by_the_term():
    """Different ``job_id``s may queue while holding (they say they are independent). If they are
    not, the 12 h term ends the stall."""
    sim = s.Sim(cards=s.default_cards()[:2], start="07:00")
    a = sim.job("video-pipeline", devices=(0,), priority=3, **LONG)
    b = sim.job("translator", devices=(1,), **LONG)
    want_b = sim.job("video-pipeline", devices=(1,), priority=3, work_s=600, **LONG)
    want_a = sim.job("translator", devices=(0,), work_s=600, **LONG)
    sim.run(16 * H)
    assert want_b.grants and want_a.grants and a.notices and b.notices
    assert max(want_a.grants[0].waited_s, want_b.grants[0].waited_s) <= 13 * H


def test_commit_memory_runs_out_while_the_cards_have_room():
    """``low``: class 3 that needs RAM waits. ``short``: class 2 too and idle models go.
    ``critical``: the worst class with the largest commit must end its process."""
    sim = s.Sim()
    big = sim.job("bench", devices=(0,), commit_gib=30, host_memory_gib=30, stop_s=5)
    small = sim.job("video-pipeline", devices=(1,), commit_gib=40)
    one = sim.job("voice-server", devices=(2,), priority=1, commit_gib=50)
    sim.load_model("example/embed-small", (3,), "embedder", 3, gib=4, commit_gib=2)

    def free(gib: float) -> None:
        sim.world.other_commit += sim.world.commit_free() - gib
        sim.stir()
        sim.run(10)

    free(21.0)
    assert sim.broker.memory.level == "low"
    third = sim.job("translator", devices=(3,), host_memory_gib=4)
    second = sim.job("doc-assistant", devices=(3,), host_memory_gib=4)
    assert sim.broker.requests[third.request_id].blocked_by[0]["code"] == "host_memory"
    sim.run(60)
    assert second.grants and not third.grants, "class 2 may still start"
    second.quit()
    free(100.0)
    sim.run(60)
    third.quit()
    sim.load_model("example/embed-small", (3,), "embedder", 3, gib=4, commit_gib=2)
    free(12.0)
    assert sim.broker.memory.level == "short"
    late = sim.job("doc-assistant", devices=(3,), host_memory_gib=1)
    assert sim.broker.requests[late.request_id].blocked_by[0]["code"] == "host_memory"
    sim.run(60)
    assert "example/embed-small" not in sim.world.models, "idle models are unloaded"
    late.quit()
    free(6.0)
    ((_, reason, _),) = big.notices
    assert reason == "host_memory" and not small.notices and not one.notices, "class 3 first"
    sim.run(60)
    assert big.preempted and sim.broker.memory.level == "ok" and one.running
    assert not one.notices and not big.failures and sim.metrics.forced_ends <= 1
    assert sim.broker.requests[big.request_id].blocked_by[0]["code"] == "host_memory"


def test_memory_shortage_takes_one_holder_at_a_time_and_only_as_many_as_needed():
    """Ending the class 3 lane frees 40 GiB, so the class 2 job is not touched."""
    sim = s.Sim(check=False)
    big = sim.job("bench", devices=(0,), commit_gib=40, stop_s=5)
    second = sim.job("video-pipeline", devices=(1,), commit_gib=10)
    sim.run(200)
    sim.world.other_commit = sim.world.commit_free() - 6.0
    sim.stir()
    sim.run(30)
    assert big.preempted and sim.broker.memory.level != "critical"
    assert not second.notices


def test_wall_clock_jumps_and_a_sleeping_machine_cost_nobody_a_lease_or_any_grace():
    """Three hours forward, five back, three asleep in the middle of a 60 s grace."""
    sim = s.Sim()
    quiet = sim.job("video-pipeline", devices=(1,), item_s=10 * H)
    lane = sim.job("bench", devices=(0,), grace_s=60, stop_s=50, item_s=10 * H)
    sim.run(620)
    asker = sim.job("video-pipeline", devices=(0,), work_s=600)
    sim.run(10)
    lease = sim.lease(lane.lease_id)
    left = lease.preemption.deadline_at - sim.now()
    sim.jump_wall(3 * H)
    sim.run(5)
    sim.jump_wall(-5 * H)
    sim.run(5)
    sim.sleep(3 * H)
    sim.run(10)
    assert lease.standing and quiet.running and lease.preemption is not None
    assert left - 30 <= lease.preemption.deadline_at - sim.now() <= left - 15
    sim.run_until(lambda: asker.grants, 180)
    assert not sim.forced() and not lane.failures and not quiet.failures
    assert not quiet.refusals and len(lane.preempted) == 1


def test_a_holder_that_dies_frees_its_card_within_15_s_when_it_named_its_process():
    """Its process is gone and the memory free, seen twice."""
    sim = s.Sim()
    lane = sim.job("bench", devices=(0,))
    asker = sim.job("translator", devices=(0,), poll_s=5)
    sim.run(300)
    lease = sim.lease(lane.lease_id)
    died = sim.t
    lane.die()
    sim.run_until(lambda: not lease.standing, 60, 1)
    assert sim.t - died <= 16
    assert (lease.phase, lease.end_reason, lease.successor_request) == (
        "expired",
        "holder_gone",
        None,
    )
    sim.run_until(lambda: asker.grants, 30, 1)


def test_a_holder_that_dies_without_naming_a_process_is_ended_by_its_ttl():
    """Ninety seconds of silence, no sooner."""
    sim = s.Sim()
    lane = sim.job("bench", devices=(0,), program="none")
    sim.run(300)
    lease = sim.lease(lane.lease_id)
    lane.die()
    sim.run(60)
    assert lease.standing
    sim.run_until(lambda: not lease.standing, 120, 1)
    assert lease.end_reason == "ttl_expired"


def _thrash() -> tuple[s.Sim, s.Job, list[s.Job]]:
    """Six short class 2 jobs, seven minutes apart, all for the one card a lane is on."""
    sim = s.Sim(s.policy_document(tenants={"bench": {"min_runtime_s": 120}}))
    _fill(sim, 1, 2, 3, priority=1)
    lane = sim.job("bench", devices=(0,), item_s=60)
    askers = [
        sim.add(s.Job("doc-assistant", devices=(0,), work_s=30), 200.0 + 420.0 * n)
        for n in range(6)
    ]
    sim.run(3000)
    return sim, lane, askers


def test_class_2_may_cut_the_same_tenant_only_3_times_an_hour():
    """Against a thrash of short class 2 jobs: the fourth waits until the hour is over."""
    sim, lane, askers = _thrash()
    assert len(lane.preempted) == 3 and [bool(a.grants) for a in askers] == [True] * 3 + [False] * 3
    codes = [b["code"] for b in sim.broker.requests[askers[3].request_id].blocked_by]
    assert codes == ["preempt_limit"]
    sim.run_until(lambda: askers[3].grants, 2 * H)
    assert 200 + 3600 <= askers[3].grants[0].at <= 200 + 3600 + 90


def test_class_1_is_exempt_from_the_preemption_limit():
    """A person gets the card although class 2 has used up its three."""
    sim, lane, _ = _thrash()
    person = sim.job("voice-server", devices=(0,), priority=1, work_s=30)
    sim.run_until(lambda: person.grants, 90)
    assert len(lane.preempted) == 4


@pytest.mark.parametrize(("tenant", "least"), [("translator", 120), ("bench", 600)])
def test_a_lease_runs_a_while_before_class_2_may_cut_it(tenant, least):
    """The request at second 10 gets the card after two minutes, ten for a benchmark."""
    sim = s.Sim()
    _fill(sim, 1, 2, 3, priority=1)
    lane = sim.job(tenant, devices=(0,))
    sim.run(10)
    asker = sim.job("video-pipeline", devices=(0,))
    sim.run_until(lambda: asker.grants, 900)
    assert lane.notices[0][0] >= least
    assert least - 10 <= asker.grants[0].waited_s <= least + 30


def test_a_displaced_model_is_not_restored_before_180_s():
    """Its card is free again after a minute; it comes back after the cooldown."""
    sim = s.Sim()
    _fill(sim, 0, 1, 2)
    sim.load_model("example/embed-small", (3,), "embedder", 3, gib=4)
    sim.run(100)
    asker = sim.job("translator", work_s=20)
    sim.run_until(lambda: asker.finished, 120)
    sim.run_until(lambda: sim.did(RestoreResident), 600, 1)
    ((gone, _),) = sim.told("resident.evicted")
    back = sim.did(RestoreResident)[0][0]
    assert 180 <= back - gone <= 250


def test_a_grant_nobody_claims_goes_back_and_does_not_keep_the_card_from_others():
    """Its place and its time are kept, but it is tried less and less often."""
    sim = s.Sim()
    holder = sim.job("video-pipeline", devices=(0,), work_s=60)
    silent = sim.job("translator", devices=(0,), claim=False, poll_s=15)
    original = sim.broker.requests[silent.request_id].created_at
    sim.run(H)
    ended = [x for x in sim.broker.leases.values() if x.tenant == "translator"]
    assert 3 <= len(ended) <= 8 and {x.end_reason for x in ended if x.ended_at} == {"claim_missed"}
    last = max(sim.broker.requests.values(), key=lambda r: r.queued_at)
    assert last.created_at == original and holder.finished == 1
    other = sim.job("doc-assistant", devices=(0,), work_s=60)
    sim.run_until(lambda: other.finished, 300)
    assert silent.state != "done"


def test_a_lane_that_can_shrink_gives_back_only_the_card_that_is_needed():
    """It goes on with the other card; nothing is lost and nothing is queued again."""
    sim = s.Sim(cards=s.default_cards()[:2])
    lane = sim.job("bench", cards=2, shrink=True)
    sim.run(200)
    asker = sim.job("voice-server", priority=1, work_s=600)
    sim.run_until(lambda: asker.grants, 120)
    lease = sim.lease(lane.lease_id)
    assert lane.running and len(lease.devices) == 1 and lease.preemption is None
    assert set(lease.devices) | set(asker.grants[0].devices) == {0, 1}
    assert not lane.preempted and lane.lost_s == 0


def test_a_grant_that_cannot_be_written_goes_back_to_its_place():
    """``grant_failed``: nobody was told, the request waits again and is granted next round."""
    sim = s.Sim()
    sim.job("video-pipeline", devices=(0,), work_s=60)
    asker = sim.job("translator", devices=(0,))
    ticket = asker.request_id
    sim.fail_grants = 1
    sim.run_until(lambda: asker.grants, 200)
    assert [g.lease_id for g in asker.grants] == [sim.broker.requests[ticket].lease_id]
    assert "grant_failed" not in {x.end_reason for x in sim.broker.leases.values()}
    assert sim.broker.requests[ticket].grant_failures == 1

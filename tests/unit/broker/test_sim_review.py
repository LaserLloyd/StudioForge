# SPDX-License-Identifier: MIT-0
"""What the first users of the contract found when they went through it line by line.

One scenario per finding that concerns the core, as they would meet it: lending cards, sharing a
key, moving programs over one by one, notices, guards, windows, restarts. The checker is on.
"""

from __future__ import annotations

from typing import Any

import pytest

from studioforge.broker import simulator as s
from studioforge.broker.model import BrokerRefusal, Caller, Lease

H = 3600.0
LONG: dict[str, Any] = {"poll_s": 30.0, "ttl_s": 240.0}
LANES = ("bench", "bench-judge")
#: The key of the lanes: scope ``inference``, its own row in the policy.
LANE_KEY = Caller("key:k-bench", "inference", "bench")


def refused(answer: Any) -> str:
    assert isinstance(answer, BrokerRefusal), answer
    return answer.code


# -- lending cards -------------------------------------------------------------------------


def test_lent_cards_are_free_for_everybody_but_the_lanes_that_lent_them():
    """The owner's own work comes through ordinary tenants, and must get the cards. The script
    has the lanes' own key, not an admin's."""
    sim = s.Sim(start="14:00")
    lanes = [sim.job("bench", devices=(d,), **LONG) for d in (0, 1)]
    script = sim.add(s.LendScript(lanes=LANES, caller=LANE_KEY))
    sim.run(700)
    assert script.free((0, 1), 2 * H) == "paused"
    video = sim.job("video-pipeline", devices=(0,), work_s=600, **LONG)
    image = sim.job("image-frontend", devices=(1,), priority=2, work_s=600, **LONG)
    sim.run_until(lambda: video.grants and image.grants, 120)
    sim.run(H)
    assert not any(lane.running for lane in lanes)
    script.unfree()
    sim.run_until(lambda: all(lane.running for lane in lanes), 120)
    assert not sim.forced() and not any(lane.failures for lane in lanes)


def test_a_key_cannot_keep_somebody_elses_programs_off_the_cards():
    sim = s.Sim()
    answer = sim.call(
        "add_override", LANE_KEY, "pause_tenant", target={"tenants": ["video-pipeline"]}, for_s=60
    )
    assert refused(answer) == "permission_denied"


def test_a_lending_that_is_extended_again_and_again_never_lets_a_lane_slip_in():
    """``free`` until I say so: a key must give an end, so it is moved every ten minutes."""
    sim = s.Sim(start="14:00")
    script = sim.add(s.LendScript(lanes=LANES, caller=LANE_KEY))
    script.free((0,), 900)
    lane = sim.job("bench", devices=(0,), **LONG)
    for _ in range(12):
        sim.run(600)
        script.extend(900)
    assert not lane.grants
    sim.run_until(lambda: lane.grants, 1000)
    assert 2 * H + 890 <= lane.grants[0].waited_s <= 2 * H + 960


def test_a_script_with_a_slow_clock_is_told_so_and_does_not_think_it_has_the_cards():
    sim = s.Sim()
    past = sim.wall() - H
    lend = {"target": {"tenants": list(LANES)}, "devices": (0,)}
    answer = sim.call("add_override", LANE_KEY, "pause_tenant", until_wall=past, **lend)
    assert refused(answer) == "invalid_request_error" and answer.param == "until"
    sim.jump_wall(5 * H)
    assert sim.call("add_override", LANE_KEY, "pause_tenant", for_s=600, **lend).id


# -- several programs, one key -------------------------------------------------------------


def test_the_stop_script_of_one_lane_cannot_end_the_run_of_another():
    sim = s.Sim()
    first = sim.job("bench", devices=(0,), **LONG)
    other = Caller(first.caller.actor, "inference", "bench-judge")
    assert refused(sim.call("release", other, first.lease_id)) == "not_your_lease"
    assert refused(sim.call("renew", other, first.lease_id)) == "not_your_lease"
    by_job = Caller(other.actor, "inference", "bench-judge", job=first.job_id)
    assert isinstance(sim.call("renew", by_job, first.lease_id), Lease)
    assert first.running


def test_programs_move_to_the_queue_one_by_one():
    """Two lanes still speak ``vt.1`` and hold cards; the judge of the same tenant queues."""
    sim = s.Sim()
    for d in (0, 1):
        sim.job("bench", devices=(d,), vt2=False, **LONG)
    busy = [sim.job("video-pipeline", devices=(d,), work_s=900, **LONG) for d in (2, 3)]
    judge = sim.job("bench", cards=1, work_s=300, **LONG)
    assert not judge.refusals and judge.request_id
    sim.run_until(lambda: judge.finished, 2 * H)
    assert all(b.finished for b in busy)


# -- old programs beside the queue ---------------------------------------------------------


def test_an_old_program_that_pauses_between_two_steps_gets_its_card_back():
    """It used to find the card free after four seconds. With a queue behind it, it never
    would: it would ask for ten minutes and then fail."""
    sim = s.Sim()
    lane = sim.job("bench", devices=(0,), vt2=False, work_s=600, repeat=True, gap_s=4, **LONG)
    waiting = sim.job("translator", devices=(0,), **LONG)
    sim.run(2 * H)
    assert lane.finished >= 9 and not waiting.grants
    lane.quit()
    sim.run_until(lambda: waiting.grants, 400)


def test_without_that_moment_the_same_program_loses_its_card_after_the_first_step():
    """The test above passes because of ``reacquire_hold_s`` and for no other reason."""
    policy = s.policy_document(tenants={"bench": {"reacquire_hold_s": 0}})
    sim = s.Sim(policy)
    lane = sim.job("bench", devices=(0,), vt2=False, work_s=600, repeat=True, gap_s=4, **LONG)
    waiting = sim.job("translator", devices=(0,), **LONG)
    sim.run(2 * H)
    assert lane.finished == 1 and waiting.grants


def test_an_old_program_does_not_starve_those_who_queue():
    sim = s.Sim()
    holder = sim.job("video-pipeline", devices=(0,), work_s=600, **LONG)
    ticket = sim.job("translator", devices=(0,), work_s=600, **LONG)
    sim.run(30)
    old = sim.job("bench", devices=(0,), vt2=False, retry_s=3, **LONG)
    sim.run_until(lambda: ticket.finished, H)
    assert holder.finished and not [g for g in old.grants if g.at < ticket.grants[0].at]


# -- after a cut ---------------------------------------------------------------------------


def test_the_plain_calls_of_a_cut_lane_do_not_bring_its_model_back():
    """Its answers name no lease. They would load the model again, with other settings, on the
    card that was just given to somebody else."""
    sim = s.Sim()
    lane = sim.job("bench", devices=(0,), **LONG)
    sim.run(620)
    asker = sim.job("video-pipeline", devices=(0,), work_s=600, **LONG)
    sim.run(5)
    load = sim.call("check_call", lane.caller, lease_id=lane.lease_id, loads=True)
    assert refused(load) == "preempting"
    sim.run_until(lambda: asker.grants, 120)
    answer = sim.call("check_call", lane.caller, loads=False)
    assert refused(answer) == "preempted" and answer.details["successor_request"]
    assert sim.call("check_call", asker.caller, loads=True) is None
    sim.run_until(lambda: len(lane.grants) == 2, H)
    assert sim.call("check_call", lane.caller, loads=True) is None


def test_a_lane_that_is_cut_every_few_hours_still_comes_to_its_reservation():
    """With its age lost at every cut it would never have waited twelve hours."""
    sim = s.Sim(start="07:00")
    for d in (1, 2, 3):
        sim.job("voice-server", devices=(d,), priority=1, **LONG)
    lane = sim.job("translator", devices=(0,), **LONG)
    for n in range(30):
        sim.add(s.Job("video-pipeline", devices=(0,), work_s=1.5 * H, **LONG), 300 + n * 1.6 * H)
    reserved_at = None
    while sim.t < 40 * H and reserved_at is None:
        sim.run(600)
        waiting = [r for r in sim.broker.queue() if r.tenant == "translator"]
        if waiting and sim.broker.aging(waiting[0].id) == "reserved":
            reserved_at = sim.t
    assert len(lane.preempted) >= 3 and reserved_at is not None


# -- windows -------------------------------------------------------------------------------


def test_a_run_over_four_cards_is_not_asked_to_end_for_a_short_job_on_one_of_them():
    sim = s.Sim(start="00:50")
    claims = (s.Claim("big", count=2, class_key=s.BIG), s.Claim("small", count=2))
    lane = sim.job("bench", claims=claims, **LONG)
    slot = sim.job("translator", class_key=s.SMALL, work_s=300, **LONG)
    sim.run_to(sim.clock_t("05:55"))
    assert lane.running and not lane.notices and not slot.grants
    assert sim.broker.requests[slot.request_id].blocked_by[0]["code"] == "held"


def test_a_run_that_began_in_the_night_is_not_cut_at_the_stroke_of_six():
    sim = s.Sim(start="02:00")
    lane = sim.job("bench", devices=(0,), item_s=10 * H, **LONG)
    sim.run_to(sim.clock_t("05:59"))
    asker = sim.job("video-pipeline", devices=(0,), **LONG)
    sim.run_to(sim.clock_t("06:59"))
    assert lane.running and not lane.notices and not asker.grants
    sim.run_to(sim.clock_t("07:03"))
    assert asker.grants and len(lane.preempted) == 1


# -- notices and guards --------------------------------------------------------------------


def test_a_forced_notice_after_an_asked_one_is_not_mistaken_for_the_old_one():
    """A term notice may stand for hours. A client that knows its id must not sleep through
    the forced one that follows."""
    sim = s.Sim(start="07:00")
    lane = sim.job("translator", devices=(0,), ignore=True, **LONG)
    sim.job("doc-assistant", devices=(0,), priority=3, **LONG)
    sim.run(12 * H + 60)
    asked = sim.lease(lane.lease_id).preemption
    assert asked is not None and not asked.forced
    sim.job("voice-server", devices=(0,), priority=1, **LONG)
    forced = sim.lease(lane.lease_id).preemption
    assert forced is not None and forced.forced
    assert forced.id != asked.id and forced.seq > asked.seq


def test_a_judge_of_class_3_finishes_a_step_that_cannot_be_resumed():
    """Twenty minutes against class 2, with a checkpoint before the next."""
    sim = s.Sim()
    judge = sim.job("bench-judge", devices=(2,), item_s=1100, guard_s=1200, **LONG)
    sim.run(700)
    asker = sim.job("video-pipeline", devices=(2,), work_s=600, **LONG)
    sim.run_until(lambda: asker.grants, 1300)
    assert judge.lost_s <= 30 and not sim.forced()


def test_a_client_that_looks_in_only_now_and_then_still_gets_its_whole_grace():
    sim = s.Sim()
    lane = sim.job("translator", devices=(0,), grace_s=60, stop_s=50, poll_s=20, ttl_s=900)
    sim.run(200)
    asker = sim.job("video-pipeline", devices=(0,), **LONG)
    sim.run_until(lambda: asker.grants, 200)
    assert not sim.forced() and lane.notices[0][2] >= 59


# -- restarts and absences -----------------------------------------------------------------


@pytest.mark.parametrize(("keepalive_s", "still_there"), [(None, False), (7200.0, True)])
def test_a_machine_that_restarts_keeps_its_place_when_it_said_how_long_that_takes(
    keepalive_s, still_there
):
    sim = s.Sim()
    sim.job("voice-server", devices=(0,), priority=1, **LONG)
    lane = sim.job("bench", devices=(0,), **LONG)
    ticket = sim.broker.requests[lane.request_id]
    ticket.spec = s.replace(ticket.spec, keepalive_s=keepalive_s)
    lane.die()
    sim.run(1.5 * H)
    assert ticket.waiting is still_there


def test_a_reservation_that_ends_does_nothing_to_a_lease_granted_under_it():
    sim = s.Sim()
    script = sim.add(s.LendScript(lanes=LANES, caller=LANE_KEY))
    script.free((0,), 600)
    video = sim.job("video-pipeline", devices=(0,), **LONG)
    sim.job("bench", devices=(0,), **LONG)
    sim.run(H)
    assert video.running and not video.notices


def test_a_stop_script_that_clears_up_leaves_no_successor_that_nobody_claims():
    sim = s.Sim()
    lane = sim.job("bench", devices=(0,), ignore=True, **LONG)
    sim.run(620)
    sim.job("video-pipeline", devices=(0,), **LONG)
    ended = sim.call("release", s.ADMIN, lane.lease_id)
    assert ended.phase == "preempted" and ended.successor_request is None
